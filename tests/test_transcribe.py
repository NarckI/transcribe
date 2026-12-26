"""Smoke tests for transcribe: finding work and skipping done files, with a fake Whisper model
(the real one is never loaded). Run:  python3 -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), ROOT / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tr = load('transcribe.py')
HAVE_AUDIO = bool(importlib.util.find_spec('numpy') and shutil.which('ffmpeg'))


class FakeModel:
    def __init__(self):
        self.seen = []

    def transcribe(self, audio, **options):
        """Gets samples, not a path (fake_pieces below passes the file name through); answers in segments."""
        self.seen.append(audio.name)
        return iter([types.SimpleNamespace(text='  hello from', end=1), types.SimpleNamespace(text=' %s  ' % audio.name, end=2)]), None


class FakeAudio:
    def __init__(self, name):
        self.name = name

    def __len__(self):
        return 2 * tr.RATE


def fake_pieces(path, problems):
    if 'broken' in path:
        raise RuntimeError('bad file')
    if 'half' in path:
        problems.append('File ended prematurely')
    yield FakeAudio(os.path.basename(path))


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        for f in ('a.mp4', 'week1/b.mp4', 'week1/c.MP3', 'week2/notes.txt'):
            (self.root / f).parent.mkdir(parents=True, exist_ok=True)
            (self.root / f).write_bytes(b'x')

    def main(self, *args):
        model = FakeModel()
        fake = types.SimpleNamespace(WhisperModel=lambda name, **options: model)
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {'faster_whisper': fake}), mock.patch.object(tr, 'pieces', fake_pieces), contextlib.redirect_stdout(out):
            code = tr.main([str(self.root), *args])
        return code, model, out.getvalue()


class FindTests(Base):
    def test_find_and_skip(self):
        out = self.root / 'Transcripts'
        (out / 'week1').mkdir(parents=True)
        (out / 'week1' / 'b_transcript.txt').write_text('done')
        (out / 'a_transcript.txt').write_text('')  # empty: do again
        with contextlib.redirect_stdout(io.StringIO()):
            tasks, skipped = tr.find_tasks(str(self.root), str(out), ['mp4', 'mp3'])
        self.assertEqual(skipped, 1)
        self.assertEqual([t[1] for t in tasks], ['a.mp4', os.path.join('week1', 'c.MP3')])  # extension case ignored
        self.assertEqual(tasks[1][2], os.path.join(str(out), 'week1', 'c_transcript.txt'))

    def test_output_folder_not_scanned(self):
        out = self.root / 'Transcripts'
        out.mkdir()
        (out / 'stray.mp4').write_bytes(b'x')
        with contextlib.redirect_stdout(io.StringIO()):
            tasks, _ = tr.find_tasks(str(self.root), str(out), ['mp4'])
        self.assertNotIn('stray.mp4', [os.path.basename(t[0]) for t in tasks])


    def test_output_in_or_above_the_input(self):
        for out in (self.root, self.root.parent):
            with contextlib.redirect_stdout(io.StringIO()):
                tasks, _ = tr.find_tasks(str(self.root), str(out), ['mp4'])
            self.assertEqual([t[1] for t in tasks], ['a.mp4', os.path.join('week1', 'b.mp4')])

    def test_same_name_twice(self):
        for f in ('a.mp3', 'a.MP4'):
            (self.root / f).write_bytes(b'x')
        def outs(exts):
            with contextlib.redirect_stdout(io.StringIO()):
                tasks, _ = tr.find_tasks(str(self.root), str(self.root / 'out'), exts)
            return {t[1]: os.path.basename(t[2]) for t in tasks if os.sep not in t[1]}
        self.assertEqual(outs(['mp4', 'mp3']), {'a.MP4': 'a_transcript.txt', 'a.mp4': 'a.mp4_transcript.txt', 'a.mp3': 'a.mp3_transcript.txt'})
        self.assertEqual(outs(['mp3']), {'a.mp3': 'a_transcript.txt'})


@unittest.skipUnless(HAVE_AUDIO, 'needs numpy and ffmpeg')
class PieceTests(unittest.TestCase):
    """Real ffmpeg on made-up sound: a beep with a silent moment every 20 seconds."""
    def make(self, *args):
        path = os.path.join(tempfile.mkdtemp(), 'x.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', *args, path], check=True)
        return path

    def test_long_file_comes_in_pieces_cut_at_silence(self):
        import numpy as np
        path = self.make('-f', 'lavfi', '-i', 'aevalsrc=0.5*sin(2*PI*440*t)*gte(mod(t\\,20)\\,1):s=16000:d=150')
        with mock.patch.object(tr, 'PIECE', 60):
            got = list(tr.pieces(path, []))
        self.assertEqual(len(got), 4)          # cut at 40, 80 and 120 s, the last gap in each minute
        self.assertAlmostEqual(sum(map(len, got)) / tr.RATE, 150, delta=0.2)     # nothing lost
        for piece in got:
            self.assertLessEqual(len(piece), 60 * tr.RATE)
        for a, b in zip(got, got[1:]):
            self.assertLess(np.abs(np.concatenate([a[-1600:], b[:1600]])).max(), 0.01)

    def test_unreadable_files(self):
        bad = os.path.join(tempfile.mkdtemp(), 'bad.mp4')
        Path(bad).write_text('junk')
        with self.assertRaises(RuntimeError):
            list(tr.pieces(bad, []))
        with self.assertRaisesRegex(RuntimeError, 'no sound'):
            list(tr.pieces(self.make('-f', 'lavfi', '-i', 'color=black:s=64x64:d=1'), []))


    def test_half_a_file_is_reported(self):
        path = self.make('-f', 'lavfi', '-i', 'sine=440:d=60', '-movflags', '+faststart')
        problems = []
        list(tr.pieces(path, problems))
        self.assertEqual(problems, [])
        data = Path(path).read_bytes()
        Path(path).write_bytes(data[:len(data) // 2])
        self.assertTrue(list(tr.pieces(path, problems)))        # what is there can be used
        self.assertEqual(len(problems), 1)


class MainTests(Base):
    def test_incomplete_files_are_listed_at_the_end(self):
        (self.root / 'half.mp4').write_bytes(b'x')
        code, _, out = self.main()
        self.assertEqual(code, 0)
        self.assertIn('half.mp4', out.split('These files are damaged or incomplete')[1])
        self.assertNotIn('a.mp4', out.split('These files are damaged or incomplete')[1])

    def test_stop_while_saving_leaves_nothing(self):
        path = self.root / 'x' / 'a_transcript.txt'
        with mock.patch.object(os, 'replace', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            tr.save(str(path), 'half')
        self.assertEqual(os.listdir(path.parent), [])

    def test_transcribes_mirroring_folders_then_skips(self):
        code, model, _ = self.main('--ext', 'mp4,mp3')
        self.assertEqual(code, 0)
        self.assertEqual(sorted(model.seen), ['a.mp4', 'b.mp4', 'c.MP3'])
        self.assertEqual((self.root / 'Transcripts' / 'week1' / 'b_transcript.txt').read_text(), 'hello from b.mp4')
        code, model, out = self.main('--ext', 'mp4,mp3')  # second run: nothing left
        self.assertEqual((code, model.seen), (0, []))
        self.assertIn('Nothing to do. 3 file(s)', out)

    def test_failure_sets_exit_code(self):
        (self.root / 'broken.mp4').write_bytes(b'x')
        code, _, out = self.main('-o', str(self.root / 'out'))
        self.assertEqual(code, 1)
        self.assertIn('2 transcribed, 1 failed', out)
        self.assertFalse((self.root / 'out' / 'broken_transcript.txt').exists())

    def test_missing_input(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(tr.main([str(self.root / 'nope')]), 2)
        self.assertIn('does not exist', err.getvalue())

    def test_mp3_name_points_at_main_script(self):
        # transcribe-mp3.py is a symlink kept for the old command name
        self.assertEqual(os.readlink(ROOT / 'transcribe-mp3.py'), 'transcribe.py')


if __name__ == '__main__':
    unittest.main()
