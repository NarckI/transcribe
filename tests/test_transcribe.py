"""Smoke tests for transcribe: finding work and skipping done files, with a fake Whisper model
(the real one is never loaded). Run:  python3 -m unittest discover -s tests"""
import contextlib
import errno
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import wave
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


@unittest.skipUnless(HAVE_AUDIO, 'needs numpy and ffmpeg')
class BatchTests(unittest.TestCase):
    """Real short recordings and ffmpeg. The stand-in reports each recording's peak."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'Transcripts'
        self.seen = []

    def sound(self, name, peak=1000):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), 'wb') as f:
            f.setparams((1, 2, tr.RATE, 0, 'NONE', 'NONE'))
            f.writeframes((peak.to_bytes(2, 'little') + b'\0\0') * 800)
        return path

    def flac(self, name, peak):
        src = self.sound('source.wav', peak)
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(src), str(self.root / name)], check=True)
        src.unlink()

    def transcribe(self, audio, **options):
        peak = int(audio.max() * 32768)
        self.seen.append(peak)
        return ([types.SimpleNamespace(text=str(peak), end=0.1)] if peak else []), None

    def batch(self, exts='wav', folder=None):
        import numpy  # load once before patch.dict restores sys.modules
        fake = types.SimpleNamespace(WhisperModel=lambda *args, **options: self)
        out = io.StringIO()
        self.seen.clear()
        with mock.patch.dict(sys.modules, {'faster_whisper': fake}), contextlib.redirect_stdout(out):
            code = tr.main([str(folder or self.root), '--ext', exts])
        return code, out.getvalue()

    def interrupt_save(self, name, exts='wav'):
        replace = os.replace

        def interrupt(src, dst):
            if Path(dst).name == name:
                raise KeyboardInterrupt
            replace(src, dst)

        with mock.patch.object(os, 'replace', interrupt), self.assertRaises(KeyboardInterrupt):
            self.batch(exts)

    def require_xattrs(self):
        try:
            os.setxattr(self.root, 'user.test', b'test')
        except (AttributeError, OSError):
            self.skipTest('needs extended attributes')

    def test_relative_folder_with_colon(self):
        self.sound("day:1/-It's #2 (日本語) %.WAV")
        with contextlib.chdir(self.root):
            code, log = self.batch(folder='day:1')
        self.assertEqual(code, 0, log)
        self.assertEqual((self.root / "day:1/Transcripts/-It's #2 (日本語) %_transcript.txt").read_text(), '1000')

    def test_dotted_names_do_not_overwrite_each_other(self):
        self.sound('a.wav', 100)
        self.sound('a.flac.wav', 200)
        self.flac('a.flac', 300)
        (self.root / 'notes.txt').write_text('ignore')
        code, log = self.batch('wav,flac')
        self.assertEqual(code, 0, log)
        self.assertEqual(sorted(p.read_text() for p in self.out.glob('*_transcript.txt')), ['100', '200', '300'])
        self.assertEqual((self.out / 'a_transcript.txt').read_text(), '100')
        self.assertEqual(self.batch('wav,flac')[0], 0)
        self.assertFalse(self.seen)

    def test_changing_extensions_does_not_skip_a_different_recording(self):
        self.require_xattrs()
        self.sound('intro.wav', 100)
        self.flac('intro.flac', 200)
        self.assertEqual(self.batch()[0], 0)
        self.assertEqual(self.batch('flac,wav')[0], 0)
        self.assertEqual(self.seen, [200])
        self.assertEqual((self.out / 'intro_transcript.txt').read_text(), '100')
        self.assertEqual((self.out / 'intro.flac_transcript.txt').read_text(), '200')
        self.assertEqual(self.batch('flac')[0], 0)
        self.assertFalse(self.seen)

    def test_resume_with_reversed_extensions_after_only_the_second_type_saved(self):
        self.require_xattrs()
        self.sound('a.wav', 100)
        self.flac('a.flac', 200)
        self.interrupt_save('a_transcript.txt', 'wav,flac')
        self.assertEqual((self.out / 'a.flac_transcript.txt').read_text(), '200')
        self.assertEqual(self.batch('flac,wav')[0], 0)
        self.assertEqual(self.seen, [100])
        self.assertEqual((self.out / 'a_transcript.txt').read_text(), '100')

    def test_same_order_resumes_without_extended_attributes(self):
        self.sound('intro.wav', 100)
        self.flac('intro.flac', 200)
        unsupported = OSError(errno.ENOTSUP, 'Operation not supported')
        with mock.patch.object(os, 'setxattr', side_effect=unsupported, create=True):
            self.assertEqual(self.batch('wav,flac')[0], 0)
            self.assertEqual(self.batch('wav,flac')[0], 0)
        self.assertFalse(self.seen)
        self.assertEqual((self.out / 'intro_transcript.txt').read_text(), '100')
        self.assertEqual((self.out / 'intro.flac_transcript.txt').read_text(), '200')

    def test_long_names(self):
        for i, length in enumerate((239, 249, 249)):
            self.sound('x' * length + str(i) + '.wav', 100 + i)
        code, log = self.batch()
        self.assertEqual(code, 0, log)
        self.assertEqual(sorted(p.read_text() for p in self.out.glob('*_transcript.txt')), ['100', '101', '102'])
        self.assertTrue((self.out / ('x' * 239 + '0_transcript.txt')).is_file())
        self.assertEqual(self.batch()[0], 0)
        self.assertFalse(self.seen)

    def test_output_directory_is_not_a_finished_transcript(self):
        self.sound('a.wav')
        blocked = self.out / 'a_transcript.txt'
        blocked.mkdir(parents=True)
        code, log = self.batch()
        self.assertEqual(code, 1, log)
        self.assertIn('a.wav', log)
        self.assertTrue(blocked.is_dir())

    def test_unreadable_folder_is_reported(self):
        self.sound('ok.wav')
        blocked = self.sound('blocked/a.wav').parent
        blocked.chmod(0)
        self.addCleanup(blocked.chmod, 0o700)
        if os.access(blocked, os.R_OK):
            self.skipTest('can read directories without permission')
        code, log = self.batch()
        self.assertEqual(code, 1, log)
        self.assertIn('blocked', log)
        self.assertTrue((self.out / 'ok_transcript.txt').is_file())

    def test_missing_samples_are_different_from_silence(self):
        self.sound('silent.wav', 0)
        path = self.sound('truncated.wav')
        path.write_bytes(path.read_bytes()[:44])  # WAV header only
        (self.root / 'broken.wav').write_bytes(b'junk')
        code, log = self.batch()
        self.assertEqual(code, 1, log)
        self.assertIn('1 transcribed, 2 failed', log)
        self.assertEqual((self.out / 'silent_transcript.txt').read_text(), '')
        self.assertFalse((self.out / 'truncated_transcript.txt').exists())
        self.assertFalse((self.out / 'broken_transcript.txt').exists())

    @unittest.skipUnless(hasattr(os, 'fchmod'), 'needs file permissions')
    def test_transcripts_get_the_usual_permissions(self):
        self.sound('a.wav')
        old = os.umask(0o027)
        self.addCleanup(os.umask, old)
        code, log = self.batch()
        self.assertEqual(code, 0, log)
        self.assertEqual((self.out / 'a_transcript.txt').stat().st_mode & 0o777, 0o640)

    def test_save_does_not_follow_an_existing_part_symlink(self):
        src = self.sound('a.wav')
        original = src.read_bytes()
        self.out.mkdir()
        part = self.out / 'a_transcript.txt.part'
        part.symlink_to(src)
        code, log = self.batch()
        self.assertEqual(code, 0, log)
        self.assertEqual(src.read_bytes(), original)
        self.assertTrue(part.is_symlink())
        self.assertEqual((self.out / 'a_transcript.txt').read_text(), '1000')

    def test_interruption_then_full_disk_then_resume(self):
        self.sound('a.wav', 100)
        self.sound('b.wav', 200)
        self.sound('c.wav', 300)
        self.interrupt_save('b_transcript.txt')
        first = self.out / 'a_transcript.txt'
        self.assertEqual(list(self.out.iterdir()), [first])
        draft = self.out / 'b_transcript.txt.part'
        draft.write_text('keep me')
        full = OSError(errno.ENOSPC, 'No space left on device')
        with mock.patch.object(os, 'replace', side_effect=full):
            code, log = self.batch()
        self.assertEqual(code, 1, log)
        self.assertIn('No space left', log)
        self.assertCountEqual(self.out.iterdir(), [first, draft])
        self.assertEqual(draft.read_text(), 'keep me')
        self.assertEqual(self.batch()[0], 0)
        self.assertEqual(self.seen, [200, 300])
        self.assertEqual(first.read_text(), '100')
        self.assertEqual((self.out / 'b_transcript.txt').read_text(), '200')
        self.assertEqual((self.out / 'c_transcript.txt').read_text(), '300')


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
