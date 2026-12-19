"""Smoke tests for transcribe: finding work and skipping done files, with a fake Whisper model
(the real one is never loaded). Run:  python3 -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import os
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


class FakeModel:
    def __init__(self):
        self.seen = []

    def transcribe(self, path):
        self.seen.append(os.path.basename(path))
        if 'broken' in path:
            raise RuntimeError('bad file')
        return {'text': '  hello from %s  ' % os.path.basename(path)}


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        for f in ('a.mp4', 'week1/b.mp4', 'week1/c.MP3', 'week2/notes.txt'):
            (self.root / f).parent.mkdir(parents=True, exist_ok=True)
            (self.root / f).write_bytes(b'x')

    def main(self, *args):
        model = FakeModel()
        fake = types.SimpleNamespace(load_model=lambda name: model)
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {'whisper': fake}), contextlib.redirect_stdout(out):
            code = tr.main([str(self.root), *args])
        return code, model, out.getvalue()


class FindTests(Base):
    def test_find_and_skip(self):
        out = self.root / 'Transcripts'
        (out / 'week1').mkdir(parents=True)
        (out / 'week1' / 'b_transcript.txt').write_text('done')
        (out / 'a_transcript.txt').write_text('')  # empty: do again
        with contextlib.redirect_stdout(io.StringIO()):
            tasks, skipped = tr.find_tasks(str(self.root), str(out), {'mp4', 'mp3'})
        self.assertEqual(skipped, 1)
        self.assertEqual([t[1] for t in tasks], ['a.mp4', os.path.join('week1', 'c.MP3')])  # extension case ignored
        self.assertEqual(tasks[1][2], os.path.join(str(out), 'week1', 'c_transcript.txt'))

    def test_output_folder_not_scanned(self):
        out = self.root / 'Transcripts'
        out.mkdir()
        (out / 'stray.mp4').write_bytes(b'x')
        with contextlib.redirect_stdout(io.StringIO()):
            tasks, _ = tr.find_tasks(str(self.root), str(out), {'mp4'})
        self.assertNotIn('stray.mp4', [os.path.basename(t[0]) for t in tasks])


class MainTests(Base):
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
