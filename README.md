# transcribe

[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-support-FF5E5B?logo=kofi&logoColor=white)](https://ko-fi.com/narck) [![GCash / Maya](https://img.shields.io/badge/GCash%20%2F%20Maya-QR-007DFE)](.github/gcash-qr.png)

**Pinoy?** Tip via GCash or Maya: scan the [QR code](.github/gcash-qr.png) with your GCash, Maya or bank app.

Batch-transcribes videos (or audio) in a folder with [OpenAI Whisper](https://github.com/openai/whisper), running on the CPU. Made for transcribing course recordings in English.

## Screenshots

![Whisper processes garden.wav on the CPU and saves garden_transcript.txt with zero failed files](screenshots/wav-batch.png)

## Requirements
- Python 3
- `ffmpeg`

## Setup
Install the CPU-only build of PyTorch to keep the environment small (about 1.2 GB instead of 4+ GB of CUDA libraries):
```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install openai-whisper
.venv/bin/pip uninstall -y triton   # only needed for GPUs
```
The model (~140 MB for `base.en`) downloads on the first run to `~/.cache/whisper/`.

## Usage
```bash
.venv/bin/python transcribe.py [FOLDER] [-o OUTPUT] [-m MODEL] [--ext EXTENSIONS]
```
- `FOLDER`: where to look for files, searched recursively (default: current folder)
- `-o`: where to write transcripts (default: `FOLDER/Transcripts`), keeping the same subfolders
- `-m`: Whisper model (default `base.en`; use `base`, `small`, etc. for other languages)
- `--ext`: file types (default `mp4`; e.g. `mp4,mp3,m4a`)

Each file becomes `<name>_transcript.txt`. Files that already have a transcript are skipped, so you can stop and re-run it. It exits with code 1 if any file failed.

Example:
```bash
.venv/bin/python transcribe.py ~/Videos/Course -o ~/Documents/Transcripts --ext mp4,m4a
```

## License
[MIT](LICENSE)
