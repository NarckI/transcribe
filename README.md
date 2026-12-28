# transcribe

[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-support-FF5E5B?logo=kofi&logoColor=white)](https://ko-fi.com/narck) [![GCash / Maya](https://img.shields.io/badge/GCash%20%2F%20Maya-QR-007DFE)](.github/gcash-qr.png)

**Pinoy?** Tip via GCash or Maya: scan the [QR code](.github/gcash-qr.png) with your GCash, Maya or bank app.

Batch-transcribes videos (or audio) in a folder with OpenAI's Whisper speech model, running on the CPU through [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Made for transcribing course recordings in English.

## Screenshots

![Whisper processes garden.wav on the CPU and saves garden_transcript.txt with zero failed files](screenshots/wav-batch.png)

## Requirements
- Python 3
- `ffmpeg`

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install faster-whisper
```
That is about 400 MB; PyTorch is not needed. The model (~140 MB for `base.en`) downloads on the first run to `~/.cache/huggingface/`.

## Usage
```bash
.venv/bin/python transcribe.py [FOLDER] [-o OUTPUT] [-m MODEL] [--ext EXTENSIONS] [--threads N]
```
- `FOLDER`: where to look for files, searched recursively (default: current folder)
- `-o`: where to write transcripts (default: `FOLDER/Transcripts`), keeping the same subfolders
- `-m`: Whisper model (default `base.en`; use `base`, `small`, etc. for other languages)
- `--ext`: file types (default `mp4`; e.g. `mp4,mp3,m4a`)
- `--threads`: processor threads to use (default 4)

Each file becomes `<name>_transcript.txt`. You can stop and run the command again. It skips non-empty transcripts and retries empty ones, including recordings where it found no speech.

If a folder has both `intro.mp4` and `intro.mp3`, a first run with `--ext mp4,mp3` writes `intro_transcript.txt` and `intro.mp3_transcript.txt`. Further clashes get a number. Very long names are shortened and given a short identifying code.

Where the filesystem supports extended attributes, new transcripts remember the original filename even if you change `--ext`. For older transcripts or copies without those attributes, keep the same file types and order when resuming so matching names stay paired correctly.

The script lists partially decoded recordings at the end. A file with no readable audio samples fails. The command exits with code 1 if a file fails or a folder cannot be read. If the disk fills up, free some space and run the same command again.

Long recordings are worked on in 10-minute pieces, so memory use stays around 1 GB however long they are.

Example:
```bash
.venv/bin/python transcribe.py ~/Videos/Course -o ~/Documents/Transcripts --ext mp4,m4a
```

## License
[MIT](LICENSE)
