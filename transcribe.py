#!/usr/bin/env python3
"""Batch-transcribe videos/audio with Whisper (CPU).

Finds media files in INPUT and all its subfolders, transcribes them, and writes
OUTPUT/<same subfolders>/<name>_transcript.txt. Files that already have a
non-empty transcript are skipped, so it can be stopped and re-run.

Examples:
    transcribe.py                        # videos under ".", into ./Transcripts
    transcribe.py ~/Videos/course -o ~/notes/course
    transcribe.py lectures --ext mp4,mp3,m4a --model base   # base = multilingual
"""
import argparse
import os
import sys


def is_inside(path, folder):
    path, folder = os.path.abspath(path), os.path.abspath(folder)
    return os.path.commonpath([path, folder]) == folder


def find_tasks(input_folder, output_folder, exts):
    """Return (tasks, skipped). Each task is (media_path, display_path, output_text_path)."""
    tasks, skipped = [], 0
    for root, dirs, files in os.walk(input_folder):
        if is_inside(root, output_folder):  # don't scan the transcripts folder itself
            dirs[:] = []
            continue
        dirs.sort()
        rel_dir = os.path.relpath(root, input_folder)
        for filename in sorted(files):
            if os.path.splitext(filename)[1].lower().lstrip(".") not in exts:
                continue
            name = os.path.splitext(filename)[0]
            out = os.path.normpath(os.path.join(output_folder, rel_dir, f"{name}_transcript.txt"))
            display = os.path.normpath(os.path.join(rel_dir, filename))
            if os.path.exists(out) and os.path.getsize(out) > 0:
                print(f"⏭️  Skipping (already transcribed): {display}")
                skipped += 1
                continue
            tasks.append((os.path.join(root, filename), display, out))
    return tasks, skipped


def main(argv=None):
    p = argparse.ArgumentParser(description="Batch-transcribe videos/audio with Whisper (CPU).")
    p.add_argument("input", nargs="?", default=".", help="folder to search, including subfolders (default: .)")
    p.add_argument("-o", "--output", help="where transcripts go (default: INPUT/Transcripts)")
    p.add_argument("-m", "--model", default="base.en",
                   help="Whisper model (default: base.en, English only; use base for other languages)")
    p.add_argument("--ext", default="mp4", help="comma-separated file types (default: mp4)")
    args = p.parse_args(argv)

    if not os.path.isdir(args.input):
        print(f"Error: the input folder '{args.input}' does not exist.", file=sys.stderr)
        return 2
    output = args.output or os.path.join(args.input, "Transcripts")
    exts = {e.strip().lower().lstrip(".") for e in args.ext.split(",") if e.strip()}

    tasks, skipped = find_tasks(args.input, output, exts)
    if not tasks:
        print(f"\nNothing to do. {skipped} file(s) already transcribed, no new files found.")
        return 0

    import whisper  # slow import: only when there is work to do

    print(f"\nLoading Whisper model {args.model} (this takes a moment on first run)...")
    model = whisper.load_model(args.model)
    print("Model loaded successfully!\n" + "=" * 50)
    print(f"Found {len(tasks)} new file(s) to process ({skipped} skipped).\n" + "=" * 50)

    failed = 0
    for media, display, out in tasks:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print(f"🔄 Transcribing: {display}...")
        try:
            text = model.transcribe(media)["text"].strip()
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"  ✅ Saved to: {out}")
        except Exception as e:
            failed += 1
            print(f"  ❌ Error transcribing {display}: {e}")
        print("-" * 50)

    print(f"🎉 Done! {len(tasks) - failed} transcribed, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
