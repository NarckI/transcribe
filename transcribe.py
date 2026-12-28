#!/usr/bin/env python3
"""Batch-transcribe videos/audio with Whisper (CPU).

Finds media files in INPUT and all its subfolders, transcribes them, and writes
OUTPUT/<same subfolders>/<name>_transcript.txt. Files that already have a
non-empty transcript are skipped, so it can be stopped and re-run. When a folder
has intro.mp4 and intro.mp3, the second one becomes intro.mp3_transcript.txt.

Examples:
    transcribe.py                        # videos under ".", into ./Transcripts
    transcribe.py ~/Videos/course -o ~/notes/course
    transcribe.py lectures --ext mp4,mp3,m4a --model base   # base = multilingual
"""
import argparse
import errno
import hashlib
import os
import subprocess
import sys
import tempfile

RATE = 16000  # samples a second, what Whisper listens to
PIECE = 600   # seconds of sound to work on at a time
SOURCE = "user.transcribe.source"  # original filename, where extended attributes are available


def is_inside(path, folder):
    path, folder = os.path.abspath(path), os.path.abspath(folder)
    return os.path.commonpath([path, folder]) == folder


def transcript_name(name):
    """Keep the suffix and distinguish long names even if only the last letters differ."""
    suffix = "_transcript.txt"
    if len(os.fsencode(name + suffix)) > 255:
        suffix = "-" + hashlib.sha256(os.fsencode(name)).hexdigest()[:12] + suffix
        while len(os.fsencode(name + suffix)) > 255:
            name = name[:-1]
    return name + suffix


def transcript_paths(folder, media):
    """Keep previous assignments, then give new files names in extension order."""
    names, used = {}, set()
    # An interrupted run may have saved only the second type, leaving the plain
    # name free. Reserve all tagged outputs before assigning any new names.
    if hasattr(os, "getxattr") and os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if not name.endswith("_transcript.txt"):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            try:
                source = os.fsdecode(os.getxattr(path, SOURCE))
            except OSError:  # older transcript or filesystem without extended attributes
                continue
            names[source] = path
            used.add(path)

    for filename in media:
        if filename in names:
            continue
        path = os.path.join(folder, transcript_name(os.path.splitext(filename)[0]))
        number = 1
        while path in used:
            name = filename if number == 1 else f"{filename}.{number}"
            path = os.path.join(folder, transcript_name(name))
            number += 1
        names[filename] = path
        used.add(path)
    return names


def find_tasks(input_folder, output_folder, exts, onerror=None):
    """Return (tasks, skipped). Each task is (media_path, display_path, output_text_path).

    exts is in order of importance: of two files with the same name, the first type gets the plain transcript name.
    """
    tasks, skipped = [], 0
    apart = not is_inside(input_folder, output_folder)  # else the transcripts go between or above the videos
    for root, dirs, files in os.walk(input_folder, onerror=onerror):
        if apart:  # prune before os.walk tries to read the transcripts folder
            dirs[:] = [d for d in dirs if not is_inside(os.path.join(root, d), output_folder)]
        dirs.sort()
        rel_dir = os.path.relpath(root, input_folder)
        folder = os.path.normpath(os.path.join(output_folder, rel_dir))
        kind = lambda f: os.path.splitext(f)[1].lower().lstrip(".")
        media = sorted(f for f in files if kind(f) in exts)
        if not media:
            continue
        try:
            names = transcript_paths(folder, sorted(media, key=lambda f: exts.index(kind(f))))
        except OSError as e:
            if onerror is None:
                raise
            onerror(e)
            continue
        for filename in media:
            out = names[filename]
            display = os.path.normpath(os.path.join(rel_dir, filename))
            if os.path.isfile(out) and os.path.getsize(out) > 0:
                print(f"⏭️  Skipping (already transcribed): {display}")
                skipped += 1
                continue
            tasks.append((os.path.join(root, filename), display, out))
    return tasks, skipped


def quiet_cut(audio):
    """Where to end a piece: the middle of the quietest 0.4 s in its last 30 s, so no word is cut in half."""
    import numpy as np
    step = RATE // 10
    tail = audio[-30 * RATE:]
    tail = tail[:len(tail) // step * step]
    loud = (tail.reshape(-1, step) ** 2).mean(axis=1)
    four = np.convolve(loud, np.ones(4), "valid")
    return len(audio) - 30 * RATE + (int(four.argmin()) + 2) * step


def pieces(path, problems):
    """Decode any audio or video file with ffmpeg, in mono 16 kHz pieces of about 10 minutes.

    faster-whisper prepares whatever it gets in one go: a 3-hour lecture as one piece took 10 GB of memory.
    What ffmpeg says about a file it could read only in part (a download that stopped halfway) goes into problems.
    """
    import numpy as np
    # A leading "name:" in a relative path looks like a protocol to ffmpeg.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", os.path.join(".", path), "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"]
    with tempfile.TemporaryFile() as errors:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        except FileNotFoundError:
            raise RuntimeError("ffmpeg is not installed") from None
        try:
            left = np.zeros(0, np.float32)
            while True:
                raw = proc.stdout.read(2 * (PIECE * RATE - len(left)))
                audio = np.concatenate([left, np.frombuffer(raw[:len(raw) // 2 * 2], np.int16).astype(np.float32) / 32768.0])
                if len(audio) < PIECE * RATE:  # the end
                    break
                cut = quiet_cut(audio)
                yield audio[:cut]
                left = audio[cut:]
            code = proc.wait()
            errors.seek(0)
            why = errors.read().decode(errors="replace").strip().splitlines()
            if code:
                if any("matches no streams" in line for line in why):
                    raise RuntimeError("this file has no sound")
                raise RuntimeError(why[-1] if why else "ffmpeg could not read this file")
            problems.extend(why[:1])
            if len(audio):
                yield audio
        finally:
            proc.kill()
            proc.wait()
            proc.stdout.close()


def transcribe(model, path, problems):
    text, done, live = [], 0, sys.stdout.isatty()
    for audio in pieces(path, problems):
        # beam_size=1 gives the same accuracy as openai-whisper's default and is the fastest
        segments, _ = model.transcribe(audio, beam_size=1)
        for s in segments:  # the work happens here, one sentence or so at a time
            text.append(s.text.strip())
            if live:
                print(f"\r  {int(done + s.end) // 60} min done", end="", flush=True)
        done += len(audio) / RATE
    if not done:
        raise RuntimeError("this file has no audio samples")
    if live:
        print("\r" + " " * 20 + "\r", end="")
    return " ".join(t for t in text if t)


def save(path, text, source=None):
    """All or nothing: half a transcript would be skipped as done in the next run."""
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    part = tempfile.NamedTemporaryFile("w", dir=folder, encoding="utf-8", delete=False)
    try:
        with part as f:
            f.write(text)
            if hasattr(os, "fchmod"):  # temporary files are private; a transcript gets the usual permissions
                mask = os.umask(0)
                os.umask(mask)
                os.fchmod(f.fileno(), 0o666 & ~mask)
            if source and hasattr(os, "setxattr"):
                try:
                    os.setxattr(f.fileno(), SOURCE, os.fsencode(source))
                except OSError as e:
                    if e.errno not in (errno.ENOTSUP, errno.EPERM, errno.EACCES):
                        raise
        os.replace(part.name, path)
    except BaseException:
        if os.path.exists(part.name):
            os.remove(part.name)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description="Batch-transcribe videos/audio with Whisper (CPU).")
    p.add_argument("input", nargs="?", default=".", help="folder to search, including subfolders (default: .)")
    p.add_argument("-o", "--output", help="where transcripts go (default: INPUT/Transcripts)")
    p.add_argument("-m", "--model", default="base.en",
                   help="Whisper model (default: base.en, English only; use base for other languages)")
    p.add_argument("--ext", default="mp4", help="comma-separated file types (default: mp4)")
    p.add_argument("--threads", type=int, default=4, help="processor threads to use (default: 4)")
    args = p.parse_args(argv)

    if not os.path.isdir(args.input):
        print(f"Error: the input folder '{args.input}' does not exist.", file=sys.stderr)
        return 2
    output = args.output or os.path.join(args.input, "Transcripts")
    exts = list(dict.fromkeys(e.strip().lower().lstrip(".") for e in args.ext.split(",") if e.strip()))

    scan_errors = []
    tasks, skipped = find_tasks(args.input, output, exts, onerror=scan_errors.append)
    for error in scan_errors:
        print(f"Could not read folder: {error}")
    if not tasks:
        if scan_errors:
            return 1
        print(f"\nNothing to do. {skipped} file(s) already transcribed, no new files found.")
        return 0

    from faster_whisper import WhisperModel  # slow import: only when there is work to do

    print(f"\nLoading Whisper model {args.model} (this takes a moment on first run)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    print("Model loaded successfully!\n" + "=" * 50)
    print(f"Found {len(tasks)} new file(s) to process ({skipped} skipped).\n" + "=" * 50)

    failed, incomplete = 0, []
    for media, display, out in tasks:
        print(f"🔄 Transcribing: {display}...")
        try:
            problems = []
            text = transcribe(model, media, problems)
            save(out, text, os.path.basename(media))
            print(f"  ✅ Saved to: {out}" + ("" if text else "  (no speech found)"))
            if problems:
                incomplete.append((display, out))
                print(f"  ⚠️  Part of this file is damaged or missing, so words may be missing too (ffmpeg: {problems[0]})")
        except Exception as e:
            failed += 1
            print(f"  ❌ Error transcribing {display}: {e}")
        print("-" * 50)

    print(f"🎉 Done! {len(tasks) - failed} transcribed, {failed} failed.")
    if incomplete:
        print("\n⚠️  These files are damaged or incomplete. Get them again, delete the transcript and run this once more:")
        for display, out in incomplete:
            print(f"  {display}  ->  {out}")
    return 1 if failed or scan_errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
