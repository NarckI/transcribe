import os
import whisper

def batch_transcribe_mp4_recursive(input_folder, output_folder):
    """
    Recursively searches through input_folder and all subfolders for MP4 files,
    transcribes them, and recreates the folder structure inside output_folder.
    Skips any video that already has a transcript.
    """
    if not os.path.exists(input_folder):
        print(f"Error: The input folder '{input_folder}' does not exist.")
        return

    mp4_tasks = []
    skipped = 0
    abs_output_folder = os.path.abspath(output_folder)

    for current_root, dirs, files in os.walk(input_folder):
        # Prevent the script from scanning inside the Transcripts output folder itself
        if os.path.abspath(current_root).startswith(abs_output_folder):
            continue

        for filename in files:
            if filename.lower().endswith(".mp4"):
                full_mp4_path = os.path.join(current_root, filename)
                rel_dir = os.path.relpath(current_root, input_folder)

                # Work out where the transcript would be saved
                name_without_ext = os.path.splitext(filename)[0]
                target_dir = os.path.normpath(os.path.join(output_folder, rel_dir))
                output_text_path = os.path.join(target_dir, f"{name_without_ext}_transcript.txt")

                # Skip if already transcribed (file exists and is not empty)
                if os.path.exists(output_text_path) and os.path.getsize(output_text_path) > 0:
                    print(f"⏭️  Skipping (already transcribed): {os.path.normpath(os.path.join(rel_dir, filename))}")
                    skipped += 1
                    continue

                mp4_tasks.append((full_mp4_path, rel_dir, filename, target_dir, output_text_path))

    if not mp4_tasks:
        print(f"\nNothing to do. {skipped} file(s) already transcribed, no new MP4 files found.")
        return

    # Load the AI Transcription Model once, only if there is work to do
    print("\nLoading Whisper model base.en (English-only) (this takes a moment on first run)...")
    model = whisper.load_model("base.en")
    print("Model loaded successfully!\n" + "="*50)

    print(f"Found {len(mp4_tasks)} new MP4 file(s) to process ({skipped} skipped).\n" + "="*50)

    for mp4_path, rel_dir, filename, target_dir, output_text_path in mp4_tasks:
        os.makedirs(target_dir, exist_ok=True)

        display_path = os.path.normpath(os.path.join(rel_dir, filename))
        print(f"🔄 Transcribing: {display_path}...")

        try:
            result = model.transcribe(mp4_path)
            transcript_text = result["text"]

            with open(output_text_path, "w", encoding="utf-8") as text_file:
                text_file.write(transcript_text.strip())

            print(f"  ✅ Saved to: {output_text_path}")

        except Exception as e:
            print(f"  ❌ Error transcribing {display_path}: {e}")

        print("-" * 50)

    print("🎉 Done! New MP4 files have been transcribed.")

if __name__ == "__main__":
    # "." points to the folder where you run the script
    source_directory = "."
    output_directory = "./Transcripts"

    batch_transcribe_mp4_recursive(source_directory, output_directory)
