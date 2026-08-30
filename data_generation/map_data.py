import os
import torchaudio
from collections import defaultdict

def scan_datasets(root_dir="audio_deepfake_datasets"):
    report = []
    report.append(f"# Audio Deepfake Datasets Inventory")
    report.append(f"Scanned Directory: `{root_dir}`\n")

    if not os.path.exists(root_dir):
        return "Directory not found."

    # Look at the primary dataset folders
    datasets = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

    for dataset in sorted(datasets):
        dataset_path = os.path.join(root_dir, dataset)
        report.append(f"## {dataset}")

        audio_counts = defaultdict(int)
        meta_files = []
        sample_audio_info = None
        sample_audio_path = None

        for dirpath, _, filenames in os.walk(dataset_path):
            for f in filenames:
                ext = f.split('.')[-1].lower()

                # Catalog audio files
                if ext in ['flac', 'wav', 'mp3', 'ogg', 'm4a']:
                    audio_counts[ext] += 1
                    # Extract hardware info from the very first audio file found
                    if sample_audio_info is None:
                        sample_audio_path = os.path.join(dirpath, f)
                        try:
                            sample_audio_info = torchaudio.info(sample_audio_path)
                        except Exception:
                            pass

                # Catalog metadata/protocol files
                elif ext in ['txt', 'csv', 'tsv']:
                    if len(meta_files) < 8:
                        meta_files.append(os.path.relpath(os.path.join(dirpath, f), dataset_path))

        # Build output format
        report.append(f"**Audio Files Detected:**")
        if not audio_counts:
             report.append("- No audio files found.")
        for ext, count in audio_counts.items():
            report.append(f"- **.{ext}**: {count:,} files")

        if sample_audio_info:
            sr = sample_audio_info.sample_rate
            channels = sample_audio_info.num_channels
            frames = sample_audio_info.num_frames
            dur = frames / sr if sr else 0
            report.append(f"\n**Sample Audio Profile** (`{os.path.basename(sample_audio_path)}`):")
            report.append(f"- Native Sample Rate: {sr} Hz")
            report.append(f"- Channels: {channels}")
            report.append(f"- Duration: ~{dur:.2f} seconds")

        if meta_files:
            report.append(f"\n**Key Protocol/Metadata Files:**")
            for m in meta_files:
                report.append(f"- `{m}`")

        report.append("\n---\n")

    return "\n".join(report)

if __name__ == "__main__":
    markdown_output = scan_datasets()
    with open("dataset_inventory.md", "w") as f:
        f.write(markdown_output)
    print("Dataset mapping complete! Check dataset_inventory.md")
