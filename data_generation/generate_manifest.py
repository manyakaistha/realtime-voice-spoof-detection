import os
import glob
import pandas as pd
import numpy as np
import concurrent.futures

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = "audio_deepfake_datasets"
EPOCHS_DIR = "epoch_manifests"
SAMPLES_PER_EPOCH = 32000  # 16,000 Genuine + 16,000 Spoofed per epoch
NUM_THREADS = 4         # Adjust the number of parallel threads here

os.makedirs(EPOCHS_DIR, exist_ok=True)

# ============================================================================
# INDEXING FUNCTIONS
# ============================================================================
def index_asvspoof2019():
    proto = os.path.join(BASE_DIR, "ASVspoof_2019_LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
    audio_dir = os.path.join(BASE_DIR, "ASVspoof_2019_LA/ASVspoof2019_LA_train/flac")
    records = []
    if os.path.exists(proto):
        with open(proto, 'r') as f:
            for line in f:
                parts = line.strip().split()
                file_path = os.path.join(audio_dir, f"{parts[1]}.flac")
                if os.path.exists(file_path):
                    label = 0 if parts[4] == "bonafide" else 1
                    records.append({"path": file_path, "label": label, "source": "asvspoof2019"})
    return pd.DataFrame(records)

def index_asvspoof5():
    proto = os.path.join(BASE_DIR, "ASVspoof_5/protocols/ASVspoof5.train.tsv")
    audio_dir = os.path.join(BASE_DIR, "ASVspoof_5/train")
    records = []

    if os.path.exists(proto) and os.path.exists(audio_dir):
        print("      [~] Building ASVspoof 5 fast file cache (this takes a few seconds)...")
        # 1. Scan the directory exactly ONCE
        all_flacs = glob.glob(os.path.join(audio_dir, "**", "*.flac"), recursive=True)

        # 2. Create a dictionary mapping: {"file_id": "full/path/to/file.flac"}
        file_lookup = {os.path.splitext(os.path.basename(f))[0]: f for f in all_flacs}

        # 3. Read the TSV line-by-line
        with open(proto, 'r') as f:
            for line in f:
                parts = line.strip().split()

                # The ASVspoof 5 label is actually at index 8!
                if len(parts) >= 9:
                    file_id = parts[1]
                    label_str = parts[8].lower()

                    # Soft check to safely catch "bonafide" or "bona_fide"
                    label = 0 if "bona" in label_str else 1

                    # Instant O(1) lookup
                    if file_id in file_lookup:
                        records.append({"path": file_lookup[file_id], "label": label, "source": "asvspoof5"})

    return pd.DataFrame(records)

def index_librispeech():
    audio_files = glob.glob(os.path.join(BASE_DIR, "LibriSpeech", "**", "*.flac"), recursive=True)
    records = [{"path": f, "label": 0, "source": "librispeech"} for f in audio_files]
    return pd.DataFrame(records)

def index_wavefake():
    audio_files = glob.glob(os.path.join(BASE_DIR, "WaveFake", "**", "*.wav"), recursive=True)
    records = [{"path": f, "label": 1, "source": "wavefake"} for f in audio_files]
    return pd.DataFrame(records)

def index_in_the_wild():
    meta_path = os.path.join(BASE_DIR, "In_The_Wild/extracted/release_in_the_wild/meta.csv")
    records = []
    if os.path.exists(meta_path):
        df_meta = pd.read_csv(meta_path)
        for _, row in df_meta.iterrows():
            file_path = os.path.join(BASE_DIR, "In_The_Wild/extracted/release_in_the_wild", row['file'])
            if os.path.exists(file_path):
                label = 0 if row['label'] == "bona-fide" else 1
                records.append({"path": file_path, "label": label, "source": "in_the_wild"})
    return pd.DataFrame(records)

# ============================================================================
# EPOCH GENERATION FUNCTION
# ============================================================================
def generate_epoch_manifest(epoch, master_df, target_real, target_fake):
    # Phase 1: Epochs 1 - 4
    if 1 <= epoch <= 4:
        real_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 0)].sample(int(target_real * 0.50), replace=True),
            master_df[(master_df['source'] == 'asvspoof2019') & (master_df['label'] == 0)].sample(int(target_real * 0.25), replace=True),
            master_df[(master_df['source'] == 'librispeech') & (master_df['label'] == 0)].sample(int(target_real * 0.25), replace=True)
        ])
        fake_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 1)].sample(int(target_fake * 0.65), replace=True),
            master_df[(master_df['source'] == 'asvspoof2019') & (master_df['label'] == 1)].sample(int(target_fake * 0.35), replace=True)
        ])

    # Phase 2: Epochs 5 - 10
    elif 5 <= epoch <= 10:
        real_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 0)].sample(int(target_real * 0.50), replace=True),
            master_df[(master_df['source'] == 'librispeech') & (master_df['label'] == 0)].sample(int(target_real * 0.35), replace=True),
            master_df[(master_df['source'] == 'asvspoof2019') & (master_df['label'] == 0)].sample(int(target_real * 0.15), replace=True)
        ])
        fake_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 1)].sample(int(target_fake * 0.40), replace=True),
            master_df[(master_df['source'] == 'wavefake') & (master_df['label'] == 1)].sample(int(target_fake * 0.45), replace=True),
            master_df[(master_df['source'] == 'asvspoof2019') & (master_df['label'] == 1)].sample(int(target_fake * 0.15), replace=True)
        ])

    # Phase 3: Epochs 11 - 16
    else:
        real_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 0)].sample(int(target_real * 0.40), replace=True),
            master_df[(master_df['source'] == 'in_the_wild') & (master_df['label'] == 0)].sample(int(target_real * 0.30), replace=True),
            master_df[(master_df['source'] == 'librispeech') & (master_df['label'] == 0)].sample(int(target_real * 0.30), replace=True)
        ])
        fake_pool = pd.concat([
            master_df[(master_df['source'] == 'asvspoof5') & (master_df['label'] == 1)].sample(int(target_fake * 0.35), replace=True),
            master_df[(master_df['source'] == 'in_the_wild') & (master_df['label'] == 1)].sample(int(target_fake * 0.35), replace=True),
            master_df[(master_df['source'] == 'wavefake') & (master_df['label'] == 1)].sample(int(target_fake * 0.30), replace=True)
        ])

    epoch_df = pd.concat([real_pool, fake_pool]).sample(frac=1.0, random_state=epoch).reset_index(drop=True)
    manifest_path = os.path.join(EPOCHS_DIR, f"manifest_epoch_{epoch:02d}.csv")
    epoch_df.to_csv(manifest_path, index=False)

    return manifest_path, len(epoch_df)

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print(f"[*] Cataloging datasets using {NUM_THREADS} threads...")

    # 1. Parallelize Dataset Indexing
    indexing_tasks = [
        index_asvspoof2019,
        index_asvspoof5,
        index_librispeech,
        index_wavefake,
        index_in_the_wild
    ]

    dataframes = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        future_to_task = {executor.submit(task): task.__name__ for task in indexing_tasks}

        for future in concurrent.futures.as_completed(future_to_task):
            task_name = future_to_task[future]
            try:
                df = future.result()
                dataframes.append(df)
                print(f"  [+] Completed {task_name} -> {len(df):,} items found.")
            except Exception as exc:
                print(f"  [!] {task_name} generated an exception: {exc}")

    master_df = pd.concat(dataframes, ignore_index=True)
    print(f"\n[+] Total indexed samples globally: {len(master_df):,}\n")

    # 2. Parallelize Epoch Manifest Generation
    print(f"[*] Generating 16 curriculum epochs using {NUM_THREADS} threads...")
    target_real = SAMPLES_PER_EPOCH // 2
    target_fake = SAMPLES_PER_EPOCH // 2

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        epoch_futures = [
            executor.submit(generate_epoch_manifest, epoch, master_df, target_real, target_fake)
            for epoch in range(1, 17)
        ]

        for future in concurrent.futures.as_completed(epoch_futures):
            try:
                manifest_path, count = future.result()
                print(f"  [+] Generated {manifest_path}: {count:,} items (50% Real / 50% Fake)")
            except Exception as exc:
                print(f"  [!] Epoch generation generated an exception: {exc}")

    print("\n[*] All epoch manifests generated successfully.")
