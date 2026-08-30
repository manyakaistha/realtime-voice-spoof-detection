import pandas as pd
import shutil
from pathlib import Path
from tqdm import tqdm

def package_minimal_dataset():
    out_dir = Path("minimal_export")
    audio_out = out_dir / "real_audio"
    audio_out.mkdir(parents=True, exist_ok=True)
    
    # 1. Load the discovery metadata
    index_df = pd.read_csv("chatterbox_synthetic_dataset/metadata/source_audio_index.csv")
    speakers_df = pd.read_csv("chatterbox_synthetic_dataset/metadata/speakers.csv")

    # 2. Select speakers with >= 10s audio (Chatterbox zero-shot minimum)
    viable_speakers = speakers_df[speakers_df["total_duration_sec"] >= 10.0].copy()
    
    train_speakers = viable_speakers[viable_speakers["split"] == "train"]
    val_speakers = viable_speakers[viable_speakers["split"] == "val"]
    
    # Stratified sample by corpus to preserve source diversity
    n_train_target = 1200
    n_val_target = 150
    
    train_sampled = train_speakers.groupby("source_corpus", group_keys=False).apply(
        lambda grp: grp.sample(min(len(grp), max(1, int(n_train_target * len(grp) / len(train_speakers)))), random_state=42)
    )
    val_sampled = val_speakers.groupby("source_corpus", group_keys=False).apply(
        lambda grp: grp.sample(min(len(grp), max(1, int(n_val_target * len(grp) / len(val_speakers)))), random_state=42)
    )
    
    selected_speakers = pd.concat([train_sampled, val_sampled]).drop_duplicates(subset=["speaker_id"])
    selected_spk_set = set(selected_speakers["speaker_id"])
    selected_audio = index_df[index_df["speaker_id"].isin(selected_spk_set)].copy()
    
    n_train_actual = (selected_speakers["split"] == "train").sum()
    n_val_actual = (selected_speakers["split"] == "val").sum()
    
    print(f"Selected {len(selected_speakers)} speakers: {n_train_actual} train / {n_val_actual} val")
    print(f"Corpora distribution:\n{selected_speakers.groupby(['source_corpus', 'split']).size()}")
    print(f"\nExporting {len(selected_audio)} total audio files to '{out_dir}/' ...")
    
    # 3. Copy files into a flat structure
    new_paths = []
    spk_split_map = dict(zip(selected_speakers["speaker_id"], selected_speakers["split"]))
    
    for _, row in tqdm(selected_audio.iterrows(), total=len(selected_audio), desc="Copying audio"):
        src = Path(row["path"])
        split = spk_split_map[row["speaker_id"]]
        safe_speaker = str(row["speaker_id"]).replace(":", "_").replace("/", "_")
        
        dst_name = f"{split}_{row['source_corpus']}_{safe_speaker}_{src.name}"
        dst = audio_out / dst_name
        
        if not dst.exists():
            shutil.copy2(src, dst)
        new_paths.append(f"real_audio/{dst_name}")
        
    selected_audio["path"] = new_paths
    
    # 4. Save metadata for friend's run
    selected_audio.to_csv(out_dir / "minimal_audio_index.csv", index=False)
    selected_speakers.to_csv(out_dir / "minimal_speakers.csv", index=False)
    
    print(f"\nPackaging complete! Output folder: {out_dir.resolve()}")
    print("Zip 'minimal_export' along with 'generate_chatterbox_dataset.py'.")

if __name__ == "__main__":
    package_minimal_dataset()