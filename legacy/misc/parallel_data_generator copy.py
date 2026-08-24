import os
import multiprocessing
import pandas as pd
import numpy as np
import torch
import torchaudio
import torchaudio.functional as aF
import soundfile as sf
import concurrent.futures
from tqdm import tqdm
import glob

# ============================================================================
# CONFIGURATION
# ============================================================================
OUTPUT_DIR = "baked_telephony_dataset_32bit"
MANIFESTS_DIR = "epoch_manifests"
NUM_PROCESSES = 5  
TARGET_SR = 16000
TARGET_LEN = 64000

# Toggle: True = 32-bit Float WAV (Higher precision, ~256 KB per file)
# Toggle: False = 16-bit Integer FLAC (Lossless compression, ~128 KB per file)
USE_32_BIT_FLOAT = True  

def apply_telephony_filter(waveform, sr):
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    if sr != TARGET_SR:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)(waveform)

    length = waveform.shape[1]
    if length > TARGET_LEN:
        start = torch.randint(0, length - TARGET_LEN + 1, (1,)).item()
        waveform = waveform[:, start:start + TARGET_LEN]
    elif length < TARGET_LEN:
        waveform = torch.nn.functional.pad(waveform, (0, TARGET_LEN - length))

    wf = aF.highpass_biquad(waveform, TARGET_SR, cutoff_freq=300.0)
    wf = aF.lowpass_biquad(wf, TARGET_SR, cutoff_freq=3400.0)
    mu_encoded = aF.mu_law_encoding(wf, quantization_channels=256)
    wf_degraded = aF.mu_law_decoding(mu_encoded, quantization_channels=256)

    return wf_degraded

def process_file(args):
    source_path, dest_path_base, label = args
    try:
        # Determine format extension based on toggle
        ext = ".wav" if USE_32_BIT_FLOAT else ".flac"
        dest_path = dest_path_base + ext
        
        if not os.path.exists(dest_path):
            data, sr = sf.read(source_path)
            waveform = torch.from_numpy(data).float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)  
            else:
                waveform = waveform.T  
                
            processed_wf = apply_telephony_filter(waveform, sr)
            
            # Route to correct bit-depth and codec
            if USE_32_BIT_FLOAT:
                sf.write(dest_path, processed_wf.squeeze(0).numpy(), TARGET_SR, subtype='FLOAT')
            else:
                sf.write(dest_path, processed_wf.squeeze(0).numpy(), TARGET_SR, subtype='PCM_16')
                
        return {"path": dest_path, "label": label, "status": "success"}
    except Exception as e:
        print(f"  ⚠️ Error processing {source_path}: {e}")
        return {"path": source_path, "label": label, "status": f"error: {str(e)}"}

def bake_manifest(manifest_path, output_subfolder):
    print(f"\n[*] Baking {output_subfolder}...")
    df = pd.read_csv(manifest_path)

    os.makedirs(os.path.join(OUTPUT_DIR, output_subfolder, "0_real"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, output_subfolder, "1_spoof"), exist_ok=True)

    tasks = []
    for idx, row in df.iterrows():
        label = int(row['label'])
        label_dir = "1_spoof" if label == 1 else "0_real"
        # Omit extension here so the worker can append .wav or .flac dynamically
        filename_base = f"sample_{idx:05d}"
        dest_path_base = os.path.join(OUTPUT_DIR, output_subfolder, label_dir, filename_base)
        tasks.append((row['path'], dest_path_base, label))

    baked_records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_PROCESSES) as executor:
        results = list(tqdm(executor.map(process_file, tasks), total=len(tasks), desc="Processing"))

    for res in results:
        if res["status"] == "success":
            baked_records.append({"path": res["path"], "label": res["label"]})

    baked_df = pd.DataFrame(baked_records)
    baked_manifest = os.path.join(OUTPUT_DIR, f"{output_subfolder}_manifest.csv")
    baked_df.to_csv(baked_manifest, index=False)
    print(f"    Saved mapped manifest to {baked_manifest}")

# ============================================================================
# EXECUTION
# ============================================================================
if __name__ == "__main__":
    multiprocessing.set_start_method('fork', force=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    manifest_files = sorted(glob.glob(os.path.join(MANIFESTS_DIR, "manifest_epoch_*.csv")))
    for idx, m_file in enumerate(manifest_files):
        epoch_str = f"epoch_{idx+1:02d}"
        bake_manifest(m_file, epoch_str)

    print("\n[*] Building Static Validation Set...")
    base = "audio_deepfake_datasets"
    val_records = []

    # A. Grab 5,000 ASVspoof 5 Dev Files (2,500 Real / 2,500 Fake)
    asv5_dev_proto = os.path.join(base, "ASVspoof_5/protocols/ASVspoof5.dev.track_2.trial.tsv")
    asv5_dev_dir = os.path.join(base, "ASVspoof_5/dev")
    if os.path.exists(asv5_dev_proto):
        all_dev_flacs = glob.glob(os.path.join(asv5_dev_dir, "**", "*.flac"), recursive=True)
        lookup = {os.path.splitext(os.path.basename(f))[0]: f for f in all_dev_flacs}
        
        reals, fakes = [], []
        with open(asv5_dev_proto, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) > 1:
                    fid = parts[1]
                    line_lower = line.lower()
                    if "bona" in line_lower:
                        lbl = 0
                    elif "spoof" in line_lower:
                        lbl = 1
                    else:
                        continue
                        
                    if fid in lookup:
                        (fakes if lbl == 1 else reals).append({"path": lookup[fid], "label": lbl})
        
        if len(reals) > 0 and len(fakes) > 0:
            val_records.extend(pd.DataFrame(reals).sample(min(2500, len(reals))).to_dict('records'))
            val_records.extend(pd.DataFrame(fakes).sample(min(2500, len(fakes))).to_dict('records'))
        else:
            print("⚠️ Failed to parse ASVspoof 5 Dev labels. Check protocol format.")

    # B. Grab 5,000 ASVspoof 2019 Dev Files (2,500 Real / 2,500 Fake)
    asv19_dev_proto = os.path.join(base, "ASVspoof_2019_LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    asv19_dev_dir = os.path.join(base, "ASVspoof_2019_LA/ASVspoof2019_LA_dev/flac")
    if os.path.exists(asv19_dev_proto):
        reals, fakes = [], []
        with open(asv19_dev_proto, 'r') as f:
            for line in f:
                parts = line.strip().split()
                fpath = os.path.join(asv19_dev_dir, f"{parts[1]}.flac")
                if os.path.exists(fpath):
                    lbl = 0 if parts[4] == "bonafide" else 1
                    (fakes if lbl == 1 else reals).append({"path": fpath, "label": lbl})

        val_records.extend(pd.DataFrame(reals).sample(2500).to_dict('records'))
        val_records.extend(pd.DataFrame(fakes).sample(2500).to_dict('records'))

    pd.DataFrame(val_records).to_csv(os.path.join(OUTPUT_DIR, "raw_val_manifest.csv"), index=False)
    bake_manifest(os.path.join(OUTPUT_DIR, "raw_val_manifest.csv"), "static_val_set")

    print("\n[+] Dataset Baking Complete! Zip the 'baked_telephony_dataset' folder for your friend.")