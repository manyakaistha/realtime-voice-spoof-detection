"""Score a frozen V9 checkpoint on the held-out ASVspoof5 A17-A32 partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import CHECKPOINT, EVAL_BATCH_SIZE, EVAL_FAMILIES, EVAL_MANIFEST, NUM_WORKERS
from dataset import AudioDataset
from metrics import aggregate, dcf_at, eer, min_dcf, per_attack, per_codec, per_family
from model import DetectorV9, load_trainable_state


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(checkpoint=CHECKPOINT, manifest=EVAL_MANIFEST, out_prefix="v9_eval",
             external=False):
    device = choose_device()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("version") != 9 or saved.get("score_direction") != "higher_is_spoof":
        raise ValueError("Not a compatible V9 checkpoint")
    ds = AudioDataset(manifest)
    if not external:
        attacks = set(ds.df.loc[ds.df.label == 1, "attack_id"].astype(str))
        expected = {f"A{i:02d}" for i in range(17, 33)}
        if not attacks <= expected or not attacks:
            raise ValueError(f"Expected ASVspoof5 eval attacks A17-A32; got {attacks}")
        if set(ds.df["partition"].astype(str)) != {"eval"}:
            raise ValueError("Evaluation manifest contains a non-eval partition")
    loader = DataLoader(ds, batch_size=EVAL_BATCH_SIZE, num_workers=NUM_WORKERS,
                        pin_memory=device.type == "cuda", shuffle=False)
    model = DetectorV9(saved["pretrained"], variant=saved["model_variant"]).to(device)
    load_trainable_state(model, saved["model_state_dict"])
    model.eval()
    labels, rows = [], []
    scores = {"ssl": [], "spectral": []}
    for batch_no, (wave, y, row) in enumerate(loader):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            output = model(wave.to(device, non_blocking=True))
        labels.extend(y.tolist())
        rows.extend(row.tolist())
        for name in scores:
            scores[name].extend(output[name].float().cpu().tolist())
        if batch_no % 50 == 0:
            print(f"[eval] batch {batch_no}/{len(loader)}", flush=True)
    agg_labels, ssl, spectral, agg_rows = aggregate(rows, labels,
                                                    scores["ssl"], scores["spectral"])
    ssl_weight = float(saved["dev"]["ssl_fusion_weight"])
    fused = [ssl_weight * a + (1 - ssl_weight) * b for a, b in zip(ssl, spectral)]
    selected = ds.df.iloc[agg_rows].reset_index(drop=True)
    attack_ids = selected["attack_id"].astype(str).tolist()
    codecs = selected["codec_id"].astype(str).tolist() if "codec_id" in selected else [""] * len(selected)
    threshold = float(saved["dev"]["threshold"])
    labels_np = np.asarray(agg_labels, dtype=int)
    decisions = np.asarray(fused) >= threshold
    n_real = int((labels_np == 0).sum())
    n_spoof = int((labels_np == 1).sum())
    false_positive = int(((labels_np == 0) & decisions).sum())
    false_negative = int(((labels_np == 1) & ~decisions).sum())
    report = {
        "evaluation_corpus": "external" if external else "ASVspoof5_inspected_subset_diagnostic",
        "is_fresh_held_out_test": False if not external else None,
        "model_variant": saved["model_variant"],
        "checkpoint_epoch": int(saved["epoch"]),
        "dev_selection": float(saved["dev"]["selection"]),
        "dev_threshold": threshold,
        "ssl_fusion_weight": ssl_weight,
        "n_utterances": len(agg_labels), "n_windows": len(labels),
        "pooled_eer": eer(agg_labels, fused)[0],
        "pooled_min_dcf": min_dcf(agg_labels, fused)[0],
        "dcf_at_dev_threshold": dcf_at(agg_labels, fused, threshold),
        "fixed_threshold_counts": {
            "n_real": n_real, "n_spoof": n_spoof,
            "false_positive_real_as_spoof": false_positive,
            "false_negative_spoof_as_real": false_negative,
            "real_accuracy": 1 - false_positive / n_real,
            "spoof_accuracy": 1 - false_negative / n_spoof,
        },
        "ssl_eer": eer(agg_labels, ssl)[0],
        "spectral_eer": eer(agg_labels, spectral)[0],
        "per_attack": per_attack(agg_labels, fused, attack_ids),
        "per_family": per_family(agg_labels, fused, attack_ids, EVAL_FAMILIES),
        "per_codec": per_codec(agg_labels, fused, codecs),
    }
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    def utterance_id(path):
        stem = Path(path).stem
        while stem.startswith("eval__"):
            stem = stem[len("eval__"):]
        return stem

    frame = pd.DataFrame({
        "utterance_id": selected["path"].map(utterance_id).tolist(),
        "path": selected["path"].tolist(), "label": agg_labels,
        "attack_id": attack_ids, "codec_id": codecs,
        "spoof_score": fused, "bonafide_score": [-x for x in fused],
        "ssl_score": ssl, "spectral_score": spectral,
    })
    frame.to_csv(f"{prefix}_scores.csv", index=False)
    frame[["utterance_id", "bonafide_score"]].to_csv(
        f"{prefix}_bonafide_scores.txt", sep=" ", header=False, index=False)
    Path(f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Eval: {report['n_utterances']:,} utterances; EER {report['pooled_eer'] * 100:.2f}%; "
          f"minDCF {report['pooled_min_dcf']:.4f}; "
          f"DCF at dev threshold {report['dcf_at_dev_threshold']:.4f}")
    print(f"At dev threshold: real accuracy {report['fixed_threshold_counts']['real_accuracy'] * 100:.2f}%, "
          f"spoof accuracy {report['fixed_threshold_counts']['spoof_accuracy'] * 100:.2f}%")
    print("Per attack EER (%):", {a: round(v["eer"] * 100, 2)
                                  for a, v in report["per_attack"].items()})
    print("Per codec EER (%):", {a: round(v["eer"] * 100, 2)
                                 for a, v in report["per_codec"].items()})
    print("Per family EER (%):", {a: round(v["eer"] * 100, 2)
                                  for a, v in report["per_family"].items()})
    print(f"Saved {prefix}_scores.csv, {prefix}_bonafide_scores.txt, "
          f"and {prefix}_metrics.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--manifest", default=EVAL_MANIFEST)
    parser.add_argument("--out-prefix", default="v9_eval")
    parser.add_argument("--external", action="store_true",
                        help="accept any labelled manifest instead of ASVspoof5 eval")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.out_prefix, args.external)
