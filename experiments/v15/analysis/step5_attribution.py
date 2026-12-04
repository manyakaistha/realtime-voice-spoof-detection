"""Step 5 CPU error attribution: does V15 Nes2Net fix errors the V14 duo (WavLM-MHFA + XLS-R AASIST) misses?
Run: .venv/bin/python experiments/v15/analysis/step5_attribution.py  (reads calibration_report.json score_inputs; dev cal_0..4 rows only)"""
import json, numpy as np
from pathlib import Path
from src.v14.calibrate_ensemble import apply_calibrator
from src.v14.metrics import min_dcf, eer
from src.v15.calibrate_v15 import DEFAULT_DEV_SPLIT, DEV_SPLIT_SHA256, load_split, load_member_scores, assemble_table
rep = json.loads(Path("<EXTERNAL_VOLUME> volume/v15/step5_calibration/calibration_report.json").read_text())
paths = {k: Path(v["path"]) for k, v in rep["score_inputs"].items()}
panel, folds, _, fs = load_split(DEFAULT_DEV_SPLIT, DEV_SPLIT_SHA256)
t = assemble_table({n: load_member_scores(p, n, panel, folds, fs)[0] for n, p in paths.items()})
y = t["label"].to_numpy(int); conds = t["condition"].to_numpy(object).astype(str)
n14, n15 = "v14-w3-xlsr-nes2net-hard", "v15-step4-nes2net-full"
duo = ["v14-w2-wavlmlarge-mhfa", "v14-w2-xlsr-aasist"]
cal = json.loads(Path("src/v14/data/stage4_calibrator_frozen.json").read_text())
fz = apply_calibrator(cal, {n: t[n].to_numpy() for n in cal["model_names"]})
z = lambda n: (t[n] - t[n].mean()) / t[n].std()
dz = (z(duo[0]) + z(duo[1])).to_numpy() / 2
# per-member operating threshold at equal 5% bona-fide FPR on all rows
def thr(s): return np.quantile(s[y == 0], 0.95)
res = {}
for name, s in [("duo", dz), ("nes14", z(n14).to_numpy()), ("nes15", z(n15).to_numpy())]:
    res[name] = s > thr(s)
sp = y == 1
print("n_spoof", int(sp.sum()), "n_bona", int((~sp).sum()))
for nm in ("duo", "nes14", "nes15"): print(nm, "TPR@5%FPR", round(float(res[nm][sp].mean()), 4))
miss_duo = sp & ~res["duo"]
print("duo misses:", int(miss_duo.sum()))
print("  of which nes15 catches:", int((miss_duo & res["nes15"]).sum()), " nes14 catches:", int((miss_duo & res["nes14"]).sum()))
fixed = sp & res["nes15"] & ~res["nes14"]; broke = sp & ~res["nes15"] & res["nes14"]
print("nes15 vs nes14 spoof flips: fixed", int(fixed.sum()), "broke", int(broke.sum()),
      "| fixed&duo_already_right", int((fixed & res["duo"]).sum()), "fixed&duo_miss", int((fixed & ~res["duo"]).sum()))
print("per-condition TPR@5%FPR delta nes15-nes14 / and share of nes15-fixes that duo already catches:")
for c in sorted(set(conds)):
    m = sp & (conds == c)
    f = fixed & (conds == c)
    print(f"  {c:10s} d_tpr={res['nes15'][m].mean()-res['nes14'][m].mean():+.3f} fixes={int(f.sum()):4d} duo_redundant={(f&res['duo']).sum()/max(f.sum(),1):.2f}")
cor = np.corrcoef(np.vstack([z(duo[0]), z(duo[1]), z(n14), z(n15)]))
print("score corr [mhfa,aasist,nes14,nes15]:\n", np.round(cor, 3))
