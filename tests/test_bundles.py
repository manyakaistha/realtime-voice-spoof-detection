"""Checkpoint-dependent tests. They skip unless the bundles and backbones are available locally.

Environment:
  RVSD_BUNDLE_DIR  directory containing ``v14/`` and ``v16/`` bundles (checkpoints in the layouts the
                   ensemble configs describe)
  RVSD_AUDIO_DIR   optional; directory with the In-the-Wild FLAC files named in tests/data/archived_itw_llr.json
  HF_HOME / HF_HUB_CACHE and HF_HUB_OFFLINE=1 must make microsoft/wavlm-large and
  facebook/wav2vec2-xls-r-300m resolvable.
"""
import json
import os
from pathlib import Path

import pytest
import yaml

from rvsd.inference import Ensemble
from rvsd.models import build_from_checkpoint, read_checkpoint, sha256_file

CONFIGS = Path(__file__).resolve().parents[1] / "src" / "rvsd" / "configs"
DATA = Path(__file__).resolve().parent / "data" / "archived_itw_llr.json"

pytestmark = pytest.mark.usefixtures("bundle_root", "hf_backbones_available")


def _members(system):
    return yaml.safe_load((CONFIGS / f"{system}_ensemble.yaml").read_text())["members"]


@pytest.mark.parametrize("system", ["v14", "v16"])
def test_every_member_checkpoint_loads_strictly(bundle_root, system):
    for m in _members(system):
        path = bundle_root / system / m["file"]
        assert sha256_file(path) == m["sha256"]
        det = build_from_checkpoint(read_checkpoint(path))  # strict load of the merged state
        assert det.arch == m["arch"]


@pytest.mark.parametrize("system", ["v14", "v16"])
def test_wrong_hash_is_rejected(bundle_root, tmp_path, system):
    cfg = yaml.safe_load((CONFIGS / f"{system}_ensemble.yaml").read_text())
    cfg["members"][0]["sha256"] = "0" * 64
    bad = tmp_path / f"{system}_ensemble.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(RuntimeError, match="SHA-256"):
        Ensemble.from_bundle(bundle_root / system, system, device="cpu", config=bad)


@pytest.mark.parametrize("system", ["v14", "v16"])
def test_archived_itw_scores_reproduce(bundle_root, system):
    audio = os.environ.get("RVSD_AUDIO_DIR")
    if not audio or not Path(audio).is_dir():
        pytest.skip("RVSD_AUDIO_DIR not set")
    ref = json.loads(DATA.read_text())
    clips = ref["clips"]
    ens = Ensemble.from_bundle(bundle_root / system, system, device="cpu")
    results = ens.score_files([Path(audio) / f"{c['utt_id']}.flac" for c in clips])
    for r, c in zip(results, clips):
        archived = c[f"{system}_llr"]
        assert abs(r.llr - archived) < ref["tolerance_llr"], (c["utt_id"], r.llr, archived)
        assert (r.llr >= ens.threshold) == (archived >= ens.threshold)


def test_altered_lock_digest_is_rejected(bundle_root, tmp_path):
    src = bundle_root / "v16"
    if not (src / "candidate_lock.json").is_file():
        pytest.skip("bundle has no candidate_lock.json")
    for f in src.iterdir():
        if f.name != "candidate_lock.json":
            (tmp_path / f.name).symlink_to(f.resolve())
    lock = json.loads((src / "candidate_lock.json").read_text())
    first = next(iter(lock["members"]))
    lock["members"][first]["sha256"] = "0" * 64
    (tmp_path / "candidate_lock.json").write_text(json.dumps(lock))
    with pytest.raises(RuntimeError, match="SHA-256"):
        Ensemble.from_bundle(tmp_path, "v16", device="cpu")
