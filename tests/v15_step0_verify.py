"""Run the V15 Step 0 user path and verify its score, split, and tracking outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.v14.metrics import act_dcf, min_dcf
from src.v15.config import (
    ASVSPOOF5_CODEC_GRID, C07_MATRIX, DEV_ATTACKS, EVAL_FAMILIES, N_BOOT_DRAWS, PILOT_GATE_CODECS,
    REQUIRED_EVAL_CODECS, REQUIRED_EVAL_FAMILIES, V15_EXPERIMENTS_DIR, V15_LEDGER_PATH, V15_RUNS_DIR,
)
from src.v15.metrics_v15 import (
    compute_blended_score, dev_checkpoint_rank_score, evaluate_pilot_gates, fixed_first_window_min_dcf,
    paired_min_dcf_bootstrap, prepare_paired_frames, simultaneous_subgroup_bounds, tandem_interaction_analysis,
)
from src.v15.preregister import EXP_ID, FRESH_SHA256, PROTOCOLS, _protocol, run_preregistration


def score_fixture():
    rows = []
    for codec in REQUIRED_EVAL_CODECS:
        for speaker in range(8):
            rows.append((f"{codec}-{speaker}-bf", f"s{speaker}", 0, "", codec, -1.0))
            for i in range(100):
                attack = ("A18", "A28", "A17", "A24")[i % 4]
                rows.append((f"{codec}-{speaker}-{i}", f"s{speaker}", 1, attack, codec, -2.0 if i < 20 else 1.0))
    return pd.DataFrame(rows, columns=["utt_id", "speaker_id", "label", "attack_id", "codec_id", "score"])


class ScoreChecks(unittest.TestCase):
    def test_official_codec_grid(self):
        matrix = {}
        path = PROTOCOLS / "ASVspoof5.codec.config.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            for code, codec, quality, rate in list(csv.reader(stream))[1:]:
                if code.startswith("C") and code[1:].isdigit() and code != "C11":
                    grid = ASVSPOOF5_CODEC_GRID[f"C{int(code[1:]):02d}"]
                    self.assertEqual(grid["codec"], codec)
                    self.assertEqual(str(grid["bitrate_kbps"][int(quality) - 1]), rate)
                elif code.isdigit():
                    matrix[int(codec), int(quality)] = int(code)
        self.assertEqual(len(matrix), 25)
        self.assertEqual(matrix, C07_MATRIX)

    def test_score_direction_blending_window_and_ranking(self):
        labels = [0, 1]
        scores = [-1, 1]
        self.assertAlmostEqual(act_dcf(labels, scores, thr=0), 0)
        self.assertAlmostEqual(act_dcf(labels, scores[::-1], thr=0), 2.9)
        self.assertEqual(min_dcf(labels, scores)[0], 0)
        self.assertAlmostEqual(min_dcf(labels, scores[::-1])[0], 1)
        np.testing.assert_allclose(compute_blended_score([1], [3], "nes2net_x"), [1.3])
        np.testing.assert_allclose(compute_blended_score([1], None, "mhfa_disp"), [1.0])
        frame = pd.DataFrame({
            "utt_id": ["a", "b", "a", "b"], "win": [0, 0, 1, 1], "label": labels * 2,
            "logit": scores + scores[::-1], "mil_logit": scores + scores[::-1],
        })
        self.assertEqual(fixed_first_window_min_dcf(frame, mil_alpha=0.15)["min_dcf"], 0)
        with self.assertRaisesRegex(ValueError, "unique utterance IDs"):
            fixed_first_window_min_dcf(pd.concat([frame, frame.iloc[:1]]))
        rank = dev_checkpoint_rank_score(
            {"A09": {"min_dcf": 0.1}, "A10": {"min_dcf": 0.3}}, {"C04": 0.8, "C07": 0.2},
        )
        self.assertAlmostEqual(rank["rank_score"], 0.35)

    def test_exact_pairing(self):
        base = score_fixture().iloc[:101].copy()
        base["codec_id"] = ""
        alt = base.rename(columns={"utt_id": "utterance_id", "score": "candidate"}).iloc[::-1].copy()
        alt["codec_id"] = "-"
        a, b = prepare_paired_frames(base, alt, "score", "candidate")
        self.assertEqual(a["utterance_id"].tolist(), b["utterance_id"].tolist())
        self.assertEqual(set(b["codec_id"]), {"uncompressed"})
        for col, value, match in (
            ("utterance_id", "other-id", "utterance ID sets"),
            ("speaker_id", "another-speaker", "speaker_id"),
            ("speaker_id", "unknown", "known speaker"),
            ("attack_id", "different-attack", "attack_id"),
            ("label", 0, "label"),
            ("label", 0.2, "binary"),
            ("candidate", np.inf, "finite"),
            ("codec_id", "C04", "codec_id"),
            ("codec_id", None, "non-null"),
        ):
            bad = alt.copy()
            if col == "label":
                bad[col] = bad[col].astype(float)
            bad.loc[bad.index[0], col] = value
            with self.subTest(column=col, value=value), self.assertRaisesRegex(ValueError, match):
                prepare_paired_frames(base, bad, "score", "candidate")
        with self.assertRaisesRegex(ValueError, "unique utterance IDs"):
            prepare_paired_frames(base, pd.concat([alt, alt.iloc[:1]]), "score", "candidate")

    def test_simultaneous_identity_and_regression(self):
        base = score_fixture()
        boot = {"n_boot": 32, "min_valid_draws": 32, "seed": 1337}
        identity = simultaneous_subgroup_bounds(base, base, "score", "score", rel_margin=1.0, **boot)
        self.assertTrue(identity["all_point_pass"])
        self.assertFalse(identity["all_sim_ub_below_zero"])
        self.assertEqual(identity["n_joint_valid"], 32)
        for group in identity["groups"].values():
            self.assertEqual(group["D_obs"], 0)
            self.assertEqual(group["sim_ub95"], 0)

        cand = base.copy()
        cand.loc[cand["codec_id"].eq("C04") & cand["utt_id"].str.endswith(("-20", "-21", "-22")), "score"] = -2
        result = simultaneous_subgroup_bounds(base, cand, "score", "score", **boot)
        c04 = result["groups"]["codec:C04"]
        self.assertAlmostEqual(c04["rel_ratio"], 1.15)
        self.assertFalse(c04["point_pass"])
        self.assertGreater(c04["sim_ub95"], 0)
        self.assertFalse(result["all_point_pass"])
        self.assertFalse(result["all_sim_ub_below_zero"])

        perfect = base.assign(score=2 * base["label"] - 1)
        result = simultaneous_subgroup_bounds(perfect, cand, "score", "score", **boot)
        c04 = result["groups"]["codec:C04"]
        self.assertEqual(c04["base_min_dcf"], 0)
        self.assertTrue(np.isinf(c04["rel_ratio"]))
        self.assertFalse(c04["point_pass"])
        zero = simultaneous_subgroup_bounds(perfect, perfect, "score", "score", **boot)
        self.assertTrue(zero["all_point_pass"])
        with self.assertRaisesRegex(ValueError, "codec:C11"):
            missing = base[base["codec_id"].ne("C11")]
            simultaneous_subgroup_bounds(missing, missing, "score", "score", **boot)
        with self.assertRaisesRegex(ValueError, "family:CLONE"):
            missing = base[base["attack_id"].map(EVAL_FAMILIES).ne("CLONE")]
            simultaneous_subgroup_bounds(missing, missing, "score", "score", **boot)
        with self.assertRaisesRegex(ValueError, "joint-valid"):
            sparse = base[
                (base["speaker_id"].eq("s0") & base["label"].eq(0))
                | (base["speaker_id"].eq("s1") & base["label"].eq(1))
            ]
            simultaneous_subgroup_bounds(sparse, sparse, "score", "score", **boot)

    def test_pilot_and_tandem(self):
        base = score_fixture()
        cells = {name: base[base["codec_id"].eq(name)] for name in PILOT_GATE_CODECS}
        cells.update({name: base[base["codec_id"].eq("uncompressed")] for name in ("clean", "C11_proxy", "dac", "mimi")})
        treatment = {name: frame.copy() for name, frame in cells.items()}
        for name in PILOT_GATE_CODECS:
            frame = treatment[name]
            frame.loc[frame["label"].eq(1), "score"] = 1.0
        kwargs = {"score_col": "score", "min_spk_per_class": 8, "n_boot": 24, "min_valid_draws": 24}
        result = evaluate_pilot_gates(cells, treatment, **kwargs)
        self.assertTrue(result["gate_pass"])
        self.assertEqual(result["n_valid_draws"], 24)
        self.assertLess(result["macro_ci95_high"], 0)
        self.assertTrue(result["held_out_pass"])
        self.assertFalse(evaluate_pilot_gates(cells, cells, **kwargs)["gate_pass"])
        paired = paired_min_dcf_bootstrap(cells["C04"], treatment["C04"], "score", "score",
                                         n_boot=24, min_valid_draws=24)
        self.assertLess(paired["delta_ci95_high"], 0)

        clean = cells["clean"].assign(score=lambda x: 2 * x["label"] - 1)
        tandem = clean.assign(score=-clean["score"], root_id=clean["utt_id"], utt_id="rendered")
        interaction = tandem_interaction_analysis(clean, clean, clean, tandem.iloc[::-1],
                                                   fit_speakers={"s0"}, n_boot=20)
        self.assertEqual(interaction["n_fit_speakers"], 1)
        self.assertEqual(interaction["n_speakers"], 7)
        self.assertAlmostEqual(interaction["normalized_cost_contrast"], 2.9)
        self.assertAlmostEqual(interaction["cost_ci95_low"], 2.9)
        self.assertAlmostEqual(interaction["conditions"]["clean"]["roc_auc"], 1.0)


class PreregistrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger_before = V15_LEDGER_PATH.read_bytes() if V15_LEDGER_PATH.is_file() else None
        cls.result = run_preregistration()

    def test_archived_replay(self):
        replay = self.result["v14_replay"]
        np.testing.assert_allclose(
            [replay["metrics"]["eer"], replay["metrics"]["min_dcf"]],
            [0.02041666666666664, 0.05254999999999996], atol=1e-12, rtol=0,
        )
        self.assertEqual(set(replay["per_family"]), set(REQUIRED_EVAL_FAMILIES))
        self.assertEqual(set(replay["per_codec"]), set(REQUIRED_EVAL_CODECS))
        self.assertEqual(replay["paired_identity"]["n_valid_boot"], N_BOOT_DRAWS)
        self.assertEqual(replay["subgroup_identity"]["n_joint_valid"], N_BOOT_DRAWS)
        self.assertEqual(replay["subgroup_identity"]["n_discarded"], 0)
        self.assertTrue(all(abs(group["sim_ub95"]) <= 1e-12 for group in replay["subgroup_identity"]["groups"].values()))

    def test_fresh_union_and_dev_partition(self):
        audit = self.result["fresh_slice_audit"]
        self.assertEqual(len(audit["manifests"]), 3)
        self.assertGreater(audit["parquets_scanned"], 0)
        self.assertGreater(audit["parquets_with_eval_ids"], 0)
        self.assertEqual(audit["f1_f2_utterance_overlap"], 0)
        self.assertEqual(audit["f1_f2_codec_root_overlap"], 0)
        for name, digest in FRESH_SHA256.items():
            row = audit["slices"][name]
            self.assertEqual(row["sha256"], digest)
            self.assertEqual(row["n_roots"], 24000)
            self.assertEqual(row["prior_utterance_overlap"], 0)
            self.assertEqual(row["prior_codec_root_overlap"], 0)

        path = V15_EXPERIMENTS_DIR / "dev_split.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), self.result["dev_split"]["sha256"])
        dev = json.loads(path.read_text())
        dev_protocol = _protocol("dev.track_1", ["spk", "utt", "attack", "key"]).set_index("utt")
        picked = set(dev["dev_ckpt_panel_speakers"])
        self.assertEqual(len(picked), round(dev["n_dev_speakers"] / 4))
        self.assertEqual(len(dev["dev_2400_panel"]), 2400)
        self.assertEqual(set(dev["dev_2400_panel"].values()), picked)
        self.assertEqual(len(dev["dev_cal_folds"]), 5)
        seen, seen_ids = set(picked), set(dev["dev_ckpt_partition_utterance_ids"])
        self.assertTrue(set(dev["dev_2400_panel"]) <= seen_ids)
        for fold in dev["dev_cal_folds"].values():
            refs = dev_protocol.loc[fold["utterance_ids"]]
            self.assertEqual(set(refs["key"]), {"bonafide", "spoof"})
            self.assertEqual(set(refs.loc[refs["key"].eq("spoof"), "attack"]), set(DEV_ATTACKS))
            speakers, utts = set(refs["spk"]), set(refs.index)
            self.assertEqual(speakers, set(fold["speaker_ids"]))
            self.assertFalse(speakers & seen)
            self.assertFalse(utts & seen_ids)
            seen.update(speakers)
            seen_ids.update(utts)
        self.assertEqual(len(seen_ids), 10000)
        self.assertEqual(len(seen), dev["n_dev_speakers"])
        for split in ("train", "eval.track_1"):
            self.assertFalse(seen & set(_protocol(split, ["spk"])["spk"]))

    def test_artifact_records_and_offline_wandb(self):
        path = V15_EXPERIMENTS_DIR / "preregistration.json"
        registered = json.loads(path.read_text())
        self.assertEqual(registered, json.loads((V15_RUNS_DIR / f"{EXP_ID}.json").read_text()))
        self.assertEqual(registered["wandb_run_id"], self.result["wandb_run_id"])
        run_folder = Path(registered["wandb_dir"])
        self.assertTrue(run_folder.name.startswith("offline-run-"))
        config = yaml.safe_load((run_folder / "files" / "config.yaml").read_text())
        summary = json.loads((run_folder / "files" / "wandb-summary.json").read_text())
        self.assertEqual(config["exp_id"]["value"], EXP_ID)
        self.assertEqual(config["config_sha256"]["value"], registered["config_sha256"])
        self.assertEqual(summary["run_status"], "completed")
        self.assertTrue((run_folder / f'run-{registered["wandb_run_id"]}.wandb').is_file())
        ledger_after = V15_LEDGER_PATH.read_bytes() if V15_LEDGER_PATH.is_file() else None
        self.assertEqual(ledger_after, self.ledger_before)
        checkpoint = registered["checkpoint_residency"]
        if checkpoint["status"] == "verified":
            self.assertEqual(checkpoint["three_separate_models"]["fp16"]["bytes"], 2 * sum(
                row["total_params"] for row in checkpoint["members"].values()
            ))
            self.assertLess(checkpoint["two_backbones_shared_xlsr"]["fp16"]["bytes"],
                            checkpoint["three_separate_models"]["fp16"]["bytes"])
        external = registered["external_itw"]
        if "manifest_path" in external:
            path = V15_EXPERIMENTS_DIR / "external_itw_frozen_manifest.csv"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), external["manifest_sha256"])
            frame = pd.read_csv(path)
            self.assertEqual(list(frame.columns), ["utterance_id", "speaker", "speaker_key", "label"])
            self.assertTrue(frame["utterance_id"].is_unique)
            self.assertLessEqual(len(frame), 8000)
        else:
            self.assertIn(external["status"], {"labels_unavailable", "speaker_metadata_unavailable"})
            self.assertTrue(external["error"])


if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    sys.exit(0 if program.result.wasSuccessful() else 1)
