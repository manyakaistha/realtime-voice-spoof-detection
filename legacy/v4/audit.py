"""Leakage audit: hard gates. The build refuses to emit manifests on any violation."""

from config import ASV5_UNSEEN_VC_ATTACKS, ADVERSARIAL
from dedup import LINEAGE_LIMITATION_STATEMENT


def leakage_audit(splits: dict, dup_df) -> tuple:
    """Returns (report, ok). Any violation makes ok False and fails the build."""
    report = {"lineage_limitation": LINEAGE_LIMITATION_STATEMENT, "checks": {}, "violations": []}

    def col_set(df, col):
        if df is None or len(df) == 0 or col not in df.columns:
            return set()
        return set(df.loc[df[col].astype(str) != "", col].astype(str))

    train = splits.get("train")
    checks = report["checks"]

    for other_name in ["dev", "vc_dev", "clone_dev", "unseen_vc_test"]:
        other = splits.get(other_name)
        if other is None or len(other) == 0:
            continue
        spk = col_set(train, "speaker_id") & col_set(other, "speaker_id")
        lin = col_set(train, "lineage_id") & col_set(other, "lineage_id")
        checks[f"train_vs_{other_name}_speaker_overlap"] = len(spk)
        checks[f"train_vs_{other_name}_lineage_overlap"] = len(lin)
        if spk:
            report["violations"].append(
                f"train/{other_name} share {len(spk)} speakers e.g. {sorted(spk)[:5]}")
        if lin:
            report["violations"].append(
                f"train/{other_name} share {len(lin)} lineages e.g. {sorted(lin)[:5]}")

    # Unseen-VC test must use generators the model has never trained on.
    unseen = splits.get("unseen_vc_test")
    if unseen is not None and len(unseen):
        gen_overlap = col_set(train, "generator_id") & col_set(unseen, "generator_id")
        checks["unseen_vc_generator_overlap"] = len(gen_overlap)
        if gen_overlap:
            report["violations"].append(
                f"unseen_vc_test shares generators with train: {sorted(gen_overlap)}")
        attacks = set(unseen.loc[unseen["label"] == 1, "attack_id"].astype(str))
        checks["unseen_vc_attacks"] = sorted(attacks)
        if attacks - ASV5_UNSEEN_VC_ATTACKS:
            report["violations"].append(
                f"unseen_vc_test must contain only {sorted(ASV5_UNSEEN_VC_ATTACKS)}, "
                f"found {sorted(attacks)}")

    # Chatterbox clones inherit their reference speaker's voice, so a clone in
    # train whose reference speaker is evaluated later is speaker leakage even
    # though no audio file is shared. This is only visible because
    # index_chatterbox() emits speakers in the SOURCE corpus namespace.
    if train is not None and len(train):
        cb_train = col_set(train[train["source_dataset"] == "chatterbox"], "speaker_id")
        held = set()
        for other_name in ["dev", "vc_dev", "clone_dev", "unseen_vc_test",
                           "external_asvspoof5eval", "external_asvspoof2021df",
                           "external_inthewild"]:
            held |= col_set(splits.get(other_name), "speaker_id")
        cb_overlap = cb_train & held
        checks["chatterbox_reference_speaker_overlap"] = len(cb_overlap)
        if cb_overlap:
            report["violations"].append(
                f"{len(cb_overlap)} Chatterbox training clones reference held-out "
                f"speakers e.g. {sorted(cb_overlap)[:5]}")

    # GRL domain targets must be well-formed in the shipped training manifest.
    if train is not None and len(train):
        gid = train["generator_id"].astype(str)
        n_blank = int(((train["label"] == 1) & (gid == "")).sum())
        n_named_real = int(((train["label"] == 0) & (gid != "")).sum())
        checks["train_spoof_without_generator_id"] = n_blank
        checks["train_real_with_generator_id"] = n_named_real
        checks["train_generators"] = int(
            train.loc[train["label"] == 1, "generator_id"].nunique())
        if n_blank:
            report["violations"].append(
                f"{n_blank} training spoof rows have no generator_id (DA head target)")
        if n_named_real:
            report["violations"].append(
                f"{n_named_real} training bona fide rows carry a generator_id")

    # External corpora must never appear in training.
    train_paths = set(train["path"]) if train is not None else set()
    for ext_name in ["external_asvspoof5eval", "external_asvspoof2021df", "external_inthewild"]:
        ext = splits.get(ext_name)
        if ext is None or len(ext) == 0:
            continue
        overlap = train_paths & set(ext["path"])
        checks[f"{ext_name}_in_training"] = len(overlap)
        if overlap:
            report["violations"].append(f"{ext_name} has {len(overlap)} rows inside training")

    # ADVERSARIAL must never be trained.
    n_adv = 0
    if train is not None and len(train):
        n_adv = int((train["attack_type"] == ADVERSARIAL).sum())
    checks["adversarial_rows_in_training"] = n_adv
    if n_adv:
        report["violations"].append(f"{n_adv} ADVERSARIAL rows entered training")

    # Confirmed cross-split duplicates.
    n_cross_dup = 0
    if len(dup_df):
        cross = dup_df[
            (dup_df["split_a"] != dup_df["split_b"])
            & dup_df["match_type"].isin(["exact", "normalized_content"])
        ]
        n_cross_dup = len(cross)
    checks["confirmed_cross_split_duplicates"] = n_cross_dup
    if n_cross_dup:
        report["violations"].append(f"{n_cross_dup} confirmed cross-split duplicate pairs")

    report["passed"] = len(report["violations"]) == 0
    return report, report["passed"]
