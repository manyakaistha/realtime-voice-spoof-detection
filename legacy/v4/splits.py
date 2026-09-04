"""GRL domain-target invariant check, and leakage-free split assignment
(spec: identify groups -> assign groups -> sample -- never assign splits to
individual files).
"""

import random

import pandas as pd

from config import ADVERSARIAL, ASV5_DEV_SPLIT_FRACTIONS, ASV5_UNSEEN_VC_ATTACKS, SPEAKER_SPLIT_SEED
from indexers import log


def assert_generator_ids(master: pd.DataFrame) -> bool:
    """Every spoof row has a domain; no bona fide row does.

    The Domain-Adversarial Head turns `generator_id` into a categorical target. A
    spoof row with an empty id would either crash the embedding lookup or, worse,
    silently collapse several unrelated generators into one "" class and teach
    the GRL to be invariant to a distinction that does not exist. A bona fide row
    with a non-empty id would hand the domain classifier a free real/fake
    shortcut. Both are cheap to check here and expensive to discover mid-training.
    """
    ok = True
    gid = master["generator_id"].astype(str)

    spoof_blank = master[(master["label"] == 1) & (gid == "")]
    if len(spoof_blank):
        ok = False
        log(f"  ERROR: {len(spoof_blank):,} spoof rows have an empty generator_id:")
        for ds, n in spoof_blank["source_dataset"].value_counts().items():
            log(f"    {ds}: {n:,}")

    real_named = master[(master["label"] == 0) & (gid != "")]
    if len(real_named):
        ok = False
        log(f"  ERROR: {len(real_named):,} bona fide rows carry a generator_id:")
        for ds, n in real_named["source_dataset"].value_counts().items():
            log(f"    {ds}: {n:,}")

    if ok:
        n_gen = master.loc[master["label"] == 1, "generator_id"].nunique()
        log(f"  generator_id invariant holds ({n_gen} distinct generators).")
    return ok


def assign_splits(master: pd.DataFrame) -> pd.DataFrame:
    """Assign train/dev/test to GROUPS, never to individual files.

    Corpus partitions that are already speaker-disjoint by design are honoured
    as-is. The one place we must partition ourselves is ASVspoof5 dev, because it
    is the only large source of modern VC and has to serve three roles at once.
    """
    master = master.copy()
    rng = random.Random(SPEAKER_SPLIT_SEED)

    # --- ASVspoof5: train partition -> train; eval -> external ---
    m5 = master["source_dataset"] == "asvspoof5"
    master.loc[m5 & (master["asv5_partition"] == "train"), "split"] = "train"
    master.loc[m5 & (master["asv5_partition"] == "eval"), "split"] = "external"

    # --- ASVspoof5 dev: speaker-partitioned 70/15/15 ---
    dev_mask = m5 & (master["asv5_partition"] == "dev")
    dev_speakers = sorted(master.loc[dev_mask, "speaker_id"].unique())
    rng.shuffle(dev_speakers)

    n = len(dev_speakers)
    n_train = int(n * ASV5_DEV_SPLIT_FRACTIONS["train"])
    n_dev = int(n * ASV5_DEV_SPLIT_FRACTIONS["dev"])
    groups = {
        "train": set(dev_speakers[:n_train]),
        "dev": set(dev_speakers[n_train:n_train + n_dev]),
        "test": set(dev_speakers[n_train + n_dev:]),
    }
    for name, spk_set in groups.items():
        master.loc[dev_mask & master["speaker_id"].isin(spk_set), "split"] = name

    # A15 and A16 are the unseen-VC generators: they may ONLY ever appear in the
    # test split. Rows that landed in the train/dev speaker groups are DROPPED,
    # not moved -- moving them would drag train-group speakers into
    # unseen_vc_test, which leakage_audit() would (correctly) fail the build on.
    unseen_vc = m5 & master["attack_id"].isin(ASV5_UNSEEN_VC_ATTACKS)
    master.loc[unseen_vc & master["split"].isin(["train", "dev"]), "split"] = "drop_unseen_vc"

    # Conversely, the test speaker group keeps ONLY A15/A16 + bonafide, so the
    # unseen test is never diluted with generators the model trained on.
    test_spk = groups["test"]
    in_test = dev_mask & master["speaker_id"].isin(test_spk)
    keep_in_test = master["attack_id"].isin(ASV5_UNSEEN_VC_ATTACKS) | (master["label"] == 0)
    master.loc[in_test & ~keep_in_test, "split"] = "drop_test_group"
    # A13 is now the only trainable modern VC generator; the other dev attacks
    # stay as-is (A11/A12 TTS, A14 CLONE, A09/A10 unlabeled) in their speaker group.

    # --- ASVspoof2019: train -> train, dev -> dev, eval -> EXCLUDED ---
    m19 = master["source_dataset"] == "asvspoof2019"
    master.loc[m19 & (master["asv19_partition"] == "train"), "split"] = "train"
    master.loc[m19 & (master["asv19_partition"] == "dev"), "split"] = "dev"
    # All 67 ASVspoof2019 eval speakers also appear in ASVspoof2021 DF, so using
    # this partition anywhere would contaminate that external benchmark.
    master.loc[m19 & (master["asv19_partition"] == "eval"), "split"] = "excluded_speaker_overlap"

    # --- LibriSpeech: speaker-split 85/15 train/dev (bona fide only) ---
    ls = master["source_dataset"] == "librispeech"
    ls_speakers = sorted(master.loc[ls, "speaker_id"].unique())
    rng.shuffle(ls_speakers)
    n_ls_dev = max(1, int(len(ls_speakers) * 0.15))
    ls_dev = set(ls_speakers[:n_ls_dev])
    master.loc[ls, "split"] = "train"
    master.loc[ls & master["speaker_id"].isin(ls_dev), "split"] = "dev"

    # --- CodecFake+ CoRS: split by SPEAKER ---
    # Splitting by lineage alone keeps each bonafide clip with its 31 codec
    # derivatives, but a VCTK speaker has many utterances, so p225_001 could land
    # in train while p225_002 lands in dev -- lineage-clean yet speaker-leaking.
    # Splitting by speaker is strictly stronger: a lineage belongs to exactly one
    # speaker, so speaker-disjoint implies lineage-disjoint.
    cors = master["source_dataset"] == "codecfake_cors"
    cors_speakers = sorted(master.loc[cors, "speaker_id"].unique())
    rng.shuffle(cors_speakers)
    n_cors_dev = max(1, int(len(cors_speakers) * 0.15)) if cors_speakers else 0
    cors_dev = set(cors_speakers[:n_cors_dev])
    master.loc[cors, "split"] = "train"
    master.loc[cors & master["speaker_id"].isin(cors_dev), "split"] = "dev"

    # --- CodecFake+ CoSG: split by model so dev holds unseen codec-SG models ---
    cosg = master["source_dataset"] == "codecfake_cosg"
    models = sorted(master.loc[cosg, "generation_model"].unique())
    rng.shuffle(models)
    n_cosg_dev = max(1, int(len(models) * 0.20)) if models else 0
    cosg_dev = set(models[:n_cosg_dev])
    master.loc[cosg, "split"] = "train"
    master.loc[cosg & master["generation_model"].isin(cosg_dev), "split"] = "dev"

    # --- WaveFake / Chatterbox: train only ---
    master.loc[master["source_dataset"] == "wavefake", "split"] = "train"
    master.loc[master["source_dataset"] == "chatterbox", "split"] = "train"

    # --- Externals already marked at index time ---
    master.loc[master["source_dataset"].isin(
        ["asvspoof2021df", "in_the_wild"]), "split"] = "external"

    # --- Chatterbox reference-speaker holdout (must run LAST, after every other
    # split is decided) ---
    # A Chatterbox clone carries its reference speaker's voice. If a clone of an
    # ASVspoof5 dev-test speaker sits in train, the model hears that voice before
    # unseen_vc_test scores it on exactly that speaker; a clone of an In-The-Wild
    # or ASVspoof2021 DF speaker does the same to those external benchmarks.
    # Because index_chatterbox() emits speakers in the SOURCE corpus namespace, a
    # plain set intersection finds them.
    held_speakers = set(
        master.loc[master["split"].isin(["dev", "test", "external"]), "speaker_id"])
    cb = master["source_dataset"] == "chatterbox"
    cb_leak = cb & master["speaker_id"].isin(held_speakers)
    n_cb_leak = int(cb_leak.sum())
    master.loc[cb_leak, "split"] = "drop_chatterbox_ref_leak"
    if n_cb_leak:
        log(f"  dropped {n_cb_leak:,} Chatterbox rows cloned from dev/test/external speakers")

    # Hard invariant: ADVERSARIAL must never be trainable.
    adv = master["attack_type"] == ADVERSARIAL
    master.loc[adv & master["split"].isin(["train", "dev"]), "split"] = "excluded_adversarial"

    return master
