"""Pool capping: bounds the indexed pool down to something that can actually be
shipped. V4 does not sample for training at all -- the trainer's
WeightedRandomSampler owns that -- so this stage's only job is size: uncapped,
train is ~1.66M files / ~230 GB, and ~1.42M of those are CodecFake+ CoRS codec
resyntheses that the generator-uniform sampler would draw at exactly the same
rate whether there were 1.42M of them or 14k.
"""

import random
from typing import Optional

import pandas as pd

from indexers import log


def speaker_stratified_take(rows: pd.DataFrame, n: int, seed: int) -> list:
    """Draw up to n row indices, round-robin over speakers: take one clip from
    each speaker in turn until the quota is met. Speaker coverage is maximised by
    construction, and the effective per-speaker cap falls out of the quota and
    speaker count rather than being guessed at."""
    if n <= 0 or rows.empty:
        return []
    if n >= len(rows):
        return rows.index.tolist()

    rng = random.Random(seed)
    queues = {}
    for spk, g in rows.groupby("speaker_id", sort=True):
        idx = g.index.tolist()
        rng.shuffle(idx)
        queues[spk] = idx

    speakers = sorted(queues)
    rng.shuffle(speakers)

    picked = []
    while len(picked) < n:
        progressed = False
        for spk in speakers:
            q = queues[spk]
            if not q:
                continue
            picked.append(q.pop())
            progressed = True
            if len(picked) >= n:
                break
        if not progressed:      # every speaker exhausted
            break
    return picked


def _allocate(caps: dict, budget: int, ceiling: int, weights: Optional[dict]) -> dict:
    """Water-fill `budget` across groups, honouring each group's capacity.

    `weights` seeds a proportional first pass (used for the real-side source
    mix); without it every group starts at zero and the round-robin below fills
    them evenly, matching the trainer's uniform-over-generators sampler.

    The round-robin matters: groups smaller than their share leave a deficit, and
    it has to land on the groups that still have clips rather than whichever one
    sorts first (ASVspoof2019 contributes only ~2,580 bona fide clips against a
    6,000 share; CoSG models have ~120 clips each). Filling one unit at a time
    keeps the result even and makes the deficit everyone's problem equally.
    """
    names = sorted(caps)
    limit = {n: min(caps[n], ceiling) for n in names}
    quota = {n: 0 for n in names}

    if weights:
        total_w = sum(weights.get(n, 0.0) for n in names)
        if total_w > 0:
            for n in names:
                quota[n] = min(limit[n], int(round(budget * weights.get(n, 0.0) / total_w)))

    # Trim if the weighted pass overshot on rounding, largest quota first.
    over = sum(quota.values()) - budget
    while over > 0:
        n = max(names, key=lambda k: quota[k])
        if quota[n] == 0:
            break
        take = min(over, quota[n])
        quota[n] -= take
        over -= take

    remaining = budget - sum(quota.values())
    while remaining > 0:
        progressed = False
        for n in names:
            if remaining <= 0:
                break
            if quota[n] < limit[n]:
                quota[n] += 1
                remaining -= 1
                progressed = True
        if not progressed:      # every group is at its capacity
            break
    return quota


def cap_by_group(rows: pd.DataFrame, budget: int, seed: int,
                 group_col: str = "generator_id",
                 max_per_group: Optional[int] = None,
                 weights: Optional[dict] = None) -> tuple:
    """Cap `rows` to ~budget, spread over the distinct values of `group_col`.
    Returns (picked_indices, {group: n_taken})."""
    if rows.empty or budget <= 0:
        return [], {}

    groups = {str(k): g for k, g in rows.groupby(group_col, sort=True)}
    names = sorted(groups)
    if not names:
        return [], {}

    caps = {n: len(groups[n]) for n in names}
    ceiling = budget if max_per_group is None else max_per_group

    quota = _allocate(caps, budget, ceiling, weights)
    # The ceiling exists to stop one generator dominating, NOT to shrink the
    # dataset. With ~68 generators it never binds (68 x 1,200 >> 30,000), but if a
    # corpus fails to index -- CodecFake+ not being extracted drops 31 codecs in
    # one go -- honouring it would silently emit a fraction of the intended
    # manifest. When it is what stands between us and the budget, drop it and let
    # only real capacity bind.
    if sum(quota.values()) < budget and ceiling < budget:
        quota = _allocate(caps, budget, budget, weights)

    picked, taken = [], {}
    for i, name in enumerate(names):
        want = quota[name]
        idx = speaker_stratified_take(groups[name], want, seed + i)
        taken[name] = len(idx)
        picked.extend(idx)

    return picked, taken


def cap_pool(pool: pd.DataFrame, real_budget: int, spoof_budget: int, seed: int,
            real_weights: Optional[dict] = None,
            max_per_generator: Optional[int] = None,
            label: str = "pool") -> pd.DataFrame:
    """Cap one split: real side by source_dataset, spoof side by generator_id."""
    real = pool[pool["label"] == 0]
    spoof = pool[pool["label"] == 1]

    real_idx, real_taken = cap_by_group(
        real, real_budget, seed, group_col="source_dataset", weights=real_weights)
    spoof_idx, spoof_taken = cap_by_group(
        spoof, spoof_budget, seed + 991, group_col="generator_id",
        max_per_group=max_per_generator)

    log(f"  {label} real:  {len(real_idx):,} of {len(real):,} across {len(real_taken)} sources")
    for src, n in sorted(real_taken.items(), key=lambda kv: -kv[1]):
        log(f"      {src:<24} {n:>7,}")
    log(f"  {label} spoof: {len(spoof_idx):,} of {len(spoof):,} across {len(spoof_taken)} generators")
    if spoof_taken:
        counts = sorted(spoof_taken.values())
        log(f"      per-generator min {counts[0]:,} / median "
            f"{counts[len(counts) // 2]:,} / max {counts[-1]:,}")

    # An under-filled budget means the pool ran out, not that the cap worked. Say
    # so loudly -- a quietly half-sized manifest is the kind of thing that is only
    # noticed after a training run.
    if len(real_idx) < real_budget:
        log(f"  [warn] {label} real side reached only {len(real_idx):,} of the "
            f"{real_budget:,} budget -- the pool is exhausted.")
    if len(spoof_idx) < spoof_budget:
        log(f"  [warn] {label} spoof side reached only {len(spoof_idx):,} of the "
            f"{spoof_budget:,} budget -- the pool is exhausted.")

    return pool.loc[real_idx + spoof_idx]
