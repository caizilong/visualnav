"""Optional v2 direction balancing of the actual R/D epoch, independent of inference."""

from collections import Counter
import math

import numpy as np


def load_turn_index(path, rows):
    """Sparse training-row index. Geometry fields never enter the RGB model."""
    with np.load(path, allow_pickle=False) as data:
        if str(data["train_sha256"]) != rows.sha256:
            raise ValueError("Turn index belongs to a different relation file")
        records = data["records"]
    if records.ndim != 2 or records.shape[1] != 5 or records.dtype != np.int64:
        raise ValueError("Invalid turn index shape or dtype")
    row, side = records[:, :2].T
    if (len(np.unique(row)) != len(row) or np.any(row < 0) or np.any(row >= len(rows.label_codes))
            or not np.isin(side, [-1, 1]).all() or not (rows.label_codes[row] == 1).all()):
        raise ValueError("Expected unique certified train positives only")
    return records


def direction_indices(codes, records, size, seed, policy):
    """Draw a finite, capped epoch. Fill shortfalls from other positives.

    A pair occurs once at most. Limit positive side destinations per origin,
    route family at one junction, and road site. Keep both directions equally
    represented up to the smaller viable pool. No balancing on held-out data.
    """
    if size <= 0 or size % 2:
        raise ValueError("Use an even positive relation epoch size")
    fraction = policy["max_fraction_per_side"]
    caps = [policy[k] for k in ("per_origin", "per_family_site", "per_site")]
    if not 0 < fraction < .5 or any(type(c) is not int or c < 1 for c in caps):
        raise ValueError("Invalid directional quota or repetition limits")
    rng = np.random.default_rng(seed)
    n = size // 2
    quota = math.floor(fraction*n)
    selected = []

    for sign in (1, -1):
        part = records[records[:, 1] == sign]
        # One goal from each observation before visiting that origin again.
        order = rng.permutation(len(part))
        by_origin = order[np.argsort(part[order, 2], kind="stable")]
        _, sizes = np.unique(part[by_origin, 2], return_counts=True)
        rank = np.empty(len(part), dtype=int)
        rank[by_origin] = np.arange(len(part)) - np.repeat(sizes.cumsum()-sizes, sizes)
        site_count, family_count = Counter(), Counter()
        take = []
        for k in order[np.argsort(rank[order], kind="stable")]:
            if len(take) >= quota or rank[k] >= caps[0]:
                break
            idx, _, _, family, site = part[k]
            if family_count[family, site] < caps[1] and site_count[site] < caps[2]:
                family_count[family, site] += 1
                site_count[site] += 1
                take.append(idx)
        selected.append(take)
    each = min(map(len,selected))
    other = codes == 1
    other[records[:, 0]] = False
    positive = np.concatenate([np.array(x[:each], dtype=np.int64) for x in selected] +
                              [rng.choice(np.flatnonzero(other), n-2*each, replace=False)])
    easy, hard = (np.flatnonzero(codes == i) for i in (0, 2))
    if len(easy)+len(hard) < n or len(hard) < math.ceil(n/5):
        raise ValueError("Insufficient distinct negative labels for this epoch")
    h = max(math.ceil(n/5), round(n*len(hard)/(len(easy)+len(hard))), n-len(easy))
    negative = np.concatenate([rng.choice(hard,h,replace=False),rng.choice(easy,n-h,replace=False)])
    a,b = rng.permutation(positive),rng.permutation(negative)
    swap = rng.integers(0,2,n).astype(bool)
    return np.column_stack([np.where(swap,b,a),np.where(swap,a,b)]).reshape(-1)
