"""Train the Undervisited Radar forecaster and regenerate main.py.

Re-derives the solution described in README.md from the kit's 12 public
practice snapshots:

* 21 hand-built features per eligible game (current level, recent growth,
  launch shape, retention signals, distance to the 100k target, and the
  platform-wide drift of the week),
* a gradient-boosted tree ensemble (200 depth-3 trees, learning rate 0.05)
  on the logistic loss, fitted with exact greedy splits (Newton leaf
  values, no randomness, so a re-run reproduces the same trees),
* the fitted trees embedded in main.py as data (BASE / LR / TREES).

Usage:
    python3 train.py [--kit KITDIR] [--holdout p03] [--out main.py]
                     [--rounds 200] [--lr 0.05] [--depth 3]
                     [--min-leaf 10] [--lam 0.0]
                     [--subsample 1.0] [--colsample 1.0] [--seed 0]
                     [--split newton|mse] [--min-hess 0.0]

Learning rate 0.05 (not 0.1) was selected by leave-one-out validation on
the 12 practice snapshots: at lr 0.1 the same trainer scores 10/12
(p01 0.00, p04 0.34), at lr 0.05 it scores 11/12 (p01 0.39, p04 0.47),
matching the reference design's profile. The other options exist only
for that selection experiment; the shipped model uses the defaults.

--holdout excludes one practice snapshot from training (leave-one-out
validation); --out names the main.py to write (default: main.py next to
this script). --lam is Hessian shrinkage on leaf values and split gains;
--subsample / --colsample draw a fresh seeded row / feature subset per
tree. Only the standard library is used. No network.

Labels come from the kit's reference files: a game breaks out when it is
eligible (visits < 25000) and its visits at the end of the 30 days after
the snapshot reach 100,000 (the reference `outcomes` map). The label is
cross-checked against the reference `breakouts` list for every snapshot.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get(
    "RADAR_KIT",
    "/home/hatch/workspace/makefun/radar-roblox-kit"
    "/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit",
)
SNAP_IDS = ["p%02d" % i for i in range(1, 13)]
ROUNDS = 200
LR = 0.05
DEPTH = 3
MIN_LEAF = 10  # minimum rows on each side of a split

FEATURES = (
    "log_l3", "log_l1", "log_ratio", "log_ratio3", "slope_all", "fav",
    "log_sess", "log_age", "log_visits", "l1_over_l3", "l2_over_l3",
    "log_spike", "med_ratio", "log_hist_ratio", "has_hist",
    "log_need_ratio", "cv_nz", "n_nz", "log_first_nz", "log_last_over_first",
    "med_all",
)


# ---------------------------------------------------------------- features
# Same definitions as main.py's game_features (the design in README.md).

def _slope_log(d):
    """Log-linear slope of daily visits over the nonzero days."""
    xs = []
    ys = []
    for i, v in enumerate(d):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _week_ratio(d):
    """Last-7-days total over the previous-7-days total (length-agnostic)."""
    last7 = d[-7:]
    prev7 = d[-14:-7] if len(d) > 7 else []
    return sum(last7) / max(1.0, float(sum(prev7)))


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def game_features(g, med_ratio, med_all):
    """The 21 features for one game, in FEATURES order."""
    d = g["daily_visits"]
    visits = g["visits"]
    n = len(d)
    last7 = d[-7:]
    prev7 = d[-14:-7] if n > 7 else []
    l7 = sum(last7) / 7.0
    p7 = sum(prev7) / 7.0
    l3 = sum(d[-3:]) / 3.0
    p3 = sum(d[-6:-3]) / 3.0 if n > 3 else 0.0
    srt = sorted(d)
    med = srt[(n - 1) // 2] if n else 0
    nz = [v for v in d if v > 0]
    nz7 = [v for v in last7 if v > 0]
    m7nz = sum(nz7) / len(nz7) if nz7 else 0.0
    if nz7 and m7nz > 0:
        cv_nz = math.sqrt(sum((x - m7nz) ** 2 for x in nz7) / len(nz7)) / m7nz
    else:
        cv_nz = 0.0
    first_nz = nz[0] if nz else 0
    age = g["days_since_release"]
    hist = visits - sum(d)
    hist_daily = hist / max(1, age - 14) if age > 14 else 0.0
    return (
        math.log1p(l3),                                            # log_l3
        math.log1p(d[-1]) if n else 0.0,                           # log_l1
        math.log(max(1.0, l7 / max(1.0, p7))),                     # log_ratio
        math.log(max(1.0, l3 / max(1.0, p3))),                     # log_ratio3
        _slope_log(d),                                             # slope_all
        g["favorites"] / max(1, visits),                           # fav
        math.log(max(1.0, float(g["avg_session_min"]))),           # log_sess
        math.log(age),                                             # log_age
        math.log1p(visits),                                       # log_visits
        d[-1] / max(1.0, l3) if n else 0.0,                        # l1_over_l3
        (sum(d[-2:]) / 2.0) / max(1.0, l3) if n else 0.0,          # l2_over_l3
        math.log(max(1.0, max(d) / max(1.0, med))) if n else 0.0,  # log_spike
        med_ratio,                                                 # med_ratio
        math.log(max(1.0, l7) / max(1.0, hist_daily)) if hist_daily > 0 else 0.0,
        1.0 if hist_daily > 0 else 0.0,                            # has_hist
        math.log(max(1.0, (100000 - visits) / 30.0) / max(1.0, l3)),  # log_need_ratio
        cv_nz,                                                     # cv_nz
        float(len(nz)),                                            # n_nz
        math.log1p(first_nz),                                      # log_first_nz
        math.log(max(1.0, d[-1]) / max(1.0, first_nz)) if first_nz > 0 else 0.0,
        med_all,                                                   # med_all
    )


# ---------------------------------------------------------------- data

def load_cases(kit, holdout=None):
    """Return (X, y, counts): feature rows and breakout labels for the
    eligible games of the practice snapshots, skipping `holdout`."""
    X, y = [], []
    counts = {}
    for sid in SNAP_IDS:
        if sid == holdout:
            continue
        with open(os.path.join(kit, "examples", "input", sid + ".in"),
                  encoding="utf-8") as fh:
            snap = json.load(fh)
        with open(os.path.join(kit, "examples", "reference", sid + ".out"),
                  encoding="utf-8") as fh:
            ref = json.load(fh)
        games = snap["games"]
        outcomes = ref["outcomes"]
        # Cross-check the label rule against the reference breakouts.
        expect = {g["id"] for g in games
                  if g["visits"] < 25000
                  and outcomes.get(g["id"], 0) >= 100000}
        assert expect == set(ref["breakouts"]), (
            "%s: outcomes rule disagrees with breakouts list" % sid)
        ratios_all = [_week_ratio(g["daily_visits"]) for g in games]
        med_all = _median(ratios_all)
        eligible = [g for g in games if g["visits"] < 25000]
        med_ratio = _median([_week_ratio(g["daily_visits"])
                             for g in eligible])
        n_pos = 0
        for g in eligible:
            X.append(game_features(g, med_ratio, med_all))
            lab = 1 if outcomes.get(g["id"], 0) >= 100000 else 0
            y.append(lab)
            n_pos += lab
        counts[sid] = (len(eligible), n_pos)
    return X, y, counts


# ---------------------------------------------------------------- GBM

def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _walk(tree, feats):
    while not isinstance(tree, float):
        feat, thresh, left, right = tree
        tree = left if feats[feat] < thresh else right
    return tree


def _fit_tree(X, g, h, orders, n_feat, depth, min_leaf, rows, lam=0.0,
              feat_subset=None, split="newton", min_hess=0.0):
    """One depth-limited regression tree on gradients g / Hessians h.
    Split gain is the logistic Newton gain with Hessian shrinkage lam
    (split="newton"), or the variance reduction of the gradients
    (split="mse", the sklearn-style criterion); leaf value is
    sum(g)/(sum(h)+lam). `rows` restricts the fit to a subsample;
    `feat_subset` restricts the features tried at each split; `min_hess`
    requires at least that much summed Hessian on each side of a split."""
    n = len(g)
    if feat_subset is None:
        feat_subset = range(n_feat)

    def build(rows, d):
        G = sum(g[i] for i in rows)
        H = sum(h[i] for i in rows)
        if d == depth or len(rows) < 2 * min_leaf or H <= 1e-12:
            return G / (H + lam) if H > 1e-12 else 0.0
        mask = bytearray(n)
        for i in rows:
            mask[i] = 1
        base_term = G * G / (H + lam)
        best_gain = 0.0
        best = None
        for f in feat_subset:
            gl = 0.0
            hl = 0.0
            nl = 0
            prev = None
            for idx in orders[f]:
                if not mask[idx]:
                    continue
                v = X[idx][f]
                if (prev is not None and v != prev
                        and nl >= min_leaf
                        and len(rows) - nl >= min_leaf
                        and hl >= min_hess and H - hl >= min_hess
                        and hl > 1e-12 and H - hl > 1e-12):
                    if split == "mse":
                        gr = G - gl
                        nr = len(rows) - nl
                        gain = (gl * gl / nl + gr * gr / nr
                                - G * G / len(rows))
                    else:
                        gain = (gl * gl / (hl + lam)
                                + (G - gl) * (G - gl) / (H - hl + lam)
                                - base_term)
                    if gain > best_gain:
                        best_gain = gain
                        best = (f, (prev + v) / 2.0)
                gl += g[idx]
                hl += h[idx]
                nl += 1
                prev = v
        if best is None:
            return G / (H + lam) if H > 1e-12 else 0.0
        f, thr = best
        left = [i for i in rows if X[i][f] < thr]
        right = [i for i in rows if X[i][f] >= thr]
        return (f, thr, build(left, d + 1), build(right, d + 1))

    return build(rows, 0)


def fit_gbm(X, y, rounds=ROUNDS, lr=LR, depth=DEPTH, min_leaf=MIN_LEAF,
            lam=0.0, subsample=1.0, colsample=1.0, seed=0, split="newton",
            min_hess=0.0):
    """Fit the ensemble. Returns (base_log_odds, [trees]).
    subsample < 1 draws a fresh seeded row subset per tree; colsample < 1
    draws a fresh seeded feature subset per tree."""
    import random
    n = len(y)
    n_feat = len(FEATURES)
    pos = sum(y)
    p0 = pos / n
    base = math.log(p0 / (1.0 - p0))
    orders = [sorted(range(n), key=lambda i, f=f: X[i][f])
              for f in range(n_feat)]
    F = [base] * n
    trees = []
    rng = random.Random(seed)
    for _ in range(rounds):
        g = []
        h = []
        for i in range(n):
            p = _sigmoid(F[i])
            g.append(y[i] - p)
            h.append(p * (1.0 - p))
        if subsample < 1.0:
            k = max(2 * min_leaf, int(round(subsample * n)))
            rows = rng.sample(range(n), k)
        else:
            rows = list(range(n))
        if colsample < 1.0:
            k = max(1, int(round(colsample * n_feat)))
            feats = sorted(rng.sample(range(n_feat), k))
        else:
            feats = None
        tree = _fit_tree(X, g, h, orders, n_feat, depth, min_leaf, rows,
                         lam=lam, feat_subset=feats, split=split,
                         min_hess=min_hess)
        trees.append(tree)
        for i in range(n):
            F[i] += lr * _walk(tree, X[i])
    return base, trees


# ---------------------------------------------------------------- emit

def _round_tree(node):
    if isinstance(node, float):
        return round(node, 4)
    feat, thresh, left, right = node
    return (feat, round(thresh, 4), _round_tree(left), _round_tree(right))


def emit_main_py(template_path, out_path, base, lr, trees):
    """Write main.py: the template's program logic with the fitted model
    (BASE / LR / TREES) replaced by this training run's values."""
    with open(template_path, encoding="utf-8") as fh:
        src = fh.read()
    rounded = [_round_tree(t) for t in trees]
    trees_src = "(\n" + ",\n".join(repr(t) for t in rounded) + ",\n)"
    # Replace BASE = ... and LR = ... (single lines just above TREES).
    lines = src.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("BASE = "):
            lines[i] = "BASE = %.4f" % base
        elif line.startswith("LR = "):
            lines[i] = "LR = %r" % lr
    src = "\n".join(lines)
    start = src.index("TREES = (")
    # Parenthesis-match from the opening paren of the TREES literal.
    pos = src.index("(", start)
    depth = 0
    j = pos
    while True:
        ch = src[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    src = src[:start] + "TREES = " + trees_src + src[j + 1:]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(src)
    return len(rounded)


# ---------------------------------------------------------------- CLI

def main(argv):
    kit = KIT
    holdout = None
    out_path = os.path.join(HERE, "main.py")
    rounds, lr, depth = ROUNDS, LR, DEPTH
    min_leaf, lam = MIN_LEAF, 0.0
    subsample, colsample, seed = 1.0, 1.0, 0
    split = "newton"
    min_hess = 0.0
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--kit":
            i += 1
            kit = argv[i]
        elif arg == "--holdout":
            i += 1
            holdout = argv[i]
        elif arg == "--out":
            i += 1
            out_path = argv[i]
        elif arg == "--rounds":
            i += 1
            rounds = int(argv[i])
        elif arg == "--lr":
            i += 1
            lr = float(argv[i])
        elif arg == "--depth":
            i += 1
            depth = int(argv[i])
        elif arg == "--min-leaf":
            i += 1
            min_leaf = int(argv[i])
        elif arg == "--lam":
            i += 1
            lam = float(argv[i])
        elif arg == "--subsample":
            i += 1
            subsample = float(argv[i])
        elif arg == "--colsample":
            i += 1
            colsample = float(argv[i])
        elif arg == "--seed":
            i += 1
            seed = int(argv[i])
        elif arg == "--split":
            i += 1
            split = argv[i]
            if split not in ("newton", "mse"):
                raise SystemExit("unknown split: %s" % split)
        elif arg == "--min-hess":
            i += 1
            min_hess = float(argv[i])
        else:
            raise SystemExit("unknown argument: %s" % arg)
        i += 1
    X, y, counts = load_cases(kit, holdout=holdout)
    total = sum(c[0] for c in counts.values())
    pos = sum(c[1] for c in counts.values())
    print("training rows: %d eligible games, %d breakouts (%.4f)"
          % (total, pos, pos / total))
    for sid in sorted(counts):
        print("  %s: %d eligible, %d breakouts" % (sid, *counts[sid]))
    base, trees = fit_gbm(X, y, rounds=rounds, lr=lr, depth=depth,
                          min_leaf=min_leaf, lam=lam,
                          subsample=subsample, colsample=colsample,
                          seed=seed, split=split, min_hess=min_hess)
    n_trees = emit_main_py(os.path.join(HERE, "main.py"), out_path,
                           base, lr, trees)
    print("fitted %d trees, BASE=%.4f, LR=%r -> %s"
          % (n_trees, base, lr, out_path))


if __name__ == "__main__":
    main(sys.argv[1:])
