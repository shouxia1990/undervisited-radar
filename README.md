# Undervisited Radar: Rank the Next Roblox Breakout

A Python 3.13 program (standard library only, no network) that reads one
Roblox snapshot and writes a ranked list of the under-25,000-visit games most
likely to pass 100,000 visits within the next 30 days.

## How it works

- **Features.** Each eligible game is described by 21 features built from its
  14 daily visit counts, favorites share, session length, age and total
  visits: current level (last-3-day average), recent growth (last-7 vs
  previous-7 ratio, last-3 vs previous-3 ratio, log-linear slope over the
  nonzero days), launch shape (first nonzero day, last-day vs first-day,
  days observed), retention signals (favorites/visits, session length),
  spike penalty (max day vs median day), distance to the 100k target, and the
  platform-wide drift of the week (median growth ratio over all games).
- **Model.** A gradient-boosted tree ensemble (200 depth-3 trees, learning
  rate 0.1) fitted on the kit's 12 public practice snapshots, predicting each
  game's probability of breaking out. The fitted trees are embedded in
  `main.py` as data (`BASE`, `LR`, `TREES`, values rounded to 4 decimals —
  verified to leave every practice pick list and score unchanged); the
  program itself only walks them, so it runs in well under a second with no
  training data at run time.
- **Week call.** The week's kind is read off the platform drift (median
  last-7/prev-7 ratio over all games): a week where nothing broke out drifts
  down the most, so it gets an **empty list**; a quiet week gets **2** picks,
  a normal week **5**, a viral week **10**. Picks are the
  highest-probability games first, because a wrong pick placed above a
  correct one (and any pick past the number of breakouts) costs score.
- **Small snapshots.** The brief's 2-game example carries no usable week
  signal, so snapshots with fewer than 50 games just take the best 2
  eligible games.

## Running it

```sh
python3 -P -s main.py
```

It reads the single `<id>.in` file from `/input` (override with
`$MAKEFUN_INPUT_DIR`) and writes `/output/<id>.out` (override with
`$MAKEFUN_OUTPUT_DIR`) as `{"ranked": [...]}`. Output is deterministic.

## Validation (leave-one-snapshot-out, official checker)

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| p01 | quiet | 0.39 | fail |
| p02 | quiet | 0.61 | pass |
| p03 | quiet | 0.47 | pass |
| p04 | normal | 0.55 | pass |
| p05 | normal | 0.70 | pass |
| p06 | normal | 0.64 | pass |
| p07 | viral | 0.79 | pass |
| p08 | viral | 0.69 | pass |
| p09 | viral | 0.73 | pass |
| p10 | none | 1.00 | pass |
| p11 | none | 1.00 | pass |
| p12 | none | 1.00 | pass |

11 of 12 practice snapshots pass at 0.4 (the `ex1` example scores 1.0).
p01 fails at 0.4 but scores 0.39, so it would still pass a 0.2 bar: its two
breakouts are the hardest kind — one was flat at the snapshot and only
started rising afterwards, which nothing in the snapshot shows. The shipped
model refit on all 12 snapshots scores 13/13 on the practice set, but that
is in-sample and not quoted as an estimate; the table above is the honest
leave-one-out estimate. The 200-round configuration was stable across
seeds (11/12 for seeds 0, 1 and 2).

## Files

- `main.py` — the whole program (features, fitted trees, week call).
- `README.md` — this file.
- `LICENSE` — MIT (written by `makefun init`).
