# Undervisited Radar

Ranks Roblox games under 25,000 visits most likely to pass 100,000 visits
within 30 days, for the Make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## How it works

`main.py` (Python 3.13, standard library only) reads one snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`
(falls back to stdin/stdout when `/input` is absent). Each eligible game
gets a breakout probability from a logistic model fitted on the kit's 12
public practice snapshots, using recent level, growth ratios, favorites
share, session length, age, spike/sustain shape, and interactions between
level and quality/shape. Picks are games with p >= 0.15, best first, at
most 10. A platform gate returns an empty list when the median recent-growth
ratio of eligible games is below 0.75 — in the practice set that is exactly
the weeks where nothing broke out, where any pick scores 0 and an empty
list scores 1.

Deterministic, no network, well under the 2-second cap per case
(about 0.06 s on the public examples).

## Files

- `main.py` — the entrypoint
- `LICENSE` — MIT
