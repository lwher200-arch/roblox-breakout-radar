#!/usr/bin/env python3
"""Undervisited Radar: rank the games under 25,000 visits most likely to
pass 100,000 visits within the 30 days after a snapshot.

Method (fitted and validated on the kit's 12 practice snapshots + example;
see radar-testlog.md for the full analysis):

For each eligible game we project its visits 30 days out:

  projected = visits + level * (g + g^2 + ... + g^30)

where `level` is the game's recent daily level and `g` its daily growth
factor, estimated robustly:

* growth `g` comes from a Theil-Sen (median pairwise slope) fit of
  log daily visits on day index.  The median slope ignores a single
  spike day, which is the trap in this data: a one-day spike that fades
  looks like explosive growth to a least-squares fit.
* `level` is the mean of the last three non-zero days, capped at 1.5x
  the trend level from the same fit, so a spike day cannot inflate the
  level either.
* growth is shrunk toward 1 by history length (m non-zero days):
  g_use = 1 + (m / (m + 4)) * (g - 1), then by a factor 0.8, and capped
  by a history-dependent ceiling 1.05 + 0.008*m (a 2-day-old game cannot
  claim the growth of a 14-day grower).
* staying power modulates growth: g is pulled toward/away from 1 by
  the game's percentile ranks of favorites share and session length
  within the snapshot (quality factor 1 + 0.3 * (fav_pct + sess_pct - 1)).

Picks are the games whose projection clears 95,000, best first, at most
10.  A week is judged a no-breakout week when the platform itself is
cold -- the median growth of the big (ineligible) games is under 0.985
AND the platform's total daily visits drift under 1.10 over the window
-- and then only a projection over 500,000 (effectively none) is picked,
so the answer is the empty list that scores 1 on a no-breakout week.

Everything is deterministic: no randomness, no clock, no network.
Standard library only.
"""

import bisect
import json
import math
import os
import statistics

# Tuned on the 12 practice snapshots (leave-one-out 11/12 at the 0.4 bar).
SHRINK = 0.8          # extra shrinkage of the growth excess
QSTR = 0.3            # quality (favorites/session) strength
GCAP = 1.18           # absolute growth cap
YCAP = 0.008          # growth cap grows 0.008 per non-zero day of history
THRESH = 95000.0      # projected-total bar for a pick
THRESH_EMPTY = 500000.0  # bar when the week looks like a no-breakout week
PG_EMPTY = 0.985      # platform-growth bar for a no-breakout week
DRIFT_EMPTY = 1.10    # platform-drift bar for a no-breakout week
MAX_PICKS = 10
ELIGIBLE = 25000
DAYS = 30


def theil_sen(daily):
    """Robust log-linear fit of daily visits.

    Returns (growth, trend_level_at_last_day, nonzero_days): growth is
    the median pairwise slope of log visits (a daily multiplier), and
    the trend level is the fitted value at the last day.  A single spike
    day moves only a minority of the pairwise slopes, so it cannot
    inflate either number the way least squares would.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    m = len(pts)
    if m == 0:
        return 1.0, 0.0, 0
    if m == 1:
        return 1.0, float(math.exp(pts[0][1])), 1
    slopes = []
    for a in range(m):
        for b in range(a + 1, m):
            dx = pts[b][0] - pts[a][0]
            if dx:
                slopes.append((pts[b][1] - pts[a][1]) / dx)
    slope = statistics.median(slopes)
    intercept = statistics.median([y - slope * x for x, y in pts])
    level = math.exp(intercept + slope * (len(daily) - 1))
    return math.exp(slope), level, m


def geom_sum(g, days=DAYS):
    """g + g^2 + ... + g^days."""
    if abs(g - 1.0) < 1e-9:
        return float(days)
    return g * (g ** days - 1.0) / (g - 1.0)


def platform_growth(games):
    """Median daily growth of the big games (visits >= 25000).

    They are not candidates, but they show the week's drift: about
    0.976-0.978 in no-breakout weeks, 0.988-0.997 quiet, 1.000-1.004
    normal, 1.025-1.028 viral on the practice set.
    """
    gs = []
    for g in games:
        if g["visits"] >= ELIGIBLE:
            growth, _level, m = theil_sen(g["daily_visits"])
            if m >= 8:
                gs.append(growth)
    return statistics.median(gs) if gs else 1.0


def platform_drift(games):
    """Total daily visits, mean of last 3 days over mean of first 3.

    About 0.98-1.05 in no-breakout weeks, 1.14-1.26 quiet, 1.31-1.48
    normal, 1.49-2.09 viral on the practice set.
    """
    n = len(games[0]["daily_visits"]) if games else 0
    if n == 0:
        return 1.0
    totals = [0] * n
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            totals[i] += v
    first = sum(totals[:3]) / 3.0
    last = sum(totals[-3:]) / 3.0
    return last / first if first > 0 else 1.0


def rank_snapshot(snap):
    games = snap.get("games", [])
    eligible = [g for g in games if g["visits"] < ELIGIBLE]
    if not eligible:
        return []
    pg = platform_growth(games)
    drift = platform_drift(games)
    fav_sorted = sorted(g["favorites"] / max(1, g["visits"]) for g in eligible)
    sess_sorted = sorted(g["avg_session_min"] for g in eligible)
    n = len(eligible)

    def pct(sorted_vals, v):
        return bisect.bisect_left(sorted_vals, v) / n

    scored = []
    for g in eligible:
        daily = g["daily_visits"]
        growth, trend_level, m = theil_sen(daily)
        nz = [v for v in daily if v > 0]
        level3 = sum(nz[-3:]) / len(nz[-3:]) if nz else 0.0
        # A spike day cannot inflate the level past the trend.
        level = min(level3, trend_level * 1.5)
        # Shrink growth by history length, then by the fitted factor.
        g_use = 1.0 + (m / (m + 4.0)) * (growth - 1.0)
        g_eff = 1.0 + SHRINK * (g_use - 1.0)
        # Quality: favorites share and session length, as percentiles.
        quality = 1.0 + QSTR * (
            pct(fav_sorted, g["favorites"] / max(1, g["visits"]))
            + pct(sess_sorted, g["avg_session_min"])
            - 1.0
        )
        g_adj = 1.0 + (g_eff - 1.0) * quality
        cap = min(GCAP, 1.05 + YCAP * m)
        g_adj = min(max(g_adj, 0.7), cap)
        projected = g["visits"] + level * geom_sum(g_adj)
        scored.append((projected, g["id"]))
    # Deterministic order: projection desc, id asc as tiebreak.
    scored.sort(key=lambda t: (-t[0], t[1]))

    cold_week = pg < PG_EMPTY and drift < DRIFT_EMPTY
    bar = THRESH_EMPTY if cold_week else THRESH
    return [gid for proj, gid in scored if proj >= bar][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(in_dir):
        return
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                snap = json.load(f)
            picks = rank_snapshot(snap)
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
