#!/usr/bin/env python3
"""
Rebuild the `capex_annual` column of historical_2022_2026.csv from big5_capex_quarterly_sourced.csv (v5.6).

capex_annual (USD B/yr) = 4 x the Big-5 total for the calendar quarter (annualised run-rate), which matches
how the model's `capex_annual` state is defined. 2026-Q4 is not yet reported (compiled 2026-12-01), so it is
filled with the 2026-Q3 run-rate and flagged `nowcast_carry_forward`.

capex_status per quarter:
  sourced          all five companies primary or derived-from-primary
  sourced_mixed    at least one company value is secondary or a derived split (see the sourced CSV)
  nowcast_carry_forward   quarter not yet reported

Usage (from v5/data):  python build_capex_series.py           # prints the new column
                       python build_capex_series.py --write   # rewrites historical_2022_2026.csv
"""

from __future__ import annotations
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "big5_capex_quarterly_sourced.csv"
HIST = HERE / "historical_2022_2026.csv"
COMPANIES = {"Alphabet", "Amazon", "Meta", "Microsoft", "Oracle"}


def load_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def build():
    totals = defaultdict(float)
    seen = defaultdict(set)
    weak = defaultdict(bool)
    for r in load_rows(SRC):
        q = r["calendar_quarter"]
        totals[q] += float(r["capex_usd_b"])
        seen[q].add(r["company"])
        if r["source_quality"] in ("secondary", "derived_split"):
            weak[q] = True
    out = {}
    for q in sorted(totals):
        if seen[q] != COMPANIES:
            raise SystemExit(f"{q}: missing companies {sorted(COMPANIES - seen[q])}")
        out[q] = (round(4.0 * totals[q], 1), "sourced_mixed" if weak[q] else "sourced")
    return out


def main() -> None:
    series = build()
    header_lines = []
    with HIST.open(encoding="utf-8", newline="") as f:
        raw = f.read().splitlines()
    header_lines = [ln for ln in raw if ln.lstrip().startswith("#")]
    rows = load_rows(HIST)
    last_q = max(series)
    for r in rows:
        q = r["quarter_label"]
        if q in series:
            r["capex_annual"], r["capex_status"] = f"{series[q][0]:.1f}", series[q][1]
        else:
            r["capex_annual"], r["capex_status"] = f"{series[last_q][0]:.1f}", "nowcast_carry_forward"
        print(q, r["capex_annual"], r["capex_status"])
    if "--write" in sys.argv:
        fields = list(rows[0].keys())
        with HIST.open("w", encoding="utf-8", newline="") as f:
            for ln in header_lines:
                f.write(ln + "\n")
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {HIST}")


if __name__ == "__main__":
    main()
