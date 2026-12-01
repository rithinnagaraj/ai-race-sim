#!/usr/bin/env python3
"""
Build an ablation table from v5 result directories (v5.4).

Each `python run_v5.py --ablate ...` / `--heuristic-agents` run writes to
`v5/results/<worldview>__ablate_<tags>/`. This script reads the full-model run and every ablation
run for one worldview and tabulates the headline milestones per horizon, so you can see which
results survive when a built-in mechanism is switched off.

Usage (from repo root):
    python scripts/compare_ablations.py --worldview empirical_baseline
Writes v5/results/<worldview>__ablation_table.md
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "v5" / "results"
METRICS = (
    ("rsi_activated_pct", "RSI %"),
    ("broad_agi_deployed_pct", "Broad AGI %"),
    ("catastrophic_direct_pct", "Catastrophe %"),
    ("taiwan_ruptured_pct", "Taiwan %"),
    ("capex_bust_any_pct", "Capex bust %"),
    ("treaty_meaningful_pct", "Treaty %"),
)


def load(dir_: Path) -> dict | None:
    f = dir_ / "v5_full_results.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worldview", default="empirical_baseline")
    args = ap.parse_args()

    runs = []
    base = load(RESULTS / args.worldview)
    if base is not None:
        runs.append(("full model", base))
    for d in sorted(RESULTS.glob(f"{args.worldview}__ablate_*")):
        r = load(d)
        if r is not None:
            runs.append((d.name.split("__ablate_", 1)[1], r))
    if not runs:
        raise SystemExit(f"No result directories found for worldview '{args.worldview}' under {RESULTS}")

    lines = [f"# Ablation table: `{args.worldview}`\n"]
    for r_name, r in runs:
        abl = r.get("ablation", {})
        lines.append(f"- **{r_name}**: version `{r.get('model_version')}`, preset `{r.get('preset')}`, policies: {abl.get('policy_source', 'n/a')}")
    for h in ("3yr", "5yr", "10yr"):
        lines.append(f"\n## {h}\n")
        lines.append("| Run | " + " | ".join(label for _, label in METRICS) + " | GW P50 |")
        lines.append("|---|" + "---:|" * (len(METRICS) + 1))
        for r_name, r in runs:
            ms = r.get("horizons", {}).get(h, {}).get("eval_milestones")
            if not ms:
                continue
            vals = " | ".join(str(ms.get(k, "n/a")) for k, _ in METRICS)
            gw = ms.get("gw_p10_p50_p90", ["", "n/a"])[1]
            lines.append(f"| {r_name} | {vals} | {gw} |")
    out = RESULTS / f"{args.worldview}__ablation_table.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
