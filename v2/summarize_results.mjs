/**
 * Extracts MAP causal pathways, worldview sensitivity shifts, valence balances,
 * and generates a clean Markdown summary report in results/FULL_TRAJECTORY_CATALOG.md.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const resDir = path.join(__dirname, "results");
const data = JSON.parse(fs.readFileSync(path.join(resDir, "mcts_full_results.json"), "utf8"));

const EVENT_LABELS = {
  steady_scaling: "Steady Scaling",
  rsi_fast_year: "RSI Fast-Year Jump",
  efficiency_leap: "Algorithmic Efficiency Leap (5-10x)",
  plateau_wall: "Verification/Scaling Wall",
  bottlenecked_cold_race: "Tight Grid/HBM Cold Race",
  infra_unlock: "Power/Fab Infra Unlock",
  china_silicon_catchup: "China Domestic Silicon Surge",
  taiwan_supply_rupture: "Taiwan/Critical-Mineral Rupture",
  oligopoly_grinding_roi: "Hyperscaler Grinding ROI",
  capex_bust_shakeout: "Capex/Circular-Financing Bust",
  productivity_supercycle: "Productivity ROI Supercycle",
  open_commoditization: "Open-Weight Margin Commoditization",
  fragmented_patchwork: "Fragmented Regulatory Patchwork",
  state_securitization: "National-Security Co-Option",
  major_incident_shock: "Major Cyber/Bio/Agent Incident",
  coordinated_governance: "Multilateral Compute Accord",
  jagged_adaptation: "Jagged Enterprise/Labor Adaptation",
  science_robotics_breakthrough: "Wet-Lab/Robotics Breakthrough",
  labor_populist_backlash: "Labor & NIMBY Populist Backlash",
};

function formatPath(p, startYear = 2027) {
  if (!p) return "N/A";
  return p
    .map((ev, i) => `**${startYear + i}**: ${ev.map((x) => EVENT_LABELS[x] || x).join(" · ")}`)
    .join("  \n  → ");
}

let md = `# AI Race MCTS Massive Trajectory Sweep — Full Ranked Catalog\n\n`;
md += `**Baseline Anchor:** Late November 2026 (${data.baselineAnchor})  \n`;
md += `**Total Trajectory Evaluations:** ${data.methodology.totalEvaluationsAllHorizons.toLocaleString()} across 3 horizons (25k MCTS tree iterations + 120k unbiased Monte Carlo rollouts + 5 named worldviews + 150 perturbed Bayesian worlds per horizon; 768 compound world-event actions per annual epoch).\n\n`;

for (const hKey of ["3yr", "5yr", "10yr"]) {
  const h = data.horizons[hKey];
  md += `---\n\n## ${h.config.label} (${h.config.epochs} Annual Epochs → ${h.config.endYear})\n\n`;
  md += `- **MCTS Unique Tree Nodes Explored:** ${h.mctsStats.totalUniqueTreeNodes.toLocaleString()}\n`;
  md += `- **Key Milestone Incidences (Unbiased Baseline):**\n`;
  const m = h.milestoneIncidences;
  md += `  - Automated AI R&D / RSI Activated: **${(m.rsi_active * 100).toFixed(1)}%**\n`;
  md += `  - Capex / Circular-Financing Correction Occurred: **${(m.capex_bust_occurred * 100).toFixed(1)}%**\n`;
  md += `  - Major Cyber/Bio/Agentic Incident: **${(m.major_incident_occurred * 100).toFixed(1)}%**\n`;
  md += `  - Taiwan / Critical-Mineral Supply Rupture: **${(m.taiwan_disrupted * 100).toFixed(1)}%**\n`;
  md += `  - Multilateral Compute/Safety Accord Signed: **${(m.treaty_signed * 100).toFixed(1)}%**\n`;
  md += `  - Broad Expert AGI Reached (Cap ≥ 3.0): **${(m.agi_level_cap_ge_3 * 100).toFixed(1)}%**\n`;
  md += `  - Transformative Superintelligence (Cap ≥ 4.5): **${(m.asi_level_cap_ge_4_5 * 100).toFixed(1)}%**\n`;
  md += `  - Catastrophic Loss-of-Control / Bio-Cyber Tail: **${(m.catastrophic_event * 100).toFixed(2)}%**\n\n`;

  md += `### Complete Ranked Trajectory Table\n\n`;
  md += `| Rank | Trajectory | Valence | Prob (%) | 90% CI (%) | Top-3 Stability | MCTS Visits |\n`;
  md += `|---:|---|---|---:|---:|---:|---:|\n`;
  for (const r of h.rankedTrajectories) {
    md += `| ${r.rank} | **${r.title}** (\`${r.id}\`) | ${r.valence} | **${r.probabilityPct.toFixed(2)}%** | [${r.ci90Pct[0].toFixed(1)}%, ${r.ci90Pct[1].toFixed(1)}%] | ${(r.top3Stability * 100).toFixed(0)}% | ${r.mctsTreeVisits.toLocaleString()} |\n`;
  }

  md += `\n### Worldview Sensitivity Comparison (Top 3 under Each Expert Prior)\n\n`;
  md += `| Worldview Prior | #1 Trajectory | #2 Trajectory | #3 Trajectory |\n`;
  md += `|---|---|---|---|\n`;
  for (const wv of Object.values(h.worldviewComparison)) {
    const t = wv.top3.map((x) => `\`${x.id}\` (${(x.prob * 100).toFixed(1)}%)`);
    md += `| **${wv.name}** | ${t[0]} | ${t[1]} | ${t[2]} |\n`;
  }

  md += `\n### MCTS Maximum-A-Posteriori (MAP) Causal Pathways (All Trajectories)\n\n`;
  for (const r of h.rankedTrajectories) {
    md += `#### #${r.rank}. ${r.title} — **${r.probabilityPct.toFixed(2)}%** *(90% CI: ${r.ci90Pct[0].toFixed(1)}%–${r.ci90Pct[1].toFixed(1)}%)*\n`;
    md += `> ${r.summary}\n\n`;
    md += `- **Mean Final State (${h.config.endYear}):** Cap=${r.meanFinalState.cap}, Infra=${r.meanFinalState.infra}, Econ=${r.meanFinalState.econ}, Conc=${r.meanFinalState.concentration}, Open/China=${r.meanFinalState.open_china_parity}, Geopol=${r.meanFinalState.geopol_stress}, Gov=${r.meanFinalState.governance}, Safety=${r.meanFinalState.safety_integrity}, Phys/Sci=${r.meanFinalState.physical_science}, Backlash=${r.meanFinalState.societal_backlash}\n`;
    md += `- **Highest-Likelihood MCTS Causal Path:**  \n  → ${formatPath(r.mapCausalPath)}\n\n`;
  }
}

const outPath = path.join(resDir, "FULL_TRAJECTORY_CATALOG.md");
fs.writeFileSync(outPath, md, "utf8");
console.log(`Wrote full catalog to ${outPath}`);

// Also print concise worldview comparison & MAP summaries to stdout
for (const hKey of ["3yr", "5yr", "10yr"]) {
  const h = data.horizons[hKey];
  console.log(`\n--- ${h.config.label} WORLDVIEW TOP-3 ---`);
  for (const wv of Object.values(h.worldviewComparison)) {
    console.log(`  ${wv.name.padEnd(32)}: ${wv.top3.map((x) => `${x.id}=${(x.prob * 100).toFixed(1)}%`).join(" | ")}`);
  }
  console.log(`--- ${h.config.label} TOP 3 MAP PATHS ---`);
  for (const r of h.rankedTrajectories.slice(0, 3)) {
    console.log(`  #${r.rank} ${r.id} (${r.probabilityPct}%):`);
    for (let i = 0; i < r.mapCausalPath.length; i++) {
      console.log(`      ${2027 + i}: ${r.mapCausalPath[i].join(", ")}`);
    }
  }
}
