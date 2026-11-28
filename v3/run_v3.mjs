/**
 * v3 Multi-Core CPU Orchestrator for the Adversarial Stock-Flow + Multi-Agent MCTS Engine.
 *
 * Usage (when ready to run):
 *   node v3/run_v3.mjs                 # Full production sweep across all CPU cores
 *   node v3/run_v3.mjs --fast          # Quick verification sweep (~15-25s)
 *   node v3/run_v3.mjs --hindcast-only # Run only Stage 1 (Q4 2022 → Q4 2026 validation)
 *   node v3/run_v3.mjs --workers=8     # Override CPU worker count
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Worker } from "node:worker_threads";
import { fileURLToPath } from "node:url";

import {
  BASELINE_PARAMS,
  HORIZONS_V3,
  WORLDVIEW_OVERRIDES,
} from "./config.mjs";
import { runHistoricalHindcast } from "./hindcast.mjs";
import {
  runStrategicMCTS,
  runSubsetSimulation,
  RARE_TAIL_DEFINITIONS,
} from "./mcts_strategic.mjs";
import {
  discoverEmergentClusters,
  runSobolSensitivity,
} from "./clustering_and_sobol.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKER_PATH = path.join(__dirname, "worker.mjs");
const RESULTS_DIR = path.join(__dirname, "results");

function parseCliArgs() {
  const args = process.argv.slice(2);
  const fast = args.includes("--fast");
  const hindcastOnly = args.includes("--hindcast-only");
  const workersArg = args.find((a) => a.startsWith("--workers="));
  const defaultWorkers = Math.max(1, Math.min(16, (os.availableParallelism ? os.availableParallelism() : os.cpus().length) - 1 || 1));
  const workers = workersArg ? Math.max(1, parseInt(workersArg.split("=")[1], 10)) : defaultWorkers;

  return {
    fast,
    hindcastOnly,
    workers,
    hindcastRollouts: fast ? 4000 : 20000,
    unbiasedRollouts: fast ? 24000 : 120000,
    clusterSampleSize: fast ? 4000 : 12000,
    worldviewRollouts: fast ? 6000 : 24000,
    mctsIterations: fast ? 3500 : 15000,
    subsetPerLevel: fast ? 800 : 2400,
    sobolBaseN: fast ? 96 : 256,
    sobolReplicates: fast ? 4 : 8,
  };
}

/**
 * Dispatch a parallel batch of quarterly multi-agent rollouts across worker_threads.
 */
function runParallelBatch(horizonQuarters, params, totalRollouts, keepMetaTotal, workers, baseSeed) {
  const perWorker = Math.floor(totalRollouts / workers);
  const remainder = totalRollouts % workers;
  const metaPerWorker = Math.ceil(keepMetaTotal / workers);

  const promises = [];
  for (let w = 0; w < workers; w++) {
    const count = perWorker + (w < remainder ? 1 : 0);
    if (count <= 0) continue;
    promises.push(
      new Promise((resolve, reject) => {
        const worker = new Worker(WORKER_PATH, {
          workerData: {
            horizonQuarters,
            params,
            numRollouts: count,
            seed: baseSeed + w * 104729,
            keepMetaCount: metaPerWorker,
          },
        });
        worker.on("message", resolve);
        worker.on("error", reject);
        worker.on("exit", (code) => {
          if (code !== 0) reject(new Error(`Worker exited with code ${code}`));
        });
      })
    );
  }

  return Promise.all(promises).then((parts) => {
    const allFeatures = [];
    const sampleMetas = [];
    const milestones = {};
    const sums = {};
    let totalN = 0;

    for (const part of parts) {
      totalN += part.numRollouts;
      for (const f of part.featuresFlat) allFeatures.push(f);
      for (const m of part.sampleMetas) sampleMetas.push(m);
      for (const [k, v] of Object.entries(part.milestones)) {
        milestones[k] = (milestones[k] || 0) + v;
      }
      for (const [k, v] of Object.entries(part.sums)) {
        sums[k] = (sums[k] || 0) + v;
      }
    }

    const milestoneRates = {};
    for (const [k, v] of Object.entries(milestones)) {
      milestoneRates[k] = Number((v / totalN).toFixed(4));
    }
    const means = {
      usMeanCap: Number((sums.sumUsCap / totalN).toFixed(3)),
      openMeanCap: Number((sums.sumOpenCap / totalN).toFixed(3)),
      chinaMeanCap: Number((sums.sumChinaCap / totalN).toFixed(3)),
      gwEnergized: Number((sums.sumGw / totalN).toFixed(1)),
      aiRevenueUsdB: Number((sums.sumRev / totalN).toFixed(1)),
      capexUsdB: Number((sums.sumCapex / totalN).toFixed(1)),
      roiCoverage: Number((sums.sumRoi / totalN).toFixed(3)),
      maxCapexDrawdown: Number((sums.sumDrawdown / totalN).toFixed(3)),
    };

    return { totalN, allFeatures, sampleMetas, milestoneRates, means };
  });
}

function writeMarkdownReport(report, outPath) {
  let md = `# AI Race v3 — Multi-Agent Stock-Flow MCTS & Emergent Trajectory Report\n\n`;
  md += `**Generated:** ${report.generatedAt}  \n`;
  md += `**Architecture:** Quarterly Stock-Flow Physical/Balance-Sheet Physics (\`dt=0.25yr\`), 6-Actor Quantal Response Game Theory, 5-Axis Jagged Capabilities, Hawkes Self-Exciting Crisis Cascades, Unsupervised Emergent Clustering (zero pre-baked labels), Multi-Agent Strategic MCTS, Au & Beck Rare-Event Subset Simulation, and Saltelli/Sobol Global Sensitivity.\n\n`;

  // Stage 1: Hindcast
  const hc = report.hindcast2022to2026;
  md += `---\n\n## Stage 1: Historical Hindcast Validation (Q4 2022 → Q4 2026)\n\n`;
  md += `- **Rollouts:** ${hc.numRollouts.toLocaleString()} | **Targets inside 80% Cone:** ${hc.summary.targetsWithin80PctCone} | **Mean |z-score|:** ${hc.summary.meanAbsZScore}\n`;
  md += `- **Simulated Negative Hyperscaler FCF Rate (Q4 2026):** ${hc.summary.simulatedNegativeFcfRatePct}% | **Pre-RSI (AL5=0%) Rate:** ${hc.summary.simulatedPreRsiRatePct}%\n\n`;
  md += `| Metric | Empirical Q4 2026 | Simulated Median | P10–P90 Cone | Empirical Pctile | z-score | Norm CRPS |\n`;
  md += `|---|---:|---:|---:|---:|---:|---:|\n`;
  for (const [k, m] of Object.entries(hc.metrics)) {
    md += `| \`${k}\` (${m.unit}) | ${m.empirical2026Target} | ${m.simulatedMedian} | [${m.simulatedP10_P90[0]}, ${m.simulatedP10_P90[1]}] | ${m.empiricalPercentileInForecast}% | ${m.zScore} | ${m.normalizedCRPS} |\n`;
  }

  // Per Horizon
  for (const hKey of ["3yr", "5yr", "10yr"]) {
    const h = report.horizons[hKey];
    if (!h) continue;
    md += `\n---\n\n## ${h.config.label}\n\n`;
    md += `### Unsupervised Emergent Trajectories (Silhouette-Selected K=${h.emergentClustering.selectedK}, Sil=${h.emergentClustering.silhouetteScore})\n\n`;
    md += `| Rank | Emergent Descriptor | Prob (%) | US AI R&D | Revenue ($B) | Energized GW | Max Capex DD | US–China Gap | Taiwan Rupture |\n`;
    md += `|---:|---|---:|---:|---:|---:|---:|---:|---:|\n`;
    for (const c of h.emergentClustering.rankedEmergentClusters) {
      const p = c.centroidPhysical;
      md += `| ${c.rank} | **${c.emergentDescriptor}** (\`${c.clusterId}\`) | **${c.probabilityPct.toFixed(2)}%** | ${p.us_ai_rd} | $${p.ai_revenue_usd_b}B | ${p.gw_energized} GW | ${(p.max_capex_drawdown * 100).toFixed(1)}% | ${p.us_vs_china_gap} | ${(p.taiwan_ruptured * 100).toFixed(1)}% |\n`;
    }

    md += `\n### Multi-Agent Strategic MCTS — Highest-Leverage Year-1 Forks\n\n`;
    md += `| Strategic Fork | QRE Prior | Leverage Index | US Cap | Revenue ($B) | Max DD% | RSI% | Taiwan% | Catastrophic% |\n`;
    md += `|---|---:|---:|---:|---:|---:|---:|---:|---:|\n`;
    for (const f of h.strategicMCTS.criticalStrategicForks) {
      const o = f.conditionalOutcomes;
      md += `| **${f.label}** | ${f.qrePriorPct}% | ${f.strategicLeverageIndex} | ${o.usMeanCap} | $${o.revenueUsdB}B | ${o.maxDrawdownPct}% | ${o.rsiPct}% | ${o.taiwanPct}% | ${o.catastrophicPct}% |\n`;
    }

    md += `\n### Rare-Event Multilevel Subset Simulation (Tail Probabilities)\n\n`;
    md += `| Rare Tail Event | Estimated Probability | Levels Used |\n`;
    md += `|---|---:|---:|\n`;
    for (const t of Object.values(h.rareEventTails)) {
      md += `| ${t.label} | **${t.probabilityPct.toFixed(3)}%** | ${t.levelsUsed} |\n`;
    }

    md += `\n### Sobol Global Sensitivity — Top Structural Drivers (Total Effect S_T)\n\n`;
    for (const [outK, sob] of Object.entries(h.sobolSensitivity.sensitivityByOutput)) {
      const top3 = sob.topDrivers
        .slice(0, 3)
        .map((d) => `\`${d.parameter}\` (S_T=${d.totalEffect_ST}, S_1=${d.firstOrder_S1})`)
        .join(", ");
      md += `- **${outK}** (mean=${sob.mean}, std=${sob.std}): ${top3}\n`;
    }
  }

  fs.writeFileSync(outPath, md, "utf8");
}

async function main() {
  const cfg = parseCliArgs();
  const t0 = Date.now();
  fs.mkdirSync(RESULTS_DIR, { recursive: true });

  console.log(`=== AI Race v3 Engine (${cfg.fast ? "FAST" : "FULL"} mode, ${cfg.workers} CPU workers) ===`);

  // STAGE 1: Historical Hindcast (Q4 2022 -> Q4 2026)
  console.log(`\n[Stage 1] Running Historical Hindcast Q4 2022 → Q4 2026 (${cfg.hindcastRollouts.toLocaleString()} rollouts)...`);
  const hindcast = runHistoricalHindcast(cfg.hindcastRollouts, BASELINE_PARAMS, 202211);
  console.log(`  Hindcast complete: ${hindcast.summary.targetsWithin80PctCone} targets inside 80% cone, mean |z|=${hindcast.summary.meanAbsZScore}`);

  if (cfg.hindcastOnly) {
    fs.writeFileSync(path.join(RESULTS_DIR, "hindcast_2022_2026.json"), JSON.stringify(hindcast, null, 2));
    console.log(`Saved hindcast to ${path.join(RESULTS_DIR, "hindcast_2022_2026.json")}`);
    return;
  }

  const fullReport = {
    generatedAt: new Date().toISOString(),
    runConfig: cfg,
    hindcast2022to2026: hindcast,
    horizons: {},
  };

  for (const [hIdx, hKey] of ["3yr", "5yr", "10yr"].entries()) {
    const hCfg = HORIZONS_V3[hKey];
    console.log(`\n=============================================================`);
    console.log(`Running ${hCfg.label} (${hCfg.quarters} quarterly steps)`);
    console.log(`=============================================================`);

    // STAGE 2: Multi-Core Unbiased Quarterly Multi-Agent Rollouts
    console.log(`  [Stage 2] Dispatching ${cfg.unbiasedRollouts.toLocaleString()} quarterly rollouts across ${cfg.workers} workers...`);
    const baseBatch = await runParallelBatch(
      hCfg.quarters,
      BASELINE_PARAMS,
      cfg.unbiasedRollouts,
      cfg.clusterSampleSize,
      cfg.workers,
      100000 + hIdx * 1000000
    );

    // STAGE 3: Zero-Prior Unsupervised Emergent Trajectory Clustering
    console.log(`  [Stage 3] Discovering emergent trajectory clusters (K=6..10, Silhouette selection)...`);
    const clustering = discoverEmergentClusters(
      baseBatch.sampleMetas,
      baseBatch.allFeatures,
      6,
      10,
      2026 + hIdx * 100
    );
    console.log(`    Selected K=${clustering.selectedK} (Silhouette=${clustering.silhouetteScore}). Top 3 emergent clusters:`);
    for (const c of clustering.rankedEmergentClusters.slice(0, 3)) {
      console.log(`      #${c.rank} | ${c.probabilityPct.toFixed(2)}% | ${c.emergentDescriptor}`);
    }

    // Named Worldview Comparison (assigned onto the same emergent cluster centroids!)
    const worldviewSummaries = {};
    for (const [wKey, wSpec] of Object.entries(WORLDVIEW_OVERRIDES)) {
      if (wKey === "empirical_baseline") {
        worldviewSummaries[wKey] = {
          name: wSpec.name,
          means: baseBatch.means,
          milestoneRates: baseBatch.milestoneRates,
        };
        continue;
      }
      const wParams = { ...BASELINE_PARAMS, ...wSpec.overrides };
      const wBatch = await runParallelBatch(
        hCfg.quarters,
        wParams,
        cfg.worldviewRollouts,
        0,
        cfg.workers,
        500000 + hIdx * 100000 + wKey.length * 7919
      );
      worldviewSummaries[wKey] = {
        name: wSpec.name,
        means: wBatch.means,
        milestoneRates: wBatch.milestoneRates,
      };
    }

    // STAGE 4: Multi-Agent Strategic MCTS
    console.log(`  [Stage 4] Running Multi-Agent Strategic MCTS (${cfg.mctsIterations.toLocaleString()} iterations)...`);
    const strategicMCTS = runStrategicMCTS(hCfg.quarters, BASELINE_PARAMS, cfg.mctsIterations, 7770 + hIdx * 100);

    // STAGE 5: Rare-Event Multilevel Subset Simulation
    console.log(`  [Stage 5] Running Au & Beck Multilevel Subset Simulation for 4 rare tails...`);
    const rareEventTails = {};
    for (const [tIdx, tailKey] of Object.keys(RARE_TAIL_DEFINITIONS).entries()) {
      rareEventTails[tailKey] = runSubsetSimulation(
        hCfg.quarters,
        BASELINE_PARAMS,
        tailKey,
        cfg.subsetPerLevel,
        0.2,
        5,
        31415 + hIdx * 1000 + tIdx * 97
      );
    }

    // STAGE 6: Saltelli / Sobol Global Sensitivity Analysis
    console.log(`  [Stage 6] Running Saltelli/Sobol Global Sensitivity (N_base=${cfg.sobolBaseN}, 10 params)...`);
    const sobol = runSobolSensitivity(hCfg.quarters, cfg.sobolBaseN, cfg.sobolReplicates, 4242 + hIdx * 500);

    fullReport.horizons[hKey] = {
      config: hCfg,
      baselineMeans: baseBatch.means,
      milestoneRates: baseBatch.milestoneRates,
      emergentClustering: clustering,
      worldviewComparison: worldviewSummaries,
      strategicMCTS,
      rareEventTails,
      sobolSensitivity: sobol,
    };

    // Export per-horizon emergent clusters CSV
    const csvRows = [
      "rank,cluster_id,emergent_descriptor,probability_pct,rollout_count,us_ai_rd,ai_revenue_usd_b,gw_energized,roi_coverage,max_capex_drawdown,us_vs_china_gap,us_vs_open_gap,inference_share,alignment_assurance,taiwan_ruptured",
      ...clustering.rankedEmergentClusters.map((c) => {
        const p = c.centroidPhysical;
        return `${c.rank},"${c.clusterId}","${c.emergentDescriptor}",${c.probabilityPct},${c.rolloutCount},${p.us_ai_rd},${p.ai_revenue_usd_b},${p.gw_energized},${p.roi_coverage},${p.max_capex_drawdown},${p.us_vs_china_gap},${p.us_vs_open_gap},${p.inference_share},${p.alignment_assurance},${p.taiwan_ruptured}`;
      }),
    ];
    fs.writeFileSync(path.join(RESULTS_DIR, `emergent_clusters_${hKey}.csv`), csvRows.join("\n"), "utf8");
  }

  fs.writeFileSync(path.join(RESULTS_DIR, "v3_full_results.json"), JSON.stringify(fullReport, null, 2), "utf8");
  writeMarkdownReport(fullReport, path.join(RESULTS_DIR, "v3_emergent_report.md"));

  const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
  console.log(`\n=== v3 Sweep Complete in ${elapsed}s ===`);
  console.log(`Full JSON:   ${path.join(RESULTS_DIR, "v3_full_results.json")}`);
  console.log(`Full Report: ${path.join(RESULTS_DIR, "v3_emergent_report.md")}`);
}

main().catch((err) => {
  console.error("v3 execution failed:", err);
  process.exit(1);
});
