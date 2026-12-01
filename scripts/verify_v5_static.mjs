#!/usr/bin/env node
/**
 * Static schema, import, JAX-purity, red-team regression guard, JS-syntax, and Linux LF verifier for v5.3+ (updated for v5.4).
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const V5_DIR = path.join(REPO_ROOT, "v5");
const SCRIPTS_DIR = path.join(REPO_ROOT, "scripts");

let errors = 0;
function fail(msg) {
  console.error("[FAIL]", msg);
  errors++;
}
function ok(msg) {
  console.log("[OK]  ", msg);
}

// 1. Pure Linux LF check on shell & requirements files
for (const fname of ["setup_vm.sh", "requirements.txt"]) {
  const fpath = path.join(V5_DIR, fname);
  if (!fs.existsSync(fpath)) {
    fail(`Missing ${fpath}`);
    continue;
  }
  const raw = fs.readFileSync(fpath, "utf8");
  if (raw.includes("\r\n")) {
    fs.writeFileSync(fpath, raw.replace(/\r\n/g, "\n"), "utf8");
    ok(`${fname}: converted CRLF -> pure LF`);
  } else {
    ok(`${fname}: pure LF`);
  }
}

// 2. Python syntax-hygiene & bracket-balance checker across all v5/*.py + scripts/score_ledger.py
const pyFiles = [
  ...fs.readdirSync(V5_DIR).filter((f) => f.endsWith(".py")).sort().map((f) => path.join(V5_DIR, f)),
  path.join(SCRIPTS_DIR, "score_ledger.py"),
  path.join(SCRIPTS_DIR, "test_v5_physics.py"),
  path.join(SCRIPTS_DIR, "compare_ablations.py"),
  // v5.4: tests and validation harnesses
  ...["tests", "validation"].flatMap((sub) => {
    const d = path.join(V5_DIR, sub);
    return fs.existsSync(d) ? fs.readdirSync(d).filter((f) => f.endsWith(".py")).sort().map((f) => path.join(d, f)) : [];
  }),
];

const pySources = {};
for (const fpath of pyFiles) {
  const rel = path.relative(REPO_ROOT, fpath);
  const src = fs.readFileSync(fpath, "utf8");
  pySources[path.basename(fpath)] = src;
  const lines = src.split(/\r?\n/);

  const stack = [];
  const pairs = { ")": "(", "]": "[", "}": "{" };
  let inTriple = null;
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    let i = 0;
    let inStr = null;
    while (i < line.length) {
      const ch = line[i];
      const tri = line.slice(i, i + 3);
      if (inTriple) {
        if (tri === inTriple) { inTriple = null; i += 3; continue; }
        i++; continue;
      }
      if (!inStr && (tri === '"""' || tri === "'''")) { inTriple = tri; i += 3; continue; }
      if (!inStr && ch === "#") break;
      if (inStr) {
        if (ch === "\\") { i += 2; continue; }
        if (ch === inStr) inStr = null;
        i++; continue;
      }
      if (ch === '"' || ch === "'") { inStr = ch; i++; continue; }
      if ("([{".includes(ch)) stack.push({ ch, line: li + 1 });
      else if (")]}".includes(ch)) {
        const top = stack.pop();
        if (!top || top.ch !== pairs[ch]) fail(`${rel}:${li + 1} unmatched '${ch}'`);
      }
      i++;
    }
  }
  if (inTriple) fail(`${rel}: unclosed triple-quoted string`);
  if (stack.length > 0) fail(`${rel}: unclosed '${stack[stack.length - 1].ch}' at line ${stack[stack.length - 1].line}`);
  if (/[A-Za-z]:\\Users\\|\/Users\/[A-Za-z0-9_.-]+\//.test(src)) fail(`${rel}: contains hardcoded personal home path`);
  ok(`[PY] ${rel.padEnd(34)} (${lines.length} lines)`);
}

// 3. Schema consistency checks
function extractNamedTupleFields(src, className) {
  const re = new RegExp(`class\\s+${className}\\(NamedTuple\\):([\\s\\S]*?)(?=\\n\\n(?:def |class |[A-Z_]+\\s*=)|$)`);
  const m = src.match(re);
  if (!m) return null;
  const fields = [];
  for (const line of m[1].split(/\r?\n/)) {
    const fm = line.match(/^\s{4}([a-zA-Z_][a-zA-Z0-9_]*)\s*:/);
    if (fm) fields.push(fm[1]);
  }
  return fields;
}

const cfgSrc = pySources["config.py"];
const physSrc = pySources["sfc_physics.py"];
const contSrc = pySources["contagion_network.py"];
const calSrc = pySources["calibration.py"];
const marlSrc = pySources["marl_selfplay.py"];
const clSrc = pySources["clustering_and_sobol.py"];

const macroFields = extractNamedTupleFields(cfgSrc, "MacroState");
const paramFields = extractNamedTupleFields(cfgSrc, "Params");
const policyFields = extractNamedTupleFields(cfgSrc, "PolicyIntervention");
const microFields = extractNamedTupleFields(contSrc, "MicroState");

if (!macroFields || macroFields.length !== 70) fail(`MacroState expected 70 fields (v5.4 catastrophe_shock, v5.7 ai_revenue_growth), got ${macroFields?.length}`);
else ok(`[SCHEMA] MacroState fields: ${macroFields.length}`);

if (!paramFields || paramFields.length !== 17) fail(`Params expected 17 fields (9 SMC + 8 external), got ${paramFields?.length}`);
else ok(`[SCHEMA] Params fields: ${paramFields.length} (9 SMC + 8 External)`);

if (!policyFields || policyFields.length !== 4) fail(`PolicyIntervention expected 4 fields, got ${policyFields?.length}`);
else ok(`[SCHEMA] PolicyIntervention fields: ${policyFields.length}`);

if (!microFields || microFields.length !== 6) fail(`MicroState expected 6 fields, got ${microFields?.length}`);
else ok(`[SCHEMA] MicroState fields: ${microFields.length}`);

for (const [fname, src] of [["config.py", cfgSrc], ["sfc_physics.py", physSrc]]) {
  const matches = [...src.matchAll(/return MacroState\(([\s\S]*?)\n\s*\)/g)];
  if (matches.length === 0) fail(`${fname}: no 'return MacroState(...)' found`);
  for (let idx = 0; idx < matches.length; idx++) {
    const body = matches[idx][1];
    const assigned = new Set([...body.matchAll(/^\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=/gm)].map((m) => m[1]));
    const missing = macroFields.filter((f) => !assigned.has(f));
    const extra = [...assigned].filter((f) => !macroFields.includes(f));
    if (missing.length > 0) fail(`${fname} MacroState() #${idx + 1} missing fields: ${missing.join(", ")}`);
    if (extra.length > 0) fail(`${fname} MacroState() #${idx + 1} unknown fields: ${extra.join(", ")}`);
  }
}

// 4. Red-team regression guards!
const obsMatch = physSrc.match(/OBS_DIM:\s*int\s*=\s*(\d+)/);
if (!obsMatch || Number(obsMatch[1]) !== 32) fail(`Expected OBS_DIM = 32 (un-aliased 4 policy channels), got ${obsMatch?.[1]}`);
else ok("[GUARD]  OBS_DIM = 32 (un-aliased PolicyIntervention channels)");

if (!clSrc.includes('static_argnames=("k", "max_iter")')) fail("clustering_and_sobol.py missing static_argnames on _fit_diag_gmm_em");
else ok("[GUARD]  _fit_diag_gmm_em uses static_argnames");

if (clSrc.includes("_halton_matrix")) fail("clustering_and_sobol.py still contains unscrambled _halton_matrix");
else ok("[GUARD]  Sobol uses scrambled LHS (no unscrambled 28-D Halton)");

if (!calSrc.includes("jax.random.truncated_normal")) fail("calibration.py missing exact truncated_normal prior sampling");
else ok("[GUARD]  calibration.py uses exact truncated_normal (zero clip spikes)");

if (!marlSrc.includes("w1.at[p_lo:p_hi, :].set(0.0)")) fail("marl_selfplay.py missing zero-init for PolicyIntervention input weights");
else ok("[GUARD]  marl_selfplay.py zero-initializes PolicyIntervention input rows");

if (physSrc.includes("- 0.20 * s.taiwan_trade_shock")) fail("sfc_physics.py still leaks taiwan_trade_shock into grid_policy_push");
else ok("[GUARD]  Strict zero double-counting between energy drag and Taiwan drag");

if (!fs.existsSync(path.join(V5_DIR, "data", "historical_2022_2026.csv"))) fail("Missing v5/data/historical_2022_2026.csv");
else ok("[DATA]   v5/data/historical_2022_2026.csv present");

if (clSrc.includes('np.percentile(Xf[:, idx["us_ai_rd"]], 25)')) fail("clustering_and_sobol.py still uses tautological 25th-percentile PRIM plateau");
else ok("[GUARD]  PRIM normal_tech_plateau uses absolute structural threshold");

if (!marlSrc.includes("last_values: jnp.ndarray")) fail("marl_selfplay.py missing Q40 last_values GAE bootstrap");
else ok("[GUARD]  marl_selfplay.py bootstraps V(s_T) at time-limit truncation");

// v5.4 guards (schema-level only; behaviour is tested by pytest in v5/tests/)
if (!marlSrc.includes("prior_logits: jnp.ndarray")) fail("marl_selfplay.py missing v5.4 behaviour-prior logits in RolloutBatch");
else ok("[GUARD]  marl_selfplay.py carries QRE behaviour-prior logits (v5.4)");
if (/actions\[\d\]\s*==/.test(physSrc.split("def compute_agent_rewards")[1]?.split("def qre_heuristic_policy")[0] ?? "")) {
  fail("compute_agent_rewards still contains action-conditional terms");
} else ok("[GUARD]  compute_agent_rewards has no action-conditional terms (v5.4)");
if (!fs.existsSync(path.join(V5_DIR, "tests", "test_v54_invariants.py"))) fail("Missing v5/tests/test_v54_invariants.py");
else ok("[GUARD]  v5/tests/test_v54_invariants.py present (run with pytest)");

const featBlock = clSrc.match(/EVAL_FEATURE_NAMES:\s*Tuple\[str,\s*\.\.\.\]\s*=\s*\(([\s\S]*?)\)/);
const featNames = featBlock ? [...featBlock[1].matchAll(/"([a-z0-9_]+)"/g)].map((m) => m[1]) : [];
const extBlock = clSrc.match(/def extract_eval_features[\s\S]*?return jnp\.asarray\(\[([\s\S]*?)\],\s*dtype=jnp\.float32\)/);
const extItems = extBlock ? extBlock[1].split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#")) : [];
if (featNames.length !== extItems.length || featNames.length !== 32) {
  fail(`EVAL_FEATURE_NAMES (${featNames.length}) != extract_eval_features (${extItems.length})`);
} else {
  ok(`[SCHEMA] EVAL_FEATURE_NAMES & extract_eval_features: ${featNames.length} dims`);
}

// 5. Browser Explorer inline JS syntax check
const htmlPath = path.join(V5_DIR, "explorer", "index.html");
if (!fs.existsSync(htmlPath)) {
  fail("Missing v5/explorer/index.html");
} else {
  const html = fs.readFileSync(htmlPath, "utf8");
  const sm = html.match(/<script>([\s\S]*?)<\/script>/);
  if (!sm) fail("No <script> block in v5/explorer/index.html");
  else {
    try {
      new vm.Script(sm[1], { filename: "v5/explorer/index.html" });
      ok("[JS]     v5/explorer/index.html inline script syntax valid");
    } catch (e) {
      fail(`v5/explorer/index.html JS syntax error: ${e.message}`);
    }
  }
}

if (errors > 0) {
  console.error(`\nSTATIC VERIFICATION FAILED (${errors} errors)`);
  process.exit(1);
} else {
  console.log("\nALL v5.7 STATIC & RED-TEAM REGRESSION CHECKS PASSED (0 errors)");
}
