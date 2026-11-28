import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const dir = path.resolve(__dirname, "../v4");

// 1. Force pure LF on Linux shell & requirements files
for (const lfFile of ["setup_vm.sh", "requirements.txt"]) {
  const p = path.join(dir, lfFile);
  const raw = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  fs.writeFileSync(p, raw, "utf8");
  console.log(`[LF OK] ${lfFile} (${raw.includes("\r") ? "HAS CR!" : "pure LF"})`);
}

// 2. Collect top-level symbols across all .py modules
const pyFiles = fs.readdirSync(dir).filter((f) => f.endsWith(".py")).sort();
const exportedByMod = {};
const fileContents = {};

for (const f of pyFiles) {
  const txt = fs.readFileSync(path.join(dir, f), "utf8");
  fileContents[f] = txt;
  const mod = f.replace(/\.py$/, "");
  const defs = new Set();
  for (const m of txt.matchAll(/^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)/gm)) defs.add(m[1]);
  for (const m of txt.matchAll(/^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=/gm)) defs.add(m[1]);
  exportedByMod[mod] = defs;
}

let errors = 0;

for (const f of pyFiles) {
  const txt = fileContents[f];

  // Check local cross-module imports
  const impRegex = /^from\s+([a-z_][a-z0-9_]*)\s+import\s+(?:\(([\s\S]*?)\)|([^\n]+))/gm;
  for (const m of txt.matchAll(impRegex)) {
    const mod = m[1];
    if (!exportedByMod[mod]) continue;
    const namesRaw = (m[2] || m[3]).replace(/#[^\n]*/g, "");
    const names = namesRaw
      .split(",")
      .map((s) => s.trim().split(/\s+as\s+/)[0].trim())
      .filter(Boolean);
    for (const nm of names) {
      if (!exportedByMod[mod].has(nm)) {
        console.error(`[IMPORT ERROR] ${f}: symbol "${nm}" not found in ${mod}.py`);
        errors++;
      }
    }
  }

  // Check balanced parentheses / brackets / braces (outside strings & comments)
  const stripped = txt
    .replace(/"""[\s\S]*?"""/g, '""')
    .replace(/'''[\s\S]*?'''/g, "''")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/#[^\n]*/g, "");
  const stack = [];
  const pairs = { ")": "(", "]": "[", "}": "{" };
  for (const ch of stripped) {
    if ("([{".includes(ch)) stack.push(ch);
    else if (")]}".includes(ch)) {
      if (stack.pop() !== pairs[ch]) {
        console.error(`[SYNTAX ERROR] ${f}: unmatched delimiter '${ch}'`);
        errors++;
        break;
      }
    }
  }
  if (stack.length > 0) {
    console.error(`[SYNTAX ERROR] ${f}: unclosed delimiters ${stack.join("")}`);
    errors++;
  }

  console.log(`[PY OK] ${f.padEnd(24)} (${txt.split("\n").length} lines)`);
}

// 3. Exact MacroState & MicroState NamedTuple field alignment checks
const macroCls = fileContents["config.py"].match(/class MacroState\(NamedTuple\):([\s\S]*?)\n\ndef /)[1];
const macroFields = [...macroCls.matchAll(/^\s{4}([a-z_][a-z0-9_]*):/gm)].map((x) => x[1]);
console.log(`[SCHEMA] MacroState fields: ${macroFields.length}`);

for (const fn of ["initial_state_2026_q4", "initial_state_2022_q4"]) {
  const body = fileContents["config.py"].split(`def ${fn}()`)[1].split("\ndef ")[0];
  for (const fld of macroFields) {
    if (!new RegExp(`\\b${fld}=`).test(body)) {
      console.error(`[SCHEMA ERROR] config.py:${fn} missing field "${fld}"`);
      errors++;
    }
  }
}

const retBlock = fileContents["sfc_physics.py"].split("return MacroState(")[1].split(")\n")[0];
for (const fld of macroFields) {
  if (!new RegExp(`\\b${fld}=`).test(retBlock)) {
    console.error(`[SCHEMA ERROR] sfc_physics.py:step_quarter return MacroState missing "${fld}"`);
    errors++;
  }
}

const microCls = fileContents["contagion_network.py"].match(/class MicroState\(NamedTuple\):([\s\S]*?)\n\ndef /)[1];
const microFields = [...microCls.matchAll(/^\s{4}([a-z_][a-z0-9_]*):/gm)].map((x) => x[1]);
console.log(`[SCHEMA] MicroState fields: ${microFields.length} (${microFields.join(", ")})`);
for (const anchor of ["return MicroState(", "next_micro = MicroState("]) {
  const blk = fileContents["contagion_network.py"].split(anchor)[1].split(")\n")[0];
  for (const fld of microFields) {
    if (!new RegExp(`\\b${fld}=`).test(blk)) {
      console.error(`[SCHEMA ERROR] contagion_network.py (${anchor}) missing "${fld}"`);
      errors++;
    }
  }
}

console.log(errors === 0 ? "\nALL STATIC CHECKS PASSED (0 errors)" : `\nFAILED WITH ${errors} ERRORS`);
process.exit(errors > 0 ? 1 : 0);
