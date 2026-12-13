#!/usr/bin/env node
/**
 * Standalone Zero-Dependency Zero-Float Receipt Auditor (Node.js).
 * Independent second-substrate verifier enforcing Universal SAVCE Law 1:
 *   1. Raw regex lexer scanning outside JSON string literals rejects ANY
 *      floating-point token (decimal point or scientific exponent, incl. 0.0 / 1e3).
 *   2. Structural JSON.parse verifies valid JSON and checks `contains_float === false`
 *      and `Number.isInteger(v)` for every numeric value.
 */

import fs from "node:fs";
import path from "node:path";

const TOKEN_RE =
  /"(?:\\.|[^"\\])*"|(-?(?:0|[1-9]\d*)(?:\.\d+(?:[eE][+-]?\d+)?|[eE][+-]?\d+))/g;

function auditFile(filePath) {
  const text = fs.readFileSync(filePath, "utf8");
  const errors = [];

  // 1. Raw lexical float-token check (catches 0.0, 1.0, 1e3 that JSON.parse turns into JS integers)
  TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = TOKEN_RE.exec(text)) !== null) {
    if (m[1] !== undefined) {
      const line = text.slice(0, m.index).split("\n").length;
      errors.push(`${filePath}:${line}: raw float literal '${m[1]}'`);
      if (errors.length >= 10) {
        errors.push(`${filePath}: (additional errors truncated)`);
        break;
      }
    }
  }

  // 2. Structural parse & integer check
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    errors.push(`${filePath}: JSON.parse failed: ${err.message}`);
    return errors;
  }

  function walk(node, loc) {
    if (typeof node === "number") {
      if (!Number.isInteger(node)) {
        errors.push(`${filePath}:${loc}: non-integer JS number ${node}`);
      }
    } else if (Array.isArray(node)) {
      for (let i = 0; i < node.length; i++) {
        walk(node[i], `${loc}[${i}]`);
      }
    } else if (node !== null && typeof node === "object") {
      if (Object.prototype.hasOwnProperty.call(node, "contains_float")) {
        if (node.contains_float !== false) {
          errors.push(
            `${filePath}:${loc}.contains_float is ${JSON.stringify(node.contains_float)} (must be false)`
          );
        }
      }
      for (const [k, v] of Object.entries(node)) {
        walk(v, `${loc}.${k}`);
      }
    }
  }
  walk(parsed, "$");
  return errors;
}

function collectTargets(args) {
  const out = [];
  for (const raw of args) {
    const st = fs.statSync(raw);
    if (st.isFile()) {
      out.push(raw);
    } else if (st.isDirectory()) {
      const entries = fs.readdirSync(raw).sort();
      for (const name of entries) {
        if (name.endsWith(".json")) {
          const full = path.join(raw, name);
          if (fs.statSync(full).isFile()) out.push(full);
        }
      }
    }
  }
  return out;
}

const args = process.argv.slice(2);
if (args.length < 1) {
  console.error("Usage: node audit_receipts.mjs <file_or_dir> [...]");
  process.exit(2);
}

const targets = collectTargets(args);
if (targets.length === 0) {
  console.error("[AUDIT FAIL] No JSON receipt files found.");
  process.exit(1);
}

let totalErrors = 0;
for (const fp of targets) {
  const errs = auditFile(fp);
  if (errs.length > 0) {
    totalErrors += errs.length;
    console.log(`[FAIL] ${fp} (${errs.length} violation(s))`);
    for (const e of errs) console.error("  ERROR:", e);
  } else {
    console.log(`[PASS] ${fp} (contains_float=false, 0 float tokens)`);
  }
}

if (totalErrors > 0) {
  process.exit(1);
}
console.log(`[AUDIT PASS] Node.js zero-float auditor verified ${targets.length} file(s).`);
