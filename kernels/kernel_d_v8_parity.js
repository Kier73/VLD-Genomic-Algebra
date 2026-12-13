'use strict';
/* ============================================================================
 * Kernel D — Node.js V8 Pure-JS Int32Array Parity Check (ES2019 Zero-Float)
 * Matches EG2_vDNA_Ribosome.gs ES2019 zero-float rules:
 *   - 0 Float32Array / Float64Array
 *   - 0 float literals, 0 Math.exp/Math.sqrt/Math.sin/etc.
 *   - 0 BigInt suffixes, 0 optional chaining, 0 nullish coalescing
 *   - Uses Int32Array, Uint8Array, Int16Array, Math.imul, bitwise ops, and
 *     pure integer idiv32/isqrt32.
 * Also executes Kernel E (live WebAssembly.instantiate of vld_core_fwht_ternary.wasm)
 * to prove 5-way bit-exact SHA-256 parity!
 * ============================================================================ */
var fs = require('fs');
var crypto = require('crypto');

var EG2_D_MODEL = 512;
var EG2_D_FF = 2048;
var EG2_N_HEADS = 4;
var EG2_N_KV_HEADS = 1;
var EG2_HEAD_DIM = 128;
var EG2_N_ACTIVE = 6;
var EG2_N_KOOPMAN = 3;
var EG2_KOOPMAN_RANK = 64;
var EG2_D_OUT = 768;
var EG2_SEQ_LEN = 8;
var Q4_GROUP_SIZE = 32;
var EG2_OPS_PER_TOKEN = 23495424;

var VLD_EXP_LUT_Q12 = new Int32Array([
  4095, 3969, 3847, 3729, 3614, 3503, 3395, 3291,
  3190, 3091, 2996, 2904, 2815, 2728, 2644, 2563,
  2484, 2408, 2334, 2262, 2192, 2125, 2059, 1996,
  1935, 1875, 1817, 1762, 1707, 1655, 1604, 1555,
  1507, 1460, 1415, 1372, 1330, 1289, 1249, 1211,
  1173, 1137, 1102, 1068, 1036, 1004,  973,  943,
   914,  886,  859,  832,  807,  782,  758,  734,
   712,  690,  669,  648,  628,  609,  590,  572,
   554,  537,  521,  505,  489,  474,  460,  445,
   432,  418,  406,  393,  381,  369,  358,  347,
   336,  326,  316,  306,  297,  288,  279,  270,
   262,  254,  246,  238,  231,  224,  217,  210,
   204,  198,  192,  186,  180,  174,  169,  164,
   159,  154,  149,  145,  140,  136,  132,  128,
   124,  120,  116,  113,  109,  106,  103,   99,
    96,   93,   90,   88,   85,   82,   80,   77,
    75,   73,   70,   68,   66,   64,   62,   60,
    58,   57,   55,   53,   52,   50,   48,   47,
    45,   44,   43,   41,   40,   39,   38,   37,
    35,   34,   33,   32,   31,   30,   29,   28,
    28,   27,   26,   25,   24,   24,   23,   22,
    21,   21,   20,   20,   19,   18,   18,   17,
    17,   16,   16,   15,   15,   14,   14,   13,
    13,   13,   12,   12,   12,   11,   11,   10,
    10,   10,   10,    9,    9,    9,    8,    8,
     8,    8,    7,    7,    7,    7,    7,    6,
     6,    6,    6,    6,    5,    5,    5,    5,
     5,    5,    5,    4,    4,    4,    4,    4,
     4,    4,    4,    3,    3,    3,    3,    3,
     3,    3,    3,    3,    3,    3,    2,    2,
     2,    2,    2,    2,    2,    2,    2,    2,
     2,    2,    2,    2,    2,    2,    1,    1
]);

function makeRng(seed) {
  return { state: seed >>> 0 };
}

function rngNext(r) {
  var x = r.state >>> 0;
  x = (x ^ ((x << 13) >>> 0)) >>> 0;
  x = (x ^ (x >>> 17)) >>> 0;
  x = (x ^ ((x << 5) >>> 0)) >>> 0;
  r.state = x;
  return x;
}

function clamp32(x, lo, hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x | 0;
}

/* Pure bitwise 32-bit unsigned integer division (zero float ops) */
function udiv32(n, d) {
  n = n >>> 0;
  d = d >>> 0;
  if (d === 0) return 0;
  var q = 0;
  var r = 0;
  for (var i = 31; i >= 0; i--) {
    r = ((r << 1) | ((n >>> i) & 1)) >>> 0;
    if (r >= d) {
      r = (r - d) >>> 0;
      q = (q | (1 << i)) >>> 0;
    }
  }
  return q >>> 0;
}

function urem32(n, d) {
  var q = udiv32(n, d);
  return ((n >>> 0) - (Math.imul(q, d) >>> 0)) >>> 0;
}

/* Pure bitwise 32-bit signed truncating integer division (matches C11 num/den) */
function idiv32(num, den) {
  num = num | 0;
  den = den | 0;
  if (den === 0) return 0;
  var neg = ((num < 0) !== (den < 0));
  var an = (num < 0 ? (-num) : num) >>> 0;
  var ad = (den < 0 ? (-den) : den) >>> 0;
  var q = udiv32(an, ad) | 0;
  return neg ? ((-q) | 0) : q;
}

/* Pure bitwise integer square root (matches C11 vld_isqrt32) */
function isqrt32(n) {
  var op = n >>> 0;
  var res = 0;
  var one = (1 << 30) >>> 0;
  while (one > op) one = one >>> 2;
  while (one !== 0) {
    if (op >= ((res + one) >>> 0)) {
      op = (op - ((res + one) >>> 0)) >>> 0;
      res = ((res >>> 1) + one) >>> 0;
    } else {
      res = res >>> 1;
    }
    one = one >>> 2;
  }
  return res | 0;
}

/* 5-trit/byte LUT: 256 * 5 Int8Array */
var TRIT5_LUT = new Int8Array(256 * 5);
(function initLut() {
  for (var b = 0; b < 256; b++) {
    var v = (b < 243) ? b : 0;
    for (var j = 0; j < 5; j++) {
      var rem = urem32(v, 3);
      v = udiv32(v, 3);
      TRIT5_LUT[b * 5 + j] = (rem - 1) | 0;
    }
  }
})();

function trit5Bytes(k) {
  return udiv32(k + 4, 5) | 0;
}

function allocQ4(rows, cols, rng) {
  var nbytes = Math.imul(rows, cols >> 1);
  var ngroups = Math.imul(rows, cols >> 5);
  var packed = new Uint8Array(nbytes);
  var scales = new Int16Array(ngroups);
  for (var i = 0; i < nbytes; i++) {
    packed[i] = rngNext(rng) & 255;
  }
  for (var g = 0; g < ngroups; g++) {
    var s = ((rngNext(rng) & 31) - 16) | 0;
    if (s === 0) s = 1;
    scales[g] = s;
  }
  return { rows: rows, cols: cols, packed: packed, scales: scales };
}

function allocTrit5(rows, cols, rng) {
  var stride = trit5Bytes(cols);
  var nbytes = Math.imul(rows, stride);
  var packed = new Uint8Array(nbytes);
  for (var i = 0; i < nbytes; i++) {
    packed[i] = urem32(rngNext(rng), 243);
  }
  return { rows: rows, cols: cols, stride: stride, packed: packed };
}

function initModel(seed) {
  var rng = makeRng(seed);
  var layers = [];
  for (var l = 0; l < EG2_N_ACTIVE; l++) {
    layers.push({
      wq: allocQ4(EG2_D_MODEL, EG2_D_MODEL, rng),
      wk: allocQ4(EG2_N_KV_HEADS * EG2_HEAD_DIM, EG2_D_MODEL, rng),
      wv: allocQ4(EG2_N_KV_HEADS * EG2_HEAD_DIM, EG2_D_MODEL, rng),
      wo: allocQ4(EG2_D_MODEL, EG2_D_MODEL, rng),
      wgate: allocTrit5(EG2_D_FF, EG2_D_MODEL, rng),
      wup: allocTrit5(EG2_D_FF, EG2_D_MODEL, rng),
      wdown: allocTrit5(EG2_D_MODEL, EG2_D_FF, rng)
    });
  }
  var jumps = [];
  for (var j = 0; j < EG2_N_KOOPMAN; j++) {
    jumps.push({
      v_proj: allocQ4(EG2_KOOPMAN_RANK, EG2_D_MODEL, rng),
      u_proj: allocQ4(EG2_D_MODEL, EG2_KOOPMAN_RANK, rng)
    });
  }
  var proj_dplus = allocQ4(EG2_D_OUT, EG2_D_MODEL, rng);
  return { layers: layers, jumps: jumps, proj_dplus: proj_dplus };
}

function generateInputs(nTokens, seed) {
  var rng = makeRng(seed);
  var arr = new Int32Array(Math.imul(nTokens, EG2_D_MODEL));
  for (var i = 0; i < arr.length; i++) {
    arr[i] = ((rngNext(rng) & 1023) - 512) | 0;
  }
  return arr;
}

function kernelFwht256(x, offset) {
  for (var len = 1; len < 256; len <<= 1) {
    var step = len << 1;
    for (var i = 0; i < 256; i += step) {
      for (var j = 0; j < len; j++) {
        var idxA = offset + i + j;
        var idxB = idxA + len;
        var a = x[idxA] | 0;
        var b = x[idxB] | 0;
        x[idxA] = (a + b) | 0;
        x[idxB] = (a - b) | 0;
      }
    }
  }
  for (var k = 0; k < 256; k++) {
    x[offset + k] = clamp32(x[offset + k] >> 4, -4096, 4096);
  }
}

function kernelTrit5Gemv(w, x, xOff, y, yOff, shift) {
  var rows = w.rows;
  var cols = w.cols;
  var stride = w.stride;
  var packed = w.packed;
  var lut = TRIT5_LUT;
  for (var r = 0; r < rows; r++) {
    var rowBase = Math.imul(r, stride);
    var acc = 0;
    var k = 0;
    for (var b = 0; b < stride; b++) {
      var lutBase = Math.imul(packed[rowBase + b], 5);
      for (var t = 0; t < 5 && k < cols; t++, k++) {
        var trit = lut[lutBase + t] | 0;
        var isNz = (-(trit & 1)) | 0;
        var mask = trit >> 31;
        var xv = x[xOff + k] | 0;
        acc = (acc + ((((xv & isNz) ^ mask) - mask) | 0)) | 0;
      }
    }
    y[yOff + r] = clamp32(acc >> shift, -4096, 4096);
  }
}

function kernelQ4G32Gemv(w, x, xOff, y, yOff, shift) {
  var rows = w.rows;
  var cols = w.cols;
  var ngroups = cols >> 5;
  var rowBytes = cols >> 1;
  var packed = w.packed;
  var scales = w.scales;
  for (var r = 0; r < rows; r++) {
    var rp = Math.imul(r, rowBytes);
    var sp = Math.imul(r, ngroups);
    var acc = 0;
    for (var g = 0; g < ngroups; g++) {
      var gp = rp + (g << 4);
      var xg = xOff + (g << 5);
      var gsum = 0;
      for (var i = 0; i < 16; i++) {
        var byteVal = packed[gp + i];
        var w0 = ((byteVal & 15) - 8) | 0;
        var w1 = ((byteVal >> 4) - 8) | 0;
        gsum = (gsum + Math.imul(w0, x[xg + (i << 1)]) + Math.imul(w1, x[xg + (i << 1) + 1])) | 0;
      }
      acc = (acc + (Math.imul(gsum, scales[sp + g]) >> 4)) | 0;
    }
    y[yOff + r] = clamp32(acc >> shift, -4096, 4096);
  }
}

function canonicalOnlineSoftmaxAttn(Q, K, V, Out) {
  var scores = new Int32Array(EG2_SEQ_LEN);
  var w = new Int32Array(EG2_SEQ_LEN);
  for (var t = 0; t < EG2_SEQ_LEN; t++) {
    for (var h = 0; h < EG2_N_HEADS; h++) {
      var qBase = Math.imul(t, EG2_D_MODEL) + Math.imul(h, EG2_HEAD_DIM);
      var maxS = -2147483647;
      for (var s = 0; s <= t; s++) {
        var kBase = Math.imul(s, EG2_HEAD_DIM);
        var dot = 0;
        for (var d = 0; d < EG2_HEAD_DIM; d++) {
          dot = (dot + Math.imul(Q[qBase + d], K[kBase + d])) | 0;
        }
        var sc = dot >> 11;
        scores[s] = sc;
        if (sc > maxS) maxS = sc;
      }
      for (var s2 = 0; s2 < EG2_SEQ_LEN; s2++) w[s2] = 0;
      for (var s3 = 0; s3 <= t; s3++) {
        var diff = (maxS - scores[s3]) | 0;
        if (diff < 0) diff = 0;
        if (diff > 255) diff = 255;
        w[s3] = VLD_EXP_LUT_Q12[diff];
      }
      var denom = (((w[0] + w[1]) | 0) + ((w[2] + w[3]) | 0) + (((w[4] + w[5]) | 0) + ((w[6] + w[7]) | 0))) | 0;
      if (denom <= 0) denom = 1;
      var oBase = Math.imul(t, EG2_D_MODEL) + Math.imul(h, EG2_HEAD_DIM);
      for (var d2 = 0; d2 < EG2_HEAD_DIM; d2++) {
        var v0 = (Math.imul(w[0], V[0 * EG2_HEAD_DIM + d2]) + Math.imul(w[1], V[1 * EG2_HEAD_DIM + d2])) | 0;
        var v1 = (Math.imul(w[2], V[2 * EG2_HEAD_DIM + d2]) + Math.imul(w[3], V[3 * EG2_HEAD_DIM + d2])) | 0;
        var v2 = (Math.imul(w[4], V[4 * EG2_HEAD_DIM + d2]) + Math.imul(w[5], V[5 * EG2_HEAD_DIM + d2])) | 0;
        var v3 = (Math.imul(w[6], V[6 * EG2_HEAD_DIM + d2]) + Math.imul(w[7], V[7 * EG2_HEAD_DIM + d2])) | 0;
        var num = (((v0 + v1) | 0) + ((v2 + v3) | 0)) | 0;
        Out[oBase + d2] = clamp32(idiv32(num, denom), -4096, 4096);
      }
    }
  }
}

function theoremDPlusNormQ15(vec, offset, len) {
  var sumSq = 0;
  for (var i = 0; i < len; i++) {
    var v = clamp32(vec[offset + i], -1024, 1024);
    vec[offset + i] = v;
    sumSq = (sumSq + (Math.imul(v, v) >>> 0)) >>> 0;
  }
  var norm = isqrt32(sumSq);
  if (norm <= 0) norm = 1;
  for (var j = 0; j < len; j++) {
    vec[offset + j] = idiv32(Math.imul(vec[offset + j], 32768), norm);
  }
}

function runEg2Sequence(m, inSeq, outSeq) {
  var h = new Int32Array(inSeq);
  var xFwht = new Int32Array(EG2_SEQ_LEN * EG2_D_MODEL);
  var Q = new Int32Array(EG2_SEQ_LEN * EG2_D_MODEL);
  var K = new Int32Array(EG2_SEQ_LEN * EG2_HEAD_DIM);
  var V = new Int32Array(EG2_SEQ_LEN * EG2_HEAD_DIM);
  var attnOut = new Int32Array(EG2_SEQ_LEN * EG2_D_MODEL);
  var tmpD = new Int32Array(EG2_D_MODEL);
  var ffnGate = new Int32Array(EG2_D_FF);
  var ffnUp = new Int32Array(EG2_D_FF);
  var ffnMid = new Int32Array(EG2_D_FF);
  var kZ = new Int32Array(EG2_KOOPMAN_RANK);

  for (var l = 0; l < EG2_N_ACTIVE; l++) {
    var L = m.layers[l];
    for (var t = 0; t < EG2_SEQ_LEN; t++) {
      var off = Math.imul(t, EG2_D_MODEL);
      for (var c = 0; c < EG2_D_MODEL; c++) xFwht[off + c] = h[off + c];
      kernelFwht256(xFwht, off);
      kernelFwht256(xFwht, off + 256);

      kernelQ4G32Gemv(L.wq, xFwht, off, Q, off, 8);
      kernelQ4G32Gemv(L.wk, xFwht, off, K, Math.imul(t, EG2_HEAD_DIM), 8);
      kernelQ4G32Gemv(L.wv, xFwht, off, V, Math.imul(t, EG2_HEAD_DIM), 8);
    }

    canonicalOnlineSoftmaxAttn(Q, K, V, attnOut);

    for (var t2 = 0; t2 < EG2_SEQ_LEN; t2++) {
      var off2 = Math.imul(t2, EG2_D_MODEL);
      kernelQ4G32Gemv(L.wo, attnOut, off2, tmpD, 0, 8);
      for (var i = 0; i < EG2_D_MODEL; i++) {
        h[off2 + i] = clamp32((h[off2 + i] + tmpD[i]) | 0, -4096, 4096);
      }

      for (var c2 = 0; c2 < EG2_D_MODEL; c2++) xFwht[off2 + c2] = h[off2 + c2];
      kernelFwht256(xFwht, off2);
      kernelFwht256(xFwht, off2 + 256);

      kernelTrit5Gemv(L.wgate, xFwht, off2, ffnGate, 0, 6);
      kernelTrit5Gemv(L.wup, xFwht, off2, ffnUp, 0, 6);
      for (var f = 0; f < EG2_D_FF; f++) {
        if (ffnGate[f] > 0) {
          var prod = Math.imul(ffnGate[f], ffnUp[f]) >> 12;
          ffnMid[f] = clamp32(prod, -4096, 4096);
        } else {
          ffnMid[f] = 0;
        }
      }
      kernelTrit5Gemv(L.wdown, ffnMid, 0, tmpD, 0, 7);
      for (var i2 = 0; i2 < EG2_D_MODEL; i2++) {
        h[off2 + i2] = clamp32((h[off2 + i2] + tmpD[i2]) | 0, -4096, 4096);
      }
    }

    if (l === 0 || l === 2 || l === 4) {
      var jIdx = l >> 1;
      var J = m.jumps[jIdx];
      for (var t3 = 0; t3 < EG2_SEQ_LEN; t3++) {
        var off3 = Math.imul(t3, EG2_D_MODEL);
        kernelQ4G32Gemv(J.v_proj, h, off3, kZ, 0, 8);
        kernelQ4G32Gemv(J.u_proj, kZ, 0, tmpD, 0, 8);
        for (var i3 = 0; i3 < EG2_D_MODEL; i3++) {
          h[off3 + i3] = clamp32((h[off3 + i3] + tmpD[i3]) | 0, -4096, 4096);
        }
      }
    }
  }

  for (var t4 = 0; t4 < EG2_SEQ_LEN; t4++) {
    var oOff = Math.imul(t4, EG2_D_OUT);
    kernelQ4G32Gemv(m.proj_dplus, h, Math.imul(t4, EG2_D_MODEL), outSeq, oOff, 8);
    theoremDPlusNormQ15(outSeq, oOff, EG2_D_OUT);
  }
}

function sha256Int32(arr) {
  var buf = Buffer.allocUnsafe(arr.length * 4);
  for (var i = 0; i < arr.length; i++) {
    buf.writeInt32LE(arr[i] | 0, i * 4);
  }
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function runCoreJs() {
  var rng = makeRng(0xCAFEBABE);
  var x = new Int32Array(256);
  var y = new Int32Array(64);
  for (var i = 0; i < 256; i++) {
    x[i] = ((rngNext(rng) & 1023) - 512) | 0;
  }
  var w = allocTrit5(64, 256, rng);
  kernelFwht256(x, 0);
  kernelTrit5Gemv(w, x, 0, y, 0, 4);
  return sha256Int32(y);
}

function runCoreWasm(wasmPath) {
  var wasmBytes = fs.readFileSync(wasmPath);
  var mod = new WebAssembly.Module(wasmBytes);
  var inst = new WebAssembly.Instance(mod, {});
  var exportsObj = inst.exports;
  var memBuf = exportsObj.memory.buffer;

  var rng = makeRng(0xCAFEBABE);
  var xPtr = 0;       /* 256 * 4 = 1024 bytes */
  var yPtr = 1024;    /* 64 * 4 = 256 bytes */
  var wPtr = 2048;    /* 64 * 52 = 3328 bytes */

  var xView = new Int32Array(memBuf, xPtr, 256);
  var yView = new Int32Array(memBuf, yPtr, 64);
  var wView = new Uint8Array(memBuf, wPtr, 64 * 52);

  var xInit = new Int32Array(256);
  for (var i = 0; i < 256; i++) {
    xInit[i] = ((rngNext(rng) & 1023) - 512) | 0;
    xView[i] = xInit[i];
  }
  for (var j = 0; j < 64 * 52; j++) {
    wView[j] = urem32(rngNext(rng), 243);
  }

  exportsObj.fwht256(xPtr);
  exportsObj.trit5_gemv(wPtr, xPtr, yPtr, 64, 256, 52, 4);
  var wasmSha = sha256Int32(yView);

  /* Benchmark core WASM kernel (1000 iterations) */
  var iters = 1000;
  var t0 = process.hrtime();
  for (var it = 0; it < iters; it++) {
    xView.set(xInit);
    exportsObj.fwht256(xPtr);
    exportsObj.trit5_gemv(wPtr, xPtr, yPtr, 64, 256, 52, 4);
  }
  var dt = process.hrtime(t0);
  var elapsedNs = dt[0] * 1000000000 + dt[1];
  /* Core ops per iter: FWHT-256 (256*8=2048) + 64*256 (16384) = 18432 ops */
  var coreOps = iters * 18432;
  return {
    wasm_core_sha256: wasmSha,
    wasm_iters: iters,
    wasm_total_ops: coreOps,
    wasm_elapsed_ns: elapsedNs,
    wasm_bytes: wasmBytes.length
  };
}

function main() {
  var nIters = process.argv.length > 2 ? (parseInt(process.argv[2], 10) | 0) : 2;
  if (nIters < 1) nIters = 1;

  var model = initModel(0x20261213);
  var inSeq = generateInputs(EG2_SEQ_LEN, 0x1337C0DE);
  var outSeq = new Int32Array(EG2_SEQ_LEN * EG2_D_OUT);

  var coreSha = runCoreJs();

  /* Warmup + parity */
  runEg2Sequence(model, inSeq, outSeq);
  var fullSha = sha256Int32(outSeq);

  var t0 = process.hrtime();
  for (var it = 0; it < nIters; it++) {
    runEg2Sequence(model, inSeq, outSeq);
  }
  var dt = process.hrtime(t0);
  var elapsedNs = dt[0] * 1000000000 + dt[1];
  var totalTokens = nIters * EG2_SEQ_LEN;
  var totalOps = totalTokens * EG2_OPS_PER_TOKEN;

  var wasmInfo = null;
  var wasmPath = '/tmp/vld_wave2_fast/vld_core_fwht_ternary.wasm';
  if (fs.existsSync(wasmPath)) {
    wasmInfo = runCoreWasm(wasmPath);
  }

  console.log(JSON.stringify({
    kernel: 'Kernel_D_NodeJS_V8_Int32Array_ES2019',
    iters: nIters,
    total_tokens: totalTokens,
    total_ops: totalOps,
    elapsed_ns: elapsedNs,
    full_sha256: fullSha,
    core_sha256: coreSha,
    sample_out: [outSeq[0], outSeq[1], outSeq[2], outSeq[3]],
    wasm_kernel_e: wasmInfo
  }));
}

main();
