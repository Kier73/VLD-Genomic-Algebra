/**
 * EG2_vDNA_Ribosome.gs — Zero-Float Int32Array Q16.16 + Base-4 vDNA Host Ribosome
 * Strict Google Apps Script V8 compliant (ES2019 safe):
 *   - ZERO Float32Array / Float64Array anywhere in the file
 *   - ZERO floating-point arithmetic or Math.sqrt/tanh/sin/cos/exp/log
 *   - ZERO BigInt suffixes, ZERO optional chaining (?.), ZERO nullish coalescing (??)
 *   - Single pre-allocated 32 MiB ArrayBuffer scratchpad (M_V8(t) <= 32 MiB)
 *   - Bit-exact cross-substrate parity with Python / C11 / WASM / RTL
 */

var VDNA_RIBOSOME_CONFIG = {
  SCHEMA: 'vld.eg2.vdna-ribosome/2.0-zero-float',
  SCRATCHPAD_BYTES: 33554432,       // 32 MiB exact (32 * 1024 * 1024)
  OFF_VDNA_STRAND: 0,               // 64 KiB reserved for decoded Base-4 vDNA genotype
  LEN_VDNA_STRAND: 65536,
  OFF_LAYER_SHARD: 65536,           // 8 MiB reserved for active .eg2t v2 layer shard
  LEN_LAYER_SHARD: 8388608,
  OFF_VOCAB_SHARD: 8454144,         // 16 MiB reserved for HTTP 206 paged .eg2v vocab window
  LEN_VOCAB_SHARD: 16777216,
  OFF_WORK_INT32: 25231360,         // ~7.93 MiB reserved for Q16.16 Int32Array activations
  LEN_WORK_INT32: 8323072,
  GAS_BUDGET_MS: 330000,            // 5m30s soft budget before 6-min GAS hard kill
  Q16_ONE: 65536,                   // 1 << 16
  Q16_HALF: 32768,                  // 1 << 15
  Q16_SHIFT: 16,
  D_MODEL: 128,
  D_FF: 256,
  NUM_LAYERS: 24,
  VOCAB_BUCKETS: 64,
  TOKENS_PER_BUCKET: 4096,
  PACKED_COLS_128: 26,              // ceil(128 / 5)
  PACKED_COLS_256: 52,              // ceil(256 / 5)
  ORF_START: 'ATGACGGT',            // 8-base canonical start motif (2 bytes)
  ORF_STOP: 'TAATAGGA',             // 8-base canonical stop motif (2 bytes)
  DEFAULT_KOOPMAN_THRESH_Q16: 22938,// ~0.35 in Q16.16
  DEFAULT_THEOREM_D_RADIUS_Q16: 65536,
  DEFAULT_THEOREM_D_SHRINK_Q16: 1024,
  DEFAULT_SHEAF_H1_THRESH_Q16: 4096 // 0.25^2 = 0.0625 in Q16.16
};

// Single static 32 MiB scratchpad to guarantee zero V8 TypedArray GC churn
var VDNA_SCRATCHPAD_BUF_ = null;
var VDNA_SCRATCHPAD_ALLOC_COUNT_ = 0;

function vdnaGetScratchpad_() {
  if (!VDNA_SCRATCHPAD_BUF_) {
    VDNA_SCRATCHPAD_BUF_ = new ArrayBuffer(VDNA_RIBOSOME_CONFIG.SCRATCHPAD_BYTES);
    VDNA_SCRATCHPAD_ALLOC_COUNT_ = (VDNA_SCRATCHPAD_ALLOC_COUNT_ + 1) | 0;
  }
  return VDNA_SCRATCHPAD_BUF_;
}

function vdnaGetScratchpadStats() {
  return {
    allocated: !!VDNA_SCRATCHPAD_BUF_,
    bytes: VDNA_SCRATCHPAD_BUF_ ? VDNA_SCRATCHPAD_BUF_.byteLength : 0,
    ceiling_bytes: VDNA_RIBOSOME_CONFIG.SCRATCHPAD_BYTES,
    alloc_count: VDNA_SCRATCHPAD_ALLOC_COUNT_
  };
}

// =============================================================================
// 1. Precomputed 243-State Base-3 LUT (5 trits/byte) — Pure Integer
// =============================================================================

var VDNA_TRIT_LUT_ = (function () {
  var lut = new Int8Array(1215); // 243 * 5
  var b, rem, off, q;
  for (b = 0; b < 243; b++) {
    rem = b;
    off = Math.imul(b, 5);
    q = vdnaUdiv3_(rem); lut[off]     = (rem - Math.imul(q, 3)) - 1; rem = q;
    q = vdnaUdiv3_(rem); lut[off + 1] = (rem - Math.imul(q, 3)) - 1; rem = q;
    q = vdnaUdiv3_(rem); lut[off + 2] = (rem - Math.imul(q, 3)) - 1; rem = q;
    q = vdnaUdiv3_(rem); lut[off + 3] = (rem - Math.imul(q, 3)) - 1; rem = q;
    q = vdnaUdiv3_(rem); lut[off + 4] = (rem - Math.imul(q, 3)) - 1;
  }
  return lut;
})();

function vdnaUdiv3_(n) {
  // Exact unsigned integer division by 3 for 0 <= n < 65536 using multiply-shift
  return (Math.imul(n, 43691) >>> 17);
}

// =============================================================================
// 2. Pure-Integer Arithmetic Primitives (Zero Float, Zero BigInt)
// =============================================================================

function vdnaUdiv32(num, den) {
  num = num >>> 0;
  den = den >>> 0;
  if (den === 0) return 0;
  var q = 0;
  var r = 0;
  var i;
  for (i = 31; i >= 0; i--) {
    r = ((r << 1) | ((num >>> i) & 1)) >>> 0;
    if (r >= den) {
      r = (r - den) >>> 0;
      q = (q | (1 << i)) >>> 0;
    }
  }
  return q >>> 0;
}

function vdnaCeilDiv5(n) {
  n = n | 0;
  if (n <= 0) return 0;
  return vdnaUdiv32((n + 4) >>> 0, 5) | 0;
}

function vdnaSatAdd32(a, b) {
  a = a | 0;
  b = b | 0;
  var s = (a + b) | 0;
  if (a > 0 && b > 0 && s < 0) return 2147483647;
  if (a < 0 && b < 0 && s >= 0) return -2147483647;
  return s;
}

function vdnaSatSub32(a, b) {
  a = a | 0;
  b = b | 0;
  var d = (a - b) | 0;
  if (a > 0 && b < 0 && d < 0) return 2147483647;
  if (a < 0 && b > 0 && d >= 0) return -2147483647;
  return d;
}

/**
 * Exact Q16.16 signed fixed-point multiply: trunc_toward_zero((a * b) / 65536)
 * Uses 16-bit limb decomposition with Math.imul -> zero float, zero BigInt, bit-exact.
 */
function vdnaQ16Mul(a, b) {
  a = a | 0;
  b = b | 0;
  if (a === 0 || b === 0) return 0;
  var neg = ((a < 0) !== (b < 0));
  var ua = (a < 0) ? ((a === -2147483648) ? 2147483647 : ((-a) | 0)) : a;
  var ub = (b < 0) ? ((b === -2147483648) ? 2147483647 : ((-b) | 0)) : b;
  var ah = ua >>> 16;
  var al = ua & 0xFFFF;
  var bh = ub >>> 16;
  var bl = ub & 0xFFFF;

  var p0 = Math.imul(al, bl) >>> 0;
  var p1 = Math.imul(ah, bl) >>> 0;
  var p2 = Math.imul(al, bh) >>> 0;
  var p3 = Math.imul(ah, bh) >>> 0;

  if (p3 >= 0x8000) {
    return neg ? -2147483647 : 2147483647;
  }
  var s = (p3 << 16) >>> 0;
  var carry = 0;
  var t = (s + p1) >>> 0;
  if (t < s) carry++;
  s = t;
  t = (s + p2) >>> 0;
  if (t < s) carry++;
  s = t;
  var p0h = p0 >>> 16;
  t = (s + p0h) >>> 0;
  if (t < s) carry++;
  s = t;
  if (carry > 0 || s > 0x7FFFFFFF) {
    return neg ? -2147483647 : 2147483647;
  }
  return neg ? ((-s) | 0) : (s | 0);
}

/**
 * Exact Q16.16 signed fixed-point division: trunc_toward_zero((a << 16) / b)
 * Uses 48-bit restoring binary division -> zero float, zero BigInt.
 */
function vdnaQ16Div(a, b) {
  a = a | 0;
  b = b | 0;
  if (b === 0) return (a < 0) ? -2147483647 : 2147483647;
  if (a === 0) return 0;
  var neg = ((a < 0) !== (b < 0));
  var ua = (a < 0) ? ((a === -2147483648) ? 2147483647 : ((-a) | 0)) : a;
  var ub = (b < 0) ? ((b === -2147483648) ? 2147483647 : ((-b) | 0)) : b;

  var qHi = 0;
  var qLo = 0;
  var rHi = 0;
  var rLo = 0;
  var i, bit;
  for (i = 47; i >= 0; i--) {
    bit = (i >= 16) ? ((ua >>> (i - 16)) & 1) : 0;
    rHi = ((rHi << 1) | (rLo >>> 31)) >>> 0;
    rLo = ((rLo << 1) | bit) >>> 0;
    if (rHi > 0 || rLo >= ub) {
      if (rLo < ub) {
        rHi = (rHi - 1) >>> 0;
      }
      rLo = (rLo - ub) >>> 0;
      if (i >= 32) {
        qHi = (qHi | (1 << (i - 32))) >>> 0;
      } else {
        qLo = (qLo | (1 << i)) >>> 0;
      }
    }
  }
  if (qHi > 0 || qLo > 0x7FFFFFFF) {
    return neg ? -2147483647 : 2147483647;
  }
  return neg ? ((-qLo) | 0) : (qLo | 0);
}

/**
 * Exact Q16.16 integer square root: floor(sqrt(x * 65536)) for x >= 0.
 * Uses 24-iteration binary search with exact 48-bit limb compare -> zero Math.sqrt.
 */
function vdnaQ16Sqrt(x) {
  x = x | 0;
  if (x <= 0) return 0;
  var lo = 0;
  var hi = 11863283; // floor(sqrt(0x7FFFFFFF * 65536))
  var ans = 0;
  var mid, rh, rl, p0, p1, p2, top32, low16;
  while (lo <= hi) {
    mid = (lo + hi) >>> 1;
    rh = mid >>> 16;
    rl = mid & 0xFFFF;
    p0 = Math.imul(rl, rl) >>> 0;
    p1 = Math.imul(rh, rl) >>> 0;
    p2 = Math.imul(rh, rh) >>> 0;
    top32 = (((p2 << 16) >>> 0) + ((p1 << 1) >>> 0) + (p0 >>> 16)) >>> 0;
    low16 = p0 & 0xFFFF;
    if (top32 < (x >>> 0) || (top32 === (x >>> 0) && low16 === 0)) {
      ans = mid;
      lo = (mid + 1) | 0;
    } else {
      hi = (mid - 1) | 0;
    }
  }
  return ans | 0;
}

// =============================================================================
// 3. Pure-Integer SHA-256 (Zero Float Bit-Length Computation)
// =============================================================================

var VDNA_SHA256_K_ = new Int32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]);

var VDNA_HEX_DIGITS_ = '0123456789abcdef';

function vdnaU32ToHex_(v) {
  var u = v >>> 0;
  var out = '';
  var sh;
  for (sh = 28; sh >= 0; sh -= 4) {
    out += VDNA_HEX_DIGITS_.charAt((u >>> sh) & 15);
  }
  return out;
}

function vdnaSha256BytesHex(u8) {
  var K = VDNA_SHA256_K_;
  var H0 = 0x6a09e667 | 0, H1 = 0xbb67ae85 | 0, H2 = 0x3c6ef372 | 0, H3 = 0xa54ff53a | 0;
  var H4 = 0x510e527f | 0, H5 = 0x9b05688c | 0, H6 = 0x1f83d9ab | 0, H7 = 0x5be0cd19 | 0;

  var len = u8.length >>> 0;
  var bitLenHi = (len >>> 29) >>> 0;
  var bitLenLo = (len << 3) >>> 0;
  var padLen = ((len + 9 + 63) & (~63)) >>> 0;
  var msg = new Uint8Array(padLen);
  msg.set(u8, 0);
  msg[len] = 0x80;
  msg[padLen - 8] = (bitLenHi >>> 24) & 255;
  msg[padLen - 7] = (bitLenHi >>> 16) & 255;
  msg[padLen - 6] = (bitLenHi >>> 8) & 255;
  msg[padLen - 5] = bitLenHi & 255;
  msg[padLen - 4] = (bitLenLo >>> 24) & 255;
  msg[padLen - 3] = (bitLenLo >>> 16) & 255;
  msg[padLen - 2] = (bitLenLo >>> 8) & 255;
  msg[padLen - 1] = bitLenLo & 255;

  var W = new Int32Array(64);
  var off, i, a, b, c, d, e, f, g, h, s0, s1, S0, S1, ch, maj, temp1, temp2;
  for (off = 0; off < padLen; off += 64) {
    for (i = 0; i < 16; i++) {
      W[i] = (msg[off + (i << 2)] << 24) |
             (msg[off + (i << 2) + 1] << 16) |
             (msg[off + (i << 2) + 2] << 8) |
             (msg[off + (i << 2) + 3]);
    }
    for (i = 16; i < 64; i++) {
      s0 = ((W[i - 15] >>> 7) | (W[i - 15] << 25)) ^
           ((W[i - 15] >>> 18) | (W[i - 15] << 14)) ^
           (W[i - 15] >>> 3);
      s1 = ((W[i - 2] >>> 17) | (W[i - 2] << 15)) ^
           ((W[i - 2] >>> 19) | (W[i - 2] << 13)) ^
           (W[i - 2] >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
    }
    a = H0; b = H1; c = H2; d = H3;
    e = H4; f = H5; g = H6; h = H7;
    for (i = 0; i < 64; i++) {
      S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      ch = (e & f) ^ ((~e) & g);
      temp1 = (h + S1 + ch + K[i] + W[i]) | 0;
      S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      maj = (a & b) ^ (a & c) ^ (b & c);
      temp2 = (S0 + maj) | 0;
      h = g; g = f; f = e; e = (d + temp1) | 0;
      d = c; c = b; b = a; a = (temp1 + temp2) | 0;
    }
    H0 = (H0 + a) | 0; H1 = (H1 + b) | 0; H2 = (H2 + c) | 0; H3 = (H3 + d) | 0;
    H4 = (H4 + e) | 0; H5 = (H5 + f) | 0; H6 = (H6 + g) | 0; H7 = (H7 + h) | 0;
  }
  return vdnaU32ToHex_(H0) + vdnaU32ToHex_(H1) + vdnaU32ToHex_(H2) + vdnaU32ToHex_(H3) +
         vdnaU32ToHex_(H4) + vdnaU32ToHex_(H5) + vdnaU32ToHex_(H6) + vdnaU32ToHex_(H7);
}

function vdnaSha256StringHex(str) {
  var s = String(str || '');
  var bytes = [];
  var i, c;
  for (i = 0; i < s.length; i++) {
    c = s.charCodeAt(i);
    if (c < 128) {
      bytes.push(c);
    } else if (c < 2048) {
      bytes.push((c >> 6) | 192);
      bytes.push((c & 63) | 128);
    } else {
      bytes.push((c >> 12) | 224);
      bytes.push(((c >> 6) & 63) | 128);
      bytes.push((c & 63) | 128);
    }
  }
  return vdnaSha256BytesHex(new Uint8Array(bytes));
}

function vdnaSha256Int32ArrayHex(i32Arr) {
  var n = i32Arr.length;
  var bytes = new Uint8Array(n << 2);
  var i, v;
  for (i = 0; i < n; i++) {
    v = i32Arr[i] | 0;
    bytes[(i << 2)]     = v & 255;
    bytes[(i << 2) + 1] = (v >>> 8) & 255;
    bytes[(i << 2) + 2] = (v >>> 16) & 255;
    bytes[(i << 2) + 3] = (v >>> 24) & 255;
  }
  return vdnaSha256BytesHex(bytes);
}

function vdnaFnv1a32_(u8, start, len) {
  var h = 2166136261 | 0;
  var i;
  for (i = 0; i < len; i++) {
    h = (h ^ u8[start + i]) | 0;
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// =============================================================================
// 4. Base-4 vDNA Genotype Strand Codec (ORF_START .. ORF_STOP) in Scratchpad
// =============================================================================

var VDNA_BASE_ALPHABET_ = 'ACGT';

function vdnaBaseToDibit_(chCode) {
  if (chCode === 65 || chCode === 97) return 0;  // A/a
  if (chCode === 67 || chCode === 99) return 1;  // C/c
  if (chCode === 71 || chCode === 103) return 2; // G/g
  if (chCode === 84 || chCode === 116) return 3; // T/t
  return -1;
}

function vdnaBytesToBase4(u8) {
  var out = [];
  var i, b;
  for (i = 0; i < u8.length; i++) {
    b = u8[i];
    out.push(
      VDNA_BASE_ALPHABET_.charAt((b >>> 6) & 3) +
      VDNA_BASE_ALPHABET_.charAt((b >>> 4) & 3) +
      VDNA_BASE_ALPHABET_.charAt((b >>> 2) & 3) +
      VDNA_BASE_ALPHABET_.charAt(b & 3)
    );
  }
  return out.join('');
}

function vdnaWriteU16LE_(u8, off, v) {
  u8[off] = v & 255;
  u8[off + 1] = (v >>> 8) & 255;
}

function vdnaWriteI32LE_(u8, off, v) {
  u8[off]     = v & 255;
  u8[off + 1] = (v >>> 8) & 255;
  u8[off + 2] = (v >>> 16) & 255;
  u8[off + 3] = (v >>> 24) & 255;
}

function vdnaReadU16LE_(u8, off) {
  return (u8[off] | (u8[off + 1] << 8)) >>> 0;
}

function vdnaReadI32LE_(u8, off) {
  return (u8[off] | (u8[off + 1] << 8) | (u8[off + 2] << 16) | (u8[off + 3] << 24)) | 0;
}

/**
 * Encode a structured vDNA Genotype into a Base-4 strand framed by ORF_START..ORF_STOP.
 */
function vdnaEncodeGenotypeStrand(spec) {
  var deltas = spec.deltas || [];
  var payloadLen = 26 + (deltas.length << 2);
  var raw = new Uint8Array(payloadLen + 4);
  raw[0] = (spec.version || 1) & 255;
  raw[1] = (spec.num_layers || VDNA_RIBOSOME_CONFIG.NUM_LAYERS) & 255;
  vdnaWriteU16LE_(raw, 2, spec.d_model || VDNA_RIBOSOME_CONFIG.D_MODEL);
  vdnaWriteI32LE_(raw, 4, spec.active_layer_mask | 0);
  vdnaWriteI32LE_(raw, 8, spec.koopman_thresh_q16 | 0);
  vdnaWriteI32LE_(raw, 12, spec.theorem_d_radius_q16 | 0);
  vdnaWriteI32LE_(raw, 16, spec.theorem_d_shrink_q16 | 0);
  vdnaWriteI32LE_(raw, 20, spec.sheaf_h1_thresh_q16 | 0);
  vdnaWriteU16LE_(raw, 24, deltas.length);

  var i, off, d;
  for (i = 0; i < deltas.length; i++) {
    d = deltas[i];
    off = 26 + (i << 2);
    raw[off] = d.layer_idx & 255;
    vdnaWriteU16LE_(raw, off + 1, d.byte_offset & 0xFFFF);
    raw[off + 3] = d.new_byte & 255;
  }
  var crc = vdnaFnv1a32_(raw, 0, payloadLen);
  vdnaWriteI32LE_(raw, payloadLen, crc | 0);

  return VDNA_RIBOSOME_CONFIG.ORF_START + vdnaBytesToBase4(raw) + VDNA_RIBOSOME_CONFIG.ORF_STOP;
}

/**
 * Parse a Base-4 vDNA Genotype strand (ORF_START..ORF_STOP) directly inside
 * the 32 MiB ArrayBuffer scratchpad (OFF_VDNA_STRAND).
 */
function vdnaParseGenotypeStrandIntoScratchpad(strand) {
  var s = String(strand || '').replace(/\s+/g, '');
  var startMarker = VDNA_RIBOSOME_CONFIG.ORF_START;
  var stopMarker = VDNA_RIBOSOME_CONFIG.ORF_STOP;
  var i0 = s.indexOf(startMarker);
  if (i0 === -1) {
    throw new Error('VDNA_MISSING_ORF_START');
  }
  var bodyStart = (i0 + startMarker.length) | 0;
  var i1 = s.indexOf(stopMarker, bodyStart);
  if (i1 === -1) {
    throw new Error('VDNA_MISSING_ORF_STOP');
  }
  var baseLen = (i1 - bodyStart) | 0;
  if (baseLen < 120 || (baseLen & 3) !== 0) {
    throw new Error('VDNA_INVALID_ORF_LENGTH:' + baseLen);
  }
  var byteLen = baseLen >>> 2;
  if (byteLen > VDNA_RIBOSOME_CONFIG.LEN_VDNA_STRAND) {
    throw new Error('VDNA_STRAND_EXCEEDS_SCRATCHPAD');
  }

  var buf = vdnaGetScratchpad_();
  var u8 = new Uint8Array(buf, VDNA_RIBOSOME_CONFIG.OFF_VDNA_STRAND, byteLen);
  var i, p, b0, b1, b2, b3;
  for (i = 0; i < byteLen; i++) {
    p = bodyStart + (i << 2);
    b0 = vdnaBaseToDibit_(s.charCodeAt(p));
    b1 = vdnaBaseToDibit_(s.charCodeAt(p + 1));
    b2 = vdnaBaseToDibit_(s.charCodeAt(p + 2));
    b3 = vdnaBaseToDibit_(s.charCodeAt(p + 3));
    if (b0 < 0 || b1 < 0 || b2 < 0 || b3 < 0) {
      throw new Error('VDNA_ILLEGAL_BASE_AT:' + p);
    }
    u8[i] = ((b0 << 6) | (b1 << 4) | (b2 << 2) | b3) & 255;
  }

  var payloadLen = (byteLen - 4) | 0;
  var expectedCrc = vdnaReadI32LE_(u8, payloadLen) >>> 0;
  var actualCrc = vdnaFnv1a32_(u8, 0, payloadLen);
  if (expectedCrc !== actualCrc) {
    throw new Error('VDNA_ORF_CHECKSUM_MISMATCH');
  }

  var version = u8[0];
  var numLayers = u8[1];
  var dModel = vdnaReadU16LE_(u8, 2);
  var activeMask = vdnaReadI32LE_(u8, 4);
  var koopmanThresh = vdnaReadI32LE_(u8, 8);
  var theoremDRadius = vdnaReadI32LE_(u8, 12);
  var theoremDShrink = vdnaReadI32LE_(u8, 16);
  var sheafH1Thresh = vdnaReadI32LE_(u8, 20);
  var deltaCount = vdnaReadU16LE_(u8, 24);

  if ((26 + (deltaCount << 2)) !== payloadLen) {
    throw new Error('VDNA_DELTA_COUNT_MISMATCH');
  }

  var activeLayers = [];
  var l;
  for (l = 0; l < numLayers; l++) {
    if ((activeMask & (1 << l)) !== 0) {
      activeLayers.push(l);
    }
  }

  var deltas = [];
  var off;
  for (i = 0; i < deltaCount; i++) {
    off = 26 + (i << 2);
    deltas.push({
      layer_idx: u8[off],
      byte_offset: vdnaReadU16LE_(u8, off + 1),
      new_byte: u8[off + 3]
    });
  }

  return {
    version: version,
    num_layers: numLayers,
    d_model: dModel,
    active_layer_mask: activeMask,
    active_layers: activeLayers,
    koopman_thresh_q16: koopmanThresh,
    theorem_d_radius_q16: theoremDRadius,
    theorem_d_shrink_q16: theoremDShrink,
    sheaf_h1_thresh_q16: sheafH1Thresh,
    deltas: deltas,
    strand_bytes: byteLen,
    strand_sha256: vdnaSha256BytesHex(u8)
  };
}

// =============================================================================
// 5. Zero-Float Layer (.eg2t v2) & Vocab (.eg2v v2) Shard Parsers in Scratchpad
// =============================================================================

/**
 * Parse a zero-float .eg2t v2 layer shard into OFF_LAYER_SHARD of the 32 MiB scratchpad.
 * Header (32 bytes):
 *   0..3:   'EG2Z' (Zero-Float EG2 Ternary Layer)
 *   4..5:   version (uint16 LE = 2)
 *   6..7:   layer_idx (uint16 LE)
 *   8..9:   d_model (uint16 LE)
 *   10..11: d_ff (uint16 LE)
 *   12:     is_koopman_active (uint8)
 *   13:     layer_type_id (uint8: 0=sliding, 1=full)
 *   14..15: reserved
 *   16..19: scale_attn_q16 (int32 LE)
 *   20..23: scale_up_q16 (int32 LE)
 *   24..27: scale_down_q16 (int32 LE)
 *   28..31: scale_mrl_q16 (int32 LE)
 */
function vdnaParseLayerShardIntoScratchpad(rawBytes, deltas) {
  if (rawBytes.length < 32 || rawBytes.length > VDNA_RIBOSOME_CONFIG.LEN_LAYER_SHARD) {
    throw new Error('VDNA_LAYER_SHARD_SIZE_ERROR:' + rawBytes.length);
  }
  var buf = vdnaGetScratchpad_();
  var u8 = new Uint8Array(buf, VDNA_RIBOSOME_CONFIG.OFF_LAYER_SHARD, rawBytes.length);
  u8.set(rawBytes, 0);

  if (u8[0] !== 69 || u8[1] !== 71 || u8[2] !== 50 || u8[3] !== 90) { // 'EG2Z'
    throw new Error('VDNA_BAD_LAYER_MAGIC');
  }
  var layerIdx = vdnaReadU16LE_(u8, 6);
  var dModel = vdnaReadU16LE_(u8, 8);
  var dFf = vdnaReadU16LE_(u8, 10);
  var isKoopman = u8[12] === 1;
  var layerTypeId = u8[13];
  var scaleAttnQ16 = vdnaReadI32LE_(u8, 16);
  var scaleUpQ16 = vdnaReadI32LE_(u8, 20);
  var scaleDownQ16 = vdnaReadI32LE_(u8, 24);
  var scaleMrlQ16 = vdnaReadI32LE_(u8, 28);

  // Apply any Base-4 vDNA genotype delta patches targeting this layer in-place
  var patchesApplied = 0;
  if (deltas && deltas.length > 0) {
    var di, patch, targetOff;
    for (di = 0; di < deltas.length; di++) {
      patch = deltas[di];
      if (patch.layer_idx === layerIdx) {
        targetOff = (32 + patch.byte_offset) | 0;
        if (targetOff >= 32 && targetOff < rawBytes.length && patch.new_byte < 243) {
          u8[targetOff] = patch.new_byte;
          patchesApplied = (patchesApplied + 1) | 0;
        }
      }
    }
  }

  var pModel = vdnaCeilDiv5(dModel);
  var pFf = vdnaCeilDiv5(dFf);
  var off = 32;
  var lenAttn = Math.imul(dModel, pModel);
  var lenUp = Math.imul(dFf, pModel);
  var lenDown = Math.imul(dModel, pFf);
  var lenMrl = Math.imul(dFf, pModel);
  var baseOff = VDNA_RIBOSOME_CONFIG.OFF_LAYER_SHARD;

  return {
    layer_idx: layerIdx,
    d_model: dModel,
    d_ff: dFf,
    is_koopman_active: isKoopman,
    layer_type: layerTypeId === 1 ? 'full_attention' : 'sliding_attention',
    scales_q16: {
      attn: scaleAttnQ16,
      up: scaleUpQ16,
      down: scaleDownQ16,
      mrl: scaleMrlQ16
    },
    w_attn: new Uint8Array(buf, baseOff + off, lenAttn),
    w_up: new Uint8Array(buf, baseOff + off + lenAttn, lenUp),
    w_down: new Uint8Array(buf, baseOff + off + lenAttn + lenUp, lenDown),
    w_mrl: new Uint8Array(buf, baseOff + off + lenAttn + lenUp + lenDown, lenMrl),
    patches_applied: patchesApplied,
    scratch_used_bytes: (off + lenAttn + lenUp + lenDown + lenMrl) | 0,
    shard_sha256: vdnaSha256BytesHex(u8)
  };
}

/**
 * Unpack a single 128d token row from a zero-float .eg2v v2 vocab shard into Int32Array(128) Q16.16.
 * Header (20 bytes): 'EG2W' (0..3), version u16 (4..5), bucket u16 (6..7), rows u32 (8..11),
 *                    d_model u16 (12..13), row_bytes u16 (14..15), scale_q16 int32 LE (16..19).
 */
function vdnaLookupTokenFromVocabShard(vocabBytes, localRowIdx, outInt32) {
  if (vocabBytes[0] !== 69 || vocabBytes[1] !== 71 || vocabBytes[2] !== 50 || vocabBytes[3] !== 87) { // 'EG2W'
    throw new Error('VDNA_BAD_VOCAB_MAGIC');
  }
  var dModel = vdnaReadU16LE_(vocabBytes, 12);
  var rowBytes = vdnaReadU16LE_(vocabBytes, 14);
  var scaleQ16 = vdnaReadI32LE_(vocabBytes, 16);
  var rowOff = (20 + Math.imul(localRowIdx, rowBytes)) | 0;
  var out = outInt32 || new Int32Array(dModel);
  var lut = VDNA_TRIT_LUT_;
  var idx = 0;
  var b, byteVal, lutOff, k, t;
  for (b = 0; b < rowBytes; b++) {
    byteVal = vocabBytes[rowOff + b];
    lutOff = Math.imul(byteVal, 5);
    for (k = 0; k < 5 && idx < dModel; k++) {
      t = lut[lutOff + k];
      if (t === 1) out[idx] = scaleQ16;
      else if (t === -1) out[idx] = (-scaleQ16) | 0;
      else out[idx] = 0;
      idx = (idx + 1) | 0;
    }
  }
  return out;
}

// =============================================================================
// 6. Zero-Float Kernels: FWHT-256, 5-Trit/Byte GEMV, RMSNorm, PWL-GELU, Theorem D+
// =============================================================================

/**
 * Zero-Float In-Place FWHT on Int32Array Q16.16.
 * For len = 256 (2^8): exact orthonormal normalization is >> 4 (1/16).
 * For len = 128 (2^7): exact normalization is >> 3 followed by q16Mul(..., 46341) (1/sqrt(2)).
 */
function vdnaFwhtQ16(vecInt32, normalize) {
  var n = vecInt32.length | 0;
  if (n <= 0 || (n & (n - 1)) !== 0) {
    throw new Error('VDNA_FWHT_NON_POW2:' + n);
  }
  var out = new Int32Array(n);
  var i, h, step, j, u, v;
  for (i = 0; i < n; i++) out[i] = vecInt32[i] | 0;

  for (h = 1; h < n; h <<= 1) {
    step = h << 1;
    for (i = 0; i < n; i += step) {
      for (j = i; j < i + h; j++) {
        u = out[j];
        v = out[j + h];
        out[j] = vdnaSatAdd32(u, v);
        out[j + h] = vdnaSatSub32(u, v);
      }
    }
  }

  if (normalize) {
    var log2n = 0;
    var tmp = n;
    while (tmp > 1) {
      tmp = tmp >>> 1;
      log2n = (log2n + 1) | 0;
    }
    var halfShift = log2n >>> 1;
    var isOdd = (log2n & 1) === 1;
    var INV_SQRT2_Q16 = 46341; // round(65536 / sqrt(2))
    for (i = 0; i < n; i++) {
      var val = out[i] >> halfShift;
      if (isOdd) {
        val = vdnaQ16Mul(val, INV_SQRT2_Q16);
      }
      out[i] = val | 0;
    }
  }
  return out;
}

/**
 * Zero-Multiply Add/Sub 5-Trit/Byte Ternary GEMV in Q16.16 Int32Array.
 * Inner loop uses ZERO multiplications; single Q16.16 scale applied per output row.
 */
function vdnaTernaryGemvQ16(packedBytes, rows, cols, xQ16, scaleQ16) {
  var rowBytes = vdnaCeilDiv5(cols);
  var out = new Int32Array(rows);
  var lut = VDNA_TRIT_LUT_;
  var fullGroups = vdnaUdiv32(cols >>> 0, 5) | 0;
  var tailCols = (cols - Math.imul(fullGroups, 5)) | 0;
  var i, g, bIdx, lutOff, acc, j, t0, t1, t2, t3, t4, k, tk;

  for (i = 0; i < rows; i++) {
    bIdx = Math.imul(i, rowBytes);
    acc = 0;
    j = 0;
    for (g = 0; g < fullGroups; g++) {
      lutOff = Math.imul(packedBytes[bIdx++], 5);
      t0 = lut[lutOff];
      t1 = lut[lutOff + 1];
      t2 = lut[lutOff + 2];
      t3 = lut[lutOff + 3];
      t4 = lut[lutOff + 4];
      if (t0 === 1) acc = vdnaSatAdd32(acc, xQ16[j]);
      else if (t0 === -1) acc = vdnaSatSub32(acc, xQ16[j]);
      if (t1 === 1) acc = vdnaSatAdd32(acc, xQ16[j + 1]);
      else if (t1 === -1) acc = vdnaSatSub32(acc, xQ16[j + 1]);
      if (t2 === 1) acc = vdnaSatAdd32(acc, xQ16[j + 2]);
      else if (t2 === -1) acc = vdnaSatSub32(acc, xQ16[j + 2]);
      if (t3 === 1) acc = vdnaSatAdd32(acc, xQ16[j + 3]);
      else if (t3 === -1) acc = vdnaSatSub32(acc, xQ16[j + 3]);
      if (t4 === 1) acc = vdnaSatAdd32(acc, xQ16[j + 4]);
      else if (t4 === -1) acc = vdnaSatSub32(acc, xQ16[j + 4]);
      j = (j + 5) | 0;
    }
    if (tailCols > 0) {
      lutOff = Math.imul(packedBytes[bIdx], 5);
      for (k = 0; k < tailCols; k++) {
        tk = lut[lutOff + k];
        if (tk === 1) acc = vdnaSatAdd32(acc, xQ16[j + k]);
        else if (tk === -1) acc = vdnaSatSub32(acc, xQ16[j + k]);
      }
    }
    out[i] = (scaleQ16 === 65536) ? acc : vdnaQ16Mul(acc, scaleQ16);
  }
  return out;
}

/**
 * Zero-Float RMSNorm in Q16.16 Int32Array.
 */
function vdnaRmsNormQ16(vecQ16) {
  var n = vecQ16.length | 0;
  var ssQ16 = 0;
  var i, sq;
  for (i = 0; i < n; i++) {
    sq = vdnaQ16Mul(vecQ16[i], vecQ16[i]);
    ssQ16 = vdnaSatAdd32(ssQ16, sq);
  }
  // mean_sq = ssQ16 / n + eps (eps = 1 in Q16.16)
  var meanSqQ16 = (vdnaUdiv32(ssQ16 >>> 0, n >>> 0) + 1) | 0;
  var rmsQ16 = vdnaQ16Sqrt(meanSqQ16);
  if (rmsQ16 <= 0) rmsQ16 = 1;
  var invRmsQ16 = vdnaQ16Div(65536, rmsQ16);
  var out = new Int32Array(n);
  for (i = 0; i < n; i++) {
    out[i] = vdnaQ16Mul(vecQ16[i], invRmsQ16);
  }
  return out;
}

/**
 * Zero-Float Piecewise-Linear GELU approximation in Q16.16:
 *   x <= -3: 0
 *   x >=  3: x
 *   otherwise: x * clamp((x + 3) / 6, 0, 1)  (smooth hard-swish/GELU surrogate)
 */
function vdnaPwlGeluQ16(x) {
  x = x | 0;
  var THREE_Q16 = 196608;    // 3 << 16
  var INV_SIX_Q16 = 10923;   // round(65536 / 6)
  if (x <= -THREE_Q16) return 0;
  if (x >= THREE_Q16) return x;
  var gate = vdnaQ16Mul((x + THREE_Q16) | 0, INV_SIX_Q16);
  if (gate < 0) gate = 0;
  else if (gate > 65536) gate = 65536;
  return vdnaQ16Mul(x, gate);
}

/**
 * Zero-Float Theorem D+ Contractive Manifold Projection in Q16.16:
 *   1. Soft-threshold shrinkage at shrinkQ16 (sparsifying noise floor)
 *   2. L2 spectral ball projection onto radius radiusQ16 (strict non-expansiveness)
 */
function vdnaTheoremDPlusProjectQ16(vecQ16, radiusQ16, shrinkQ16) {
  var n = vecQ16.length | 0;
  var out = new Int32Array(n);
  var rad = (radiusQ16 > 0) ? radiusQ16 : VDNA_RIBOSOME_CONFIG.DEFAULT_THEOREM_D_RADIUS_Q16;
  var thr = (shrinkQ16 >= 0) ? shrinkQ16 : VDNA_RIBOSOME_CONFIG.DEFAULT_THEOREM_D_SHRINK_Q16;
  var i, v, ssQ16 = 0;

  for (i = 0; i < n; i++) {
    v = vecQ16[i] | 0;
    if (v > thr) v = (v - thr) | 0;
    else if (v < -thr) v = (v + thr) | 0;
    else v = 0;
    out[i] = v;
    ssQ16 = vdnaSatAdd32(ssQ16, vdnaQ16Mul(v, v));
  }

  var normQ16 = vdnaQ16Sqrt(ssQ16);
  if (normQ16 > rad && normQ16 > 0) {
    var scaleQ16 = vdnaQ16Div(rad, normQ16);
    for (i = 0; i < n; i++) {
      out[i] = vdnaQ16Mul(out[i], scaleQ16);
    }
  }
  return out;
}

/**
 * Zero-Float Koopman/Hankel OnlineObserver Surprise Residual in Q16.16.
 * basisRowsQ16: array of R Int32Array(d) mode rows; eigsQ16: Int32Array(R).
 * Returns squared normalized residual ||x_norm - P_K x_norm||^2 in Q16.16.
 */
function vdnaKoopmanSurpriseQ16(vecQ16, basisRowsQ16, eigsQ16) {
  var d = vecQ16.length | 0;
  var normVec = vdnaTheoremDPlusProjectQ16(vecQ16, 65536, 0);
  var recon = new Int32Array(d);
  var r, i, dot, w, row;
  for (r = 0; r < basisRowsQ16.length; r++) {
    row = basisRowsQ16[r];
    dot = 0;
    for (i = 0; i < d; i++) {
      dot = vdnaSatAdd32(dot, vdnaQ16Mul(row[i], normVec[i]));
    }
    w = vdnaQ16Mul(dot, eigsQ16[r]);
    for (i = 0; i < d; i++) {
      recon[i] = vdnaSatAdd32(recon[i], vdnaQ16Mul(w, row[i]));
    }
  }
  var diffSq = 0;
  var df;
  for (i = 0; i < d; i++) {
    df = vdnaSatSub32(normVec[i], recon[i]);
    diffSq = vdnaSatAdd32(diffSq, vdnaQ16Mul(df, df));
  }
  return diffSq | 0;
}

// =============================================================================
// 7. Zero-Float Layer Forward Pass & Deterministic Tokenization
// =============================================================================

function vdnaTokenizeText(text) {
  var clean = String(text || '').trim();
  if (!clean) return [2, 1];
  var parts = clean.split(/\s+/);
  var tokens = [2];
  var i, j, w, h;
  for (i = 0; i < parts.length && i < 64; i++) {
    w = parts[i];
    h = 2166136261 | 0;
    for (j = 0; j < w.length; j++) {
      h = (h ^ w.charCodeAt(j)) | 0;
      h = Math.imul(h, 16777619);
    }
    tokens.push((h >>> 0) & 262143); // mod 262144 via exact bitmask
  }
  tokens.push(1);
  return tokens;
}

/**
 * Execute one zero-float layer shard on a Q16.16 Int32Array state vector:
 *   RMSNorm -> FWHT-128 -> Ternary Attn GEMV -> Residual (>> 3)
 *   -> RMSNorm -> FWHT-128 -> Ternary Up GEMV (128->256) -> PWL-GELU
 *   -> FWHT-256 -> Ternary Down GEMV (256->128) -> Residual (>> 3) -> Theorem D+
 */
function vdnaApplyLayerZeroFloat(stateQ16, shardBytes, genotype) {
  var shard = vdnaParseLayerShardIntoScratchpad(shardBytes, genotype ? genotype.deltas : null);
  var dModel = shard.d_model;
  var dFf = shard.d_ff;

  var xNorm = vdnaRmsNormQ16(stateQ16);
  var xRot = vdnaFwhtQ16(xNorm, true);
  var attnOut = vdnaTernaryGemvQ16(shard.w_attn, dModel, dModel, xRot, shard.scales_q16.attn);

  var h1 = new Int32Array(dModel);
  var i;
  for (i = 0; i < dModel; i++) {
    h1[i] = vdnaSatAdd32(stateQ16[i], attnOut[i] >> 3);
  }

  var h1Norm = vdnaRmsNormQ16(h1);
  var h1Rot = vdnaFwhtQ16(h1Norm, true);
  var upOut = vdnaTernaryGemvQ16(shard.w_up, dFf, dModel, h1Rot, shard.scales_q16.up);
  for (i = 0; i < dFf; i++) {
    upOut[i] = vdnaPwlGeluQ16(upOut[i]);
  }
  // Exact zero-float FWHT-256 on d_ff = 256 hidden expansion
  var upRot = vdnaFwhtQ16(upOut, true);
  var downOut = vdnaTernaryGemvQ16(shard.w_down, dModel, dFf, upRot, shard.scales_q16.down);

  var h2 = new Int32Array(dModel);
  for (i = 0; i < dModel; i++) {
    h2[i] = vdnaSatAdd32(h1[i], downOut[i] >> 3);
  }

  var rad = genotype ? genotype.theorem_d_radius_q16 : VDNA_RIBOSOME_CONFIG.DEFAULT_THEOREM_D_RADIUS_Q16;
  var shr = genotype ? genotype.theorem_d_shrink_q16 : VDNA_RIBOSOME_CONFIG.DEFAULT_THEOREM_D_SHRINK_Q16;
  var projected = vdnaTheoremDPlusProjectQ16(h2, rad, shr);

  return {
    state_q16: projected,
    fwht256_sha256: vdnaSha256Int32ArrayHex(upRot),
    state_sha256: vdnaSha256Int32ArrayHex(projected),
    shard_sha256: shard.shard_sha256,
    patches_applied: shard.patches_applied,
    scratch_used_bytes: shard.scratch_used_bytes
  };
}

// =============================================================================
// 8. Exact Integer Cellular Sheaf H^1 Audit & Coalescent Proof DAG
// =============================================================================

/**
 * Exact integer squared coboundary residual ||e_u - e_v||^2 in Q16.16.
 */
function vdnaCoboundaryResidualSqQ16(vecA, vecB) {
  var n = vecA.length < vecB.length ? vecA.length : vecB.length;
  var acc = 0;
  var i, df;
  for (i = 0; i < n; i++) {
    df = vdnaSatSub32(vecA[i], vecB[i]);
    acc = vdnaSatAdd32(acc, vdnaQ16Mul(df, df));
  }
  return acc | 0;
}

/**
 * Zero-Float Cellular Sheaf H^1 Coherence Auditor & Byzantine Quarantine.
 * workerVectorsByDoc: { doc_id: { worker_id: Int32Array(d) } }
 * thresholdQ16: squared coboundary threshold in Q16.16.
 */
function vdnaRunSheafH1AuditQ16(workerVectorsByDoc, thresholdQ16) {
  var thresh = (typeof thresholdQ16 === 'number')
    ? (thresholdQ16 | 0)
    : VDNA_RIBOSOME_CONFIG.DEFAULT_SHEAF_H1_THRESH_Q16;

  var docIds = Object.keys(workerVectorsByDoc).sort();
  var workerResiduals = {};
  var i, j, k;

  for (i = 0; i < docIds.length; i++) {
    var docMap = workerVectorsByDoc[docIds[i]];
    var workers = Object.keys(docMap).sort();
    for (j = 0; j < workers.length; j++) {
      if (!workerResiduals[workers[j]]) workerResiduals[workers[j]] = [];
    }
    for (j = 0; j < workers.length; j++) {
      var wA = workers[j];
      var dists = [];
      for (k = 0; k < workers.length; k++) {
        if (j === k) continue;
        dists.push(vdnaCoboundaryResidualSqQ16(docMap[wA], docMap[workers[k]]));
      }
      dists.sort(function (a, b) { return (a - b) | 0; });
      var med = dists.length > 0 ? dists[dists.length >>> 1] : 0;
      workerResiduals[wA].push(med);
    }
  }

  var allWorkers = Object.keys(workerResiduals).sort();
  var report = [];
  var quarantined = [];
  var coherent = [];

  for (i = 0; i < allWorkers.length; i++) {
    var wid = allWorkers[i];
    var arr = workerResiduals[wid];
    var sum = 0;
    for (j = 0; j < arr.length; j++) {
      sum = vdnaSatAdd32(sum, arr[j]);
    }
    var meanSqQ16 = arr.length > 0 ? (vdnaUdiv32(sum >>> 0, arr.length >>> 0) | 0) : 0;
    var isFaulty = meanSqQ16 > thresh;
    if (isFaulty) quarantined.push(wid);
    else coherent.push(wid);
    report.push({
      worker_id: wid,
      h1_coboundary_sq_q16: meanSqQ16,
      status: isFaulty ? 'QUARANTINED_BYZANTINE_H1' : 'COHERENT'
    });
  }

  var auditCanonical = JSON.stringify({
    threshold_q16: thresh,
    quarantined: quarantined,
    coherent: coherent,
    workers: report
  });

  return {
    schema: 'vld.eg2.sheaf-h1-audit-q16/2.0',
    threshold_q16: thresh,
    audited_docs: docIds.length,
    worker_count: allWorkers.length,
    coherent_count: coherent.length,
    quarantined_count: quarantined.length,
    quarantined_workers: quarantined,
    coherent_workers: coherent,
    swarm_halted: false,
    audit_sha256: vdnaSha256StringHex(auditCanonical),
    workers: report
  };
}

/**
 * Order-Independent Coalescent Proof DAG Node & Root Digest (Zero-Float).
 */
function vdnaCreateProofDagNode(workerId, docId, inputDigest, liftTier, stateSha256, parentDigests) {
  var sortedParents = (parentDigests || []).slice().sort();
  var canonical = JSON.stringify({
    doc_id: docId,
    input_digest: inputDigest,
    lift_tier: liftTier,
    state_sha256: stateSha256,
    parent_digests: sortedParents
  });
  var nodeDigest = vdnaSha256StringHex(canonical);
  return {
    node_digest: nodeDigest,
    worker_id: workerId,
    doc_id: docId,
    input_digest: inputDigest,
    lift_tier: liftTier,
    state_sha256: stateSha256,
    parent_digests: sortedParents
  };
}

function vdnaMergeCoalescentProofDag(nodes) {
  var seen = {};
  var uniq = [];
  var i;
  for (i = 0; i < nodes.length; i++) {
    var nd = nodes[i];
    if (!seen[nd.node_digest]) {
      seen[nd.node_digest] = true;
      uniq.push(nd);
    }
  }
  uniq.sort(function (a, b) {
    if (a.input_digest < b.input_digest) return -1;
    if (a.input_digest > b.input_digest) return 1;
    if (a.node_digest < b.node_digest) return -1;
    if (a.node_digest > b.node_digest) return 1;
    return 0;
  });
  var digests = [];
  for (i = 0; i < uniq.length; i++) {
    digests.push(uniq[i].node_digest);
  }
  var rootDigest = vdnaSha256StringHex(digests.join('|'));
  return {
    node_count: uniq.length,
    dag_root_digest: rootDigest,
    ordered_digests: digests
  };
}

// =============================================================================
// 9. Google Apps Script WebApp & Drive HTTP 206 Paging Hooks
// =============================================================================

function vdnaCreateDriveRangeShardLoader(manifestMap, oauthToken) {
  return {
    loadByteRange: function (fileId, startByte, endByte) {
      var url = 'https://www.googleapis.com/drive/v3/files/' + fileId + '?alt=media';
      var resp = UrlFetchApp.fetch(url, {
        method: 'get',
        headers: {
          Authorization: 'Bearer ' + (oauthToken || ScriptApp.getOAuthToken()),
          Range: 'bytes=' + startByte + '-' + endByte
        },
        muteHttpExceptions: true
      });
      var code = resp.getResponseCode();
      if (code !== 200 && code !== 206) {
        throw new Error('VDNA_DRIVE_RANGE_HTTP_' + code);
      }
      var signed = resp.getContent();
      var u8 = new Uint8Array(signed.length);
      var i;
      for (i = 0; i < signed.length; i++) u8[i] = signed[i] & 255;
      return u8;
    },
    loadLayerShard: function (layerIdx) {
      var fid = manifestMap.layers[layerIdx];
      var blob = DriveApp.getFileById(fid).getBlob();
      var signed = blob.getBytes();
      var u8 = new Uint8Array(signed.length);
      var i;
      for (i = 0; i < signed.length; i++) u8[i] = signed[i] & 255;
      return u8;
    }
  };
}

function doGet(e) {
  return ContentService.createTextOutput(JSON.stringify({
    status: 'READY',
    schema: VDNA_RIBOSOME_CONFIG.SCHEMA,
    zero_float_pure: true,
    scratchpad: vdnaGetScratchpadStats()
  })).setMimeType(ContentService.MimeType.JSON);
}

// =============================================================================
// 10. Node.js Cross-Substrate Parity Runner & Exports
// =============================================================================

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    VDNA_RIBOSOME_CONFIG: VDNA_RIBOSOME_CONFIG,
    vdnaGetScratchpadStats: vdnaGetScratchpadStats,
    vdnaUdiv32: vdnaUdiv32,
    vdnaCeilDiv5: vdnaCeilDiv5,
    vdnaQ16Mul: vdnaQ16Mul,
    vdnaQ16Div: vdnaQ16Div,
    vdnaQ16Sqrt: vdnaQ16Sqrt,
    vdnaSha256BytesHex: vdnaSha256BytesHex,
    vdnaSha256StringHex: vdnaSha256StringHex,
    vdnaSha256Int32ArrayHex: vdnaSha256Int32ArrayHex,
    vdnaEncodeGenotypeStrand: vdnaEncodeGenotypeStrand,
    vdnaParseGenotypeStrandIntoScratchpad: vdnaParseGenotypeStrandIntoScratchpad,
    vdnaParseLayerShardIntoScratchpad: vdnaParseLayerShardIntoScratchpad,
    vdnaLookupTokenFromVocabShard: vdnaLookupTokenFromVocabShard,
    vdnaFwhtQ16: vdnaFwhtQ16,
    vdnaTernaryGemvQ16: vdnaTernaryGemvQ16,
    vdnaRmsNormQ16: vdnaRmsNormQ16,
    vdnaPwlGeluQ16: vdnaPwlGeluQ16,
    vdnaTheoremDPlusProjectQ16: vdnaTheoremDPlusProjectQ16,
    vdnaKoopmanSurpriseQ16: vdnaKoopmanSurpriseQ16,
    vdnaTokenizeText: vdnaTokenizeText,
    vdnaApplyLayerZeroFloat: vdnaApplyLayerZeroFloat,
    vdnaCoboundaryResidualSqQ16: vdnaCoboundaryResidualSqQ16,
    vdnaRunSheafH1AuditQ16: vdnaRunSheafH1AuditQ16,
    vdnaCreateProofDagNode: vdnaCreateProofDagNode,
    vdnaMergeCoalescentProofDag: vdnaMergeCoalescentProofDag
  };
}

if (typeof require !== 'undefined' && typeof module !== 'undefined' && require.main === module) {
  var fs = require('fs');
  var args = process.argv.slice(2);
  if (args.length >= 1 && args[0] === '--parity-json') {
    var payload = JSON.parse(fs.readFileSync(args[1], 'utf8'));
    var genotype = vdnaParseGenotypeStrandIntoScratchpad(payload.vdna_strand);
    var initVec = new Int32Array(payload.init_state_q16);
    var basisRows = [];
    var bi;
    for (bi = 0; bi < payload.koopman_basis_q16.length; bi++) {
      basisRows.push(new Int32Array(payload.koopman_basis_q16[bi]));
    }
    var eigs = new Int32Array(payload.koopman_eigs_q16);
    var surpriseQ16 = vdnaKoopmanSurpriseQ16(initVec, basisRows, eigs);
    var useKoopmanSkip = surpriseQ16 <= genotype.koopman_thresh_q16;

    // Standalone FWHT-256 parity test
    var fwht256In = new Int32Array(payload.fwht256_in_q16);
    var fwht256Out = vdnaFwhtQ16(fwht256In, true);
    var fwht256Sha = vdnaSha256Int32ArrayHex(fwht256Out);

    // Run active layers
    var curState = initVec;
    var layerShas = [];
    var totalPatches = 0;
    var peakScratch = 0;
    var li, rawShard, layerRes;
    for (li = 0; li < payload.layer_shards_b64.length; li++) {
      rawShard = new Uint8Array(Buffer.from(payload.layer_shards_b64[li], 'base64'));
      layerRes = vdnaApplyLayerZeroFloat(curState, rawShard, genotype);
      curState = layerRes.state_q16;
      layerShas.push(layerRes.state_sha256);
      totalPatches = (totalPatches + layerRes.patches_applied) | 0;
      if (layerRes.scratch_used_bytes > peakScratch) peakScratch = layerRes.scratch_used_bytes;
    }

    // Build Coalescent Proof DAG (forward and reverse arrival order)
    var inputDigest = vdnaSha256StringHex(payload.doc_text);
    var tierLabel = useKoopmanSkip ? 'TIER2_KOOPMAN_SKIP_Q16' : 'TIER3_FULL_24L_Q16';
    var finalStateSha = vdnaSha256Int32ArrayHex(curState);
    var dagNodesFwd = [];
    var dagNodesRev = [];
    var wi;
    for (wi = 0; wi < payload.dag_docs.length; wi++) {
      var dd = payload.dag_docs[wi];
      var nd = vdnaCreateProofDagNode(dd.worker_id, dd.doc_id, vdnaSha256StringHex(dd.text), tierLabel, finalStateSha, []);
      dagNodesFwd.push(nd);
    }
    for (wi = dagNodesFwd.length - 1; wi >= 0; wi--) {
      dagNodesRev.push(dagNodesFwd[wi]);
    }
    var dagFwd = vdnaMergeCoalescentProofDag(dagNodesFwd);
    var dagRev = vdnaMergeCoalescentProofDag(dagNodesRev);

    // Cellular Sheaf H^1 Byzantine Audit (16 workers, 3 Byzantine)
    var sheafInput = {};
    var docKeys = Object.keys(payload.sheaf_vectors_by_doc);
    var dk, wk;
    for (dk = 0; dk < docKeys.length; dk++) {
      var did = docKeys[dk];
      sheafInput[did] = {};
      var wKeys = Object.keys(payload.sheaf_vectors_by_doc[did]);
      for (wk = 0; wk < wKeys.length; wk++) {
        var wid = wKeys[wk];
        sheafInput[did][wid] = new Int32Array(payload.sheaf_vectors_by_doc[did][wid]);
      }
    }
    var sheafAudit = vdnaRunSheafH1AuditQ16(sheafInput, genotype.sheaf_h1_thresh_q16);

    var out = {
      schema: VDNA_RIBOSOME_CONFIG.SCHEMA,
      genotype_sha256: genotype.strand_sha256,
      genotype_active_layers: genotype.active_layers,
      koopman_surprise_q16: surpriseQ16,
      use_koopman_skip: useKoopmanSkip,
      fwht256_sha256: fwht256Sha,
      layer_state_sha256s: layerShas,
      final_state_sha256: finalStateSha,
      total_vdna_patches_applied: totalPatches,
      peak_scratchpad_bytes: peakScratch,
      scratchpad_stats: vdnaGetScratchpadStats(),
      dag_root_fwd_sha256: dagFwd.dag_root_digest,
      dag_root_rev_sha256: dagRev.dag_root_digest,
      dag_order_independent: dagFwd.dag_root_digest === dagRev.dag_root_digest,
      sheaf_h1_audit: sheafAudit
    };
    process.stdout.write(JSON.stringify(out));
  }
}
