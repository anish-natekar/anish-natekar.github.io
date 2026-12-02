// The transformer's forward pass in plain JavaScript, no libraries.
// Mirrors the TorchScript model, including PyTorch's dynamic INT8 quantization.

const DIM = 96;
const HEADS = 4;
const HEAD = DIM / HEADS;
export const BLOCK = 15;
const EPS = 1e-5;
const f = Math.fround;

export function loadTensors(table, buffer) {
  const out = {};
  for (const [name, t] of Object.entries(table)) {
    const size = t.shape.reduce((a, b) => a * b, 1);
    const View = t.type === "f32" ? Float32Array : Int8Array;
    out[name] = { data: new View(buffer, t.offset, size), shape: t.shape, scale: t.scale };
  }
  return out;
}

function roundHalfEven(x) {
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Quantize the whole input to 7 bits, then multiply with the INT8 weights.
function linear(x, w) {
  const [outSize, inSize] = w.shape;
  const rows = x.length / inSize;
  let min = 0, max = 0;
  for (const v of x) { if (v < min) min = v; if (v > max) max = v; }
  const QMAX = 127;
  let scale = (max - min) / QMAX;
  if (scale === 0 || !Number.isFinite(1 / scale)) scale = 0.1;
  const fromMin = -min / scale;
  const fromMax = QMAX - max / scale;
  const initial = Math.abs(min / scale) < QMAX + Math.abs(max / scale) ? fromMin : fromMax;
  const zero = initial < 0 ? 0 : initial > QMAX ? QMAX : roundHalfEven(initial);
  scale = f(scale);
  const inverse = f(1 / scale);
  const q = new Int32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = roundHalfEven(f(x[i] * inverse)) + zero;
    q[i] = (v < 0 ? 0 : v > QMAX ? QMAX : v) - zero;
  }
  const out = new Float32Array(rows * outSize);
  const outScale = f(scale * f(w.scale));
  const data = w.data;
  for (let r = 0; r < rows; r++) {
    const base = r * inSize;
    for (let o = 0; o < outSize; o++) {
      const row = o * inSize;
      let sum = 0;
      for (let i = 0; i < inSize; i++) sum = (sum + data[row + i] * q[base + i]) | 0;
      out[r * outSize + o] = sum * outScale;
    }
  }
  return out;
}

function layerNorm(x, weight) {
  const out = new Float32Array(x.length);
  for (let start = 0; start < x.length; start += DIM) {
    let mean = 0;
    for (let i = 0; i < DIM; i++) mean += x[start + i];
    mean /= DIM;
    let variance = 0;
    for (let i = 0; i < DIM; i++) variance += (x[start + i] - mean) ** 2;
    const inverse = 1 / Math.sqrt(variance / DIM + EPS);
    for (let i = 0; i < DIM; i++) out[start + i] = (x[start + i] - mean) * inverse * weight[i];
  }
  return out;
}

// erfc from a Chebyshev fit (error about 1e-7, the size of float32 rounding).
function erfc(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

function gelu(x) {
  return x.map((v) => 0.5 * v * erfc(-v / Math.SQRT2));
}

function attention(qkv) {
  const out = new Float32Array(BLOCK * DIM);
  const scale = 1 / Math.sqrt(HEAD);
  const scores = new Float64Array(BLOCK);
  for (let h = 0; h < HEADS; h++) {
    const offset = h * HEAD;
    for (let t = 0; t < BLOCK; t++) {
      const query = t * 3 * DIM + offset;
      let best = -Infinity;
      for (let s = 0; s <= t; s++) { // causal: only this position and earlier ones
        const key = s * 3 * DIM + DIM + offset;
        let dot = 0;
        for (let i = 0; i < HEAD; i++) dot += qkv[query + i] * qkv[key + i];
        scores[s] = dot * scale;
        if (scores[s] > best) best = scores[s];
      }
      let total = 0;
      for (let s = 0; s <= t; s++) { scores[s] = Math.exp(scores[s] - best); total += scores[s]; }
      for (let i = 0; i < HEAD; i++) {
        let value = 0;
        for (let s = 0; s <= t; s++) value += scores[s] * qkv[s * 3 * DIM + 2 * DIM + offset + i];
        out[t * DIM + offset + i] = value / total;
      }
    }
  }
  return out;
}

const add = (a, b) => a.map((v, i) => v + b[i]);

// ids: exactly 15 token ids. Returns the scores of every vocabulary entry for the next token.
export function forward(w, ids) {
  let x = new Float32Array(BLOCK * DIM);
  for (let t = 0; t < BLOCK; t++) {
    for (let i = 0; i < DIM; i++) x[t * DIM + i] = w.wte.data[ids[t] * DIM + i] + w.wpe.data[t * DIM + i];
  }
  for (const h of ["h0", "h1"]) {
    const attended = attention(linear(layerNorm(x, w[`${h}.ln_1`].data), w[`${h}.c_attn`]));
    x = add(x, linear(attended, w[`${h}.attn_proj`]));
    const hidden = gelu(linear(layerNorm(x, w[`${h}.ln_2`].data), w[`${h}.c_fc`]));
    x = add(x, linear(hidden, w[`${h}.mlp_proj`]));
  }
  const last = layerNorm(x, w.ln_f.data).slice((BLOCK - 1) * DIM);
  return linear(last, w.lm_head);
}
