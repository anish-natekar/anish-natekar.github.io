// Tokenizing, suggestions, scoring and writing. A port of the Python demo's nextword.py.
import { BLOCK, forward, loadTensors } from "./model.js";

export const PUNCT = ["!", '"', "&", "(", ")", "*", ",", ".", "/", ":", ";", "?", "-"];
export const FIRST_WORD_ID = 16; // ids below this are special tokens and punctuation
const SOS = 2;
const PARTIAL = /[A-Za-z'’]+$/;
const LETTER = /^\p{L}/u;

export function tokenize(text) {
  let t = text.toLowerCase().replaceAll("’", "'");
  for (const c of PUNCT) t = t.replaceAll(c, ` ${c} `);
  return t.split(/\s+/).filter(Boolean);
}

export function splitTyped(typed) {
  const m = typed.match(PARTIAL);
  return m ? [typed.slice(0, m.index), m[0]] : [typed, ""];
}

export function softmax(values) {
  let best = -Infinity;
  for (const v of values) if (v > best) best = v;
  const out = Float64Array.from(values, (v) => Math.exp(v - best));
  let total = 0;
  for (const v of out) total += v;
  return out.map((v) => v / total);
}

export function detokenize(tokens) {
  let text = "", capital = true, quoteOpen = false;
  for (const token of tokens) {
    if (token === '"') {
      if (!quoteOpen && text.endsWith(",")) capital = true; // speech starts with a capital
      text += quoteOpen ? token : (text ? " " : "") + token;
      quoteOpen = !quoteOpen;
      continue;
    }
    const glue = [".", ",", "!", "?", ";", ":", ")", "-"].includes(token);
    const afterOpen = text.endsWith("(") || text.endsWith("-") || (quoteOpen && text.endsWith('"'));
    if (text && !glue && !afterOpen) text += " ";
    let word = token;
    if (token === "i" || token.startsWith("i'")) word = "I" + token.slice(1);
    else if (capital && LETTER.test(token)) word = token[0].toUpperCase() + token.slice(1);
    if (LETTER.test(token)) capital = false;
    else if ([".", "!", "?"].includes(token)) capital = true;
    text += word;
  }
  return text;
}

export function accept(typed, word) {
  let [context, partial] = splitTyped(typed);
  if (partial && partial[0] !== partial[0].toLowerCase()) word = word[0].toUpperCase() + word.slice(1);
  if (context && !/\s$/.test(context)) context += " ";
  return context + word + " ";
}

export function createModel(info, buffer) {
  const weights = loadTensors(info.tensors, buffer);
  const words = info.words;
  const ids = new Map(words.map((w, i) => [w, i]));
  const sorted = words.slice(FIRST_WORD_ID).map((w, i) => [w, i + FIRST_WORD_ID])
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  // The 15 tokens the model sees: padding, a start marker, then recent words (as in training).
  function nextLogits(tokens) {
    const context = [...Array(BLOCK - 1).fill("<PAD>"), "<SOS>", ...tokens].slice(-BLOCK);
    return forward(weights, context.map((w) => ids.get(w) ?? 1));
  }

  function suggest(typed, k = 3) {
    const [context, partial] = splitTyped(typed);
    const prefix = partial.toLowerCase().replaceAll("’", "'");
    const start = performance.now();
    const logits = nextLogits(tokenize(context));
    const ms = performance.now() - start;
    const probs = softmax(logits);
    const found = [];
    for (let i = FIRST_WORD_ID; i < words.length; i++) if (words[i].startsWith(prefix)) found.push(i);
    found.sort((a, b) => probs[b] - probs[a]);
    return { results: found.slice(0, k).map((i) => [words[i], probs[i]]), ms };
  }

  // How highly the model ranked token i of the text before seeing it (1 = first guess).
  function scoreToken(tokens, i) {
    const word = tokens[i];
    const index = ids.get(word);
    if (PUNCT.includes(word)) return { word, kind: "punct" };
    if (index === undefined || index < FIRST_WORD_ID) return { word, kind: "unknown" };
    const probs = softmax(nextLogits(tokens.slice(0, i)));
    let rank = 1;
    for (let j = FIRST_WORD_ID; j < probs.length; j++) if (probs[j] > probs[index]) rank++;
    return { word, kind: "word", rank, prob: probs[index] };
  }

  function scoreWords(text, limit = 200) {
    const tokens = tokenize(text).slice(0, limit);
    return tokens.map((_, i) => scoreToken(tokens, i));
  }

  // Continue text one sampled token at a time. Returns only the new text.
  function generate(text, length = 40, temperature = 0.8, topK = 40, random = Math.random) {
    const tokens = tokenize(text);
    const start = tokens.length;
    const first = SOS + 1; // never sample padding, unknown or start markers
    for (let n = 0; n < length; n++) {
      const logits = nextLogits(tokens).subarray(first);
      const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
      let pick = order[0];
      if (temperature > 0) {
        const probs = softmax(order.map((i) => logits[i] / temperature));
        let left = random();
        for (let j = 0; j < order.length; j++) {
          pick = order[j];
          left -= probs[j];
          if (left <= 0) break;
        }
      }
      tokens.push(words[pick + first]);
    }
    return detokenize(tokens).slice(detokenize(tokens.slice(0, start)).length).trim();
  }

  function searchWords(query = "", anywhere = false) {
    const q = query.trim().toLowerCase().replaceAll("’", "'");
    return sorted.filter(([w]) => (anywhere ? w.includes(q) : w.startsWith(q)));
  }

  return { words, ids, nextLogits, suggest, scoreToken, scoreWords, generate, searchWords,
    wordCount: sorted.length, ptBytes: info.ptBytes };
}
