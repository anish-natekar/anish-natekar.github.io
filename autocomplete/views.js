// Small HTML visuals. Pure functions that return markup; all outside text is escaped.
export const escapeHtml = (s) => String(s).replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Rank bands for the surprise view: [highest rank in band, fill strength, label]
const BANDS = [[1, 0, "first guess"], [3, 0.16, "top 3"], [20, 0.32, "top 20"], [Infinity, 0.52, "beyond top 20"]];
const percent = (p) => (p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(1)}%`);
const number = (n) => n.toLocaleString("en-US");

function bars(rows) {
  const top = Math.max(0, ...rows.map((r) => r[1])) || 1;
  return rows.map(([label, value, shown]) =>
    `<div class="row" title="${escapeHtml(label)}: ${escapeHtml(shown)}"><div class="label">${escapeHtml(label)}</div>` +
    `<div class="track"><div class="bar" style="width:${(100 * value / top).toFixed(2)}%"></div></div>` +
    `<div class="val">${escapeHtml(shown)}</div></div>`).join("");
}

export function probabilityChart(results, partial = "") {
  if (!results.length) return '<div class="note">No word in the vocabulary starts with those letters.</div>';
  const title = partial ? `Top words starting with “${escapeHtml(partial)}”` : "Most likely next words";
  return `<div class="title">${title}</div>${bars(results.map(([w, p]) => [w, p, percent(p)]))}` +
    '<div class="note">Percentages are the model’s probability across its whole vocabulary. Bar length is relative to the top word.</div>';
}

export function contextView(tokens, known, window = 15) {
  const seen = tokens.slice(-window);
  const chips = tokens.length < window ? ['<span class="chip unknown" title="start of text marker">start</span>'] : [];
  for (const t of seen) {
    chips.push(known.has(t) ? `<span class="chip">${escapeHtml(t)}</span>`
      : `<span class="chip unknown" title="not in vocabulary">${escapeHtml(t)} → unknown</span>`);
  }
  const dropped = tokens.length - seen.length;
  const note = dropped ? `${dropped} earlier tokens are outside the ${window}-token window.` : `The model remembers at most ${window} tokens.`;
  return `<div class="title">What the model sees</div><div class="chips">${chips.join("")}</div><div class="note">${note}</div>`;
}

export function tiles(items) {
  return `<div class="tiles">${items.map(([k, v]) =>
    `<div class="tile"><b>${escapeHtml(v)}</b><span>${escapeHtml(k)}</span></div>`).join("")}</div>`;
}

export function summary(scored) {
  const words = scored.filter((s) => s.kind === "word");
  const share = (n) => (words.length ? words.filter((s) => s.rank <= n).length / words.length : 0);
  return { scored: words.length, unknown: scored.filter((s) => s.kind === "unknown").length, top1: share(1), top3: share(3) };
}

export function surpriseView(scored) {
  if (!scored.length) return '<div class="note">Type a sentence to see which words the model expected.</div>';
  const parts = scored.map((s) => {
    const word = escapeHtml(s.word);
    if (s.kind === "punct") return `<span class="word">${word}</span>`;
    if (s.kind === "unknown") return `<span class="word chip unknown" title="not in vocabulary">${word}</span>`;
    const [, strength, label] = BANDS.find((b) => s.rank <= b[0]);
    return `<span class="word" style="background:rgba(var(--heat),${strength})" title="rank ${s.rank} (${label}), probability ${escapeHtml(percent(s.prob))}">${word}</span>`;
  });
  const key = BANDS.map((b) => `<span class="key" style="background:rgba(var(--heat),${b[1]})"></span>${b[2]}`).join("");
  const stats = summary(scored);
  return tiles([["words scored", stats.scored], ["guessed first", `${Math.round(stats.top1 * 100)}%`],
    ["in top 3", `${Math.round(stats.top3 * 100)}%`], ["unknown words", stats.unknown]]) +
    `<div class="scored">${parts.join(" ")}</div><div class="note">Darker = more surprising:${key}` +
    '<span class="key dashed"></span>unknown. Hover a word for its rank.</div>';
}

export function wordList(matches, total) {
  const count = matches.length === total ? `All ${number(total)} words` : `${number(matches.length)} of ${number(total)} words`;
  const groups = new Map();
  for (const [word, id] of matches) {
    const letter = word[0].toUpperCase();
    if (!groups.has(letter)) groups.set(letter, []);
    groups.get(letter).push(`<span title="id ${id}">${escapeHtml(word)}</span>`);
  }
  const body = [...groups].map(([l, spans]) =>
    `<h4>${escapeHtml(l)} <small>${number(spans.length)}</small></h4><div class="words">${spans.join("")}</div>`).join("")
    || '<p class="note">No word matches. The model treats such a word as unknown.</p>';
  return `<div class="note">${count}</div><div class="vocab" tabindex="0">${body}</div>`;
}

export function sizeChart(total, vocab, dim = 96) {
  const embeddings = vocab * dim * 4, output = vocab * dim;
  const rows = [["Word embeddings", embeddings], ["Output layer (INT8)", output], ["Blocks, graph, other", total - embeddings - output]]
    .map(([name, size]) => [name, size, `${(size / 1e6).toFixed(2)} MB`]);
  return `<div class="title">Where the ${(total / 1e6).toFixed(2)} MB go</div>${bars(rows)}` +
    '<div class="note">Word embeddings are still 32-bit floats, so they are the first thing to shrink next.</div>';
}
