// Wires the page to the model.
import { createModel, accept, splitTyped, tokenize } from "./text.js";
import * as view from "./views.js";

const $ = (id) => document.getElementById(id);
const nextPaint = () => new Promise((done) => setTimeout(done, 20));

async function fetchOk(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  return response;
}

function setUpTabs() {
  const tabs = [...document.querySelectorAll("[role=tab]")];
  const select = (chosen) => {
    for (const tab of tabs) {
      tab.setAttribute("aria-selected", tab === chosen);
      tab.tabIndex = tab === chosen ? 0 : -1;
      $(tab.getAttribute("aria-controls")).hidden = tab !== chosen;
    }
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      const next = tabs[(i + step + tabs.length) % tabs.length];
      next.focus();
      select(next);
    });
  });
  select(tabs[0]);
}

function start(model) {
  const box = $("typing");
  const buttons = [...document.querySelectorAll(".suggestion")];
  let session = { taps: 0, saved: 0 };

  function refresh() {
    const text = box.value;
    const { results, ms } = model.suggest(text, 10);
    buttons.forEach((b, i) => { b.textContent = results[i]?.[0] ?? "—"; b.disabled = !results[i]; });
    const [context, partial] = splitTyped(text);
    $("chart").innerHTML = view.probabilityChart(results, partial);
    $("seen").innerHTML = view.contextView(tokenize(context), model.ids);
    const share = text ? Math.min(session.saved / text.length, 1) : 0;
    $("stats").innerHTML = view.tiles([["suggestions tapped", session.taps], ["keystrokes saved", session.saved],
      ["of this text", `${Math.round(share * 100)}%`]]);
    $("timing").textContent = `Model time: ${ms.toFixed(1)} ms`;
  }

  const setTyping = (text) => {
    box.value = text;
    refresh();
    box.focus();
    box.setSelectionRange(text.length, text.length);
  };

  box.addEventListener("input", refresh);
  for (const button of buttons) {
    button.addEventListener("click", () => {
      const word = button.textContent;
      // Typing it by hand: the missing letters plus a space. Tapping: one action.
      const saved = word.length - splitTyped(box.value)[1].length;
      session = { taps: session.taps + 1, saved: session.saved + Math.max(saved, 0) };
      setTyping(accept(box.value, word));
    });
  }
  $("clear-typing").addEventListener("click", () => { session = { taps: 0, saved: 0 }; setTyping(""); });
  for (const b of document.querySelectorAll("[data-example]")) b.addEventListener("click", () => setTyping(b.dataset.example));

  // Surprise view: score a few words per frame so the page stays responsive.
  let run = 0;
  async function analyse() {
    const mine = ++run;
    const tokens = tokenize($("sample").value).slice(0, 200);
    const scored = [];
    for (let i = 0; i < tokens.length; i++) {
      scored.push(model.scoreToken(tokens, i));
      if (i % 10 === 9) {
        $("report").innerHTML = `<div class="note">Analysing ${i + 1} of ${tokens.length}…</div>`;
        await nextPaint();
        if (mine !== run) return; // a newer request replaced this one
      }
    }
    $("report").innerHTML = view.surpriseView(scored);
  }
  $("analyse").addEventListener("click", analyse);
  $("clear-sample").addEventListener("click", () => { $("sample").value = ""; analyse(); $("sample").focus(); });

  for (const id of ["length", "temperature"]) $(id).addEventListener("input", () => { $(`${id}-out`).value = $(id).value; });
  $("write").addEventListener("click", async () => {
    $("write").disabled = true;
    await nextPaint();
    const text = $("story").value.trimEnd();
    const more = model.generate(text, Number($("length").value), Number($("temperature").value));
    const glue = !text || /^[.,!?;:]/.test(more) ? "" : " ";
    if ($("story").value.trimEnd() === text) $("story").value = text + glue + more;
    $("write").disabled = false;
  });
  $("clear-story").addEventListener("click", () => { $("story").value = ""; $("story").focus(); });

  $("facts").innerHTML = view.tiles([["layers / heads", "2 / 4"], ["embedding size", 96], ["context tokens", 15],
    ["vocabulary", model.words.length.toLocaleString("en-US")]]);
  $("size").innerHTML = view.sizeChart(model.ptBytes, model.words.length);
  const search = () => {
    const anywhere = document.querySelector("[name=mode]:checked").value === "any";
    $("words").innerHTML = view.wordList(model.searchWords($("query").value, anywhere), model.wordCount);
  };
  $("query").addEventListener("input", search);
  for (const radio of document.querySelectorAll("[name=mode]")) radio.addEventListener("change", search);
  $("clear-query").addEventListener("click", () => { $("query").value = ""; search(); $("query").focus(); });

  setUpTabs();
  $("status").hidden = true;
  $("app").hidden = false;
  refresh();
  search();
  analyse();
}

try {
  const [info, weights] = await Promise.all([
    fetchOk("model.json").then((r) => r.json()),
    fetchOk("weights.bin").then((r) => r.arrayBuffer()),
  ]);
  start(createModel(info, weights));
} catch (error) {
  console.error(error);
  $("status").textContent = "The model could not be loaded. Check your connection and reload the page.";
}
