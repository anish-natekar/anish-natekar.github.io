// Live next-word box inside the portfolio project card. Reuses the full demo's model code.
import { createModel, accept } from "../../autocomplete/text.js";

const root = document.querySelector(".nw-live");
const box = root.querySelector("textarea");
const buttons = [...root.querySelectorAll(".nw-words button")];
const status = root.querySelector(".nw-status");

async function fetchOk(name) {
  const response = await fetch(new URL(`../../autocomplete/${name}`, import.meta.url));
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  return response;
}

async function load() {
  status.textContent = "Loading the model (about 5 MB)…";
  try {
    const [info, weights] = await Promise.all([
      fetchOk("model.json").then((r) => r.json()),
      fetchOk("weights.bin").then((r) => r.arrayBuffer()),
    ]);
    start(createModel(info, weights));
  } catch (error) {
    console.error(error);
    status.textContent = "The model could not be loaded. Try the full demo.";
  }
}

function start(model) {
  function refresh() {
    const { results, ms } = model.suggest(box.value, 3);
    buttons.forEach((b, i) => { b.textContent = results[i]?.[0] ?? "…"; b.disabled = !results[i]; });
    status.textContent = `Running in your browser · ${ms.toFixed(1)} ms · Tab takes the first word`;
  }
  function take(word) {
    box.value = accept(box.value, word);
    refresh();
    box.focus();
    box.setSelectionRange(box.value.length, box.value.length);
  }
  box.addEventListener("input", refresh);
  box.addEventListener("keydown", (e) => {
    // Only claim Tab while a word is being typed, so keyboard users can still leave the box.
    if (e.key !== "Tab" || e.shiftKey || !/[A-Za-z'’]$/.test(box.value) || buttons[0].disabled) return;
    e.preventDefault();
    take(buttons[0].textContent);
  });
  buttons.forEach((b) => b.addEventListener("click", () => take(b.textContent)));
  root.querySelector(".nw-clear").addEventListener("click", () => { box.value = ""; refresh(); box.focus(); });
  box.disabled = false;
  root.querySelector(".nw-clear").disabled = false;
  refresh();
}

new IntersectionObserver((entries, observer) => {
  if (!entries.some((e) => e.isIntersecting)) return;
  observer.disconnect();
  load();
}, { rootMargin: "300px" }).observe(root);
