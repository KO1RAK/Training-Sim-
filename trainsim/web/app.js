import { h, api, toast } from "./ui.js";
import { design, unsaved as designUnsaved } from "./design.js";
import { parts } from "./parts.js";
import { train } from "./train.js";
import { courses, unsaved as courseUnsaved } from "./courses.js";

const screens = { design, parts, train, courses }, main = document.getElementById("main");
const app = { state: null, robot: "quadruped", task: "walk", async refresh() { app.state = await api("state"); busy(); } };
function busy() {
  const now = app.state.robots.flatMap(r => Object.entries(r.skills).filter(([, s]) => s.job).map(([t, s]) => `${s.job === "train" ? "Training" : "Testing"} ${r.name.replaceAll("_", " ")}: ${t}`));
  document.getElementById("busy").textContent = now.join(", ") || "Nothing training";
}
let leave = null, turn = 0;
async function go() {
  const mine = ++turn, key = screens[location.hash.slice(1)] ? location.hash.slice(1) : "design";
  leave?.(); leave = null;
  for (const a of document.querySelectorAll("nav a")) a.hash === "#" + key ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  const page = h("div"); main.replaceChildren(page);
  try {
    await app.refresh(); if (mine !== turn) return;
    const done = await screens[key](page, app); if (mine === turn) leave = done; else done?.();
  } catch (e) { page.replaceChildren(h("p", { class: "error" }, e.message)); }
}
addEventListener("hashchange", go);
addEventListener("beforeunload", e => { if (designUnsaved() || courseUnsaved()) e.preventDefault(); });
setInterval(() => app.refresh().catch(() => document.getElementById("busy").textContent = "Dashboard not responding"), 10000);
go();
