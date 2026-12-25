import { h, api, ask, attempt, field, fill, pct, select, toast, verdictCell } from "./ui.js";
import { Scene } from "./scene.js";

const SKILLS = { stand: "Stand", walk: "Walk", run: "Run", climb: "Climb stairs", push: "Push a box" };
const METRICS = { reward: "Reward", stayed_up: "Stayed up", success: "Reached the goal", stair_level: "Stair level (0 to 1)" };
const big = n => n >= 1e6 ? (n / 1e6).toFixed(2).replace(/\.?0+$/, "") + "M" : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(n);
let metric = "reward";

function chart(rows, key) { // one line, so the heading names it and there is no legend
  const W = 640, H = 220, L = 46, R = 12, T = 12, B = 34, isPct = key === "stayed_up" || key === "success", show = v => isPct ? pct(v) : String(+v.toFixed(2));
  const pts = rows.filter(r => r[key] != null), el = h("div", { class: "chart" });
  if (pts.length < 2) return h("p", { class: "note" }, "The chart appears after about 30 seconds of training.");
  const xs = pts.map(p => p.steps), ys = pts.map(p => p[key]), xm = Math.max(...xs), fixed = key !== "reward";
  const raw = fixed ? 1 : Math.max(...ys, 0) - Math.min(...ys, 0) || 1, mag = 10 ** Math.floor(Math.log10(raw / 4)), step = fixed ? .25 : [1, 2, 5, 10].find(m => m * mag >= raw / 5) * mag;
  const lo = fixed ? 0 : Math.floor(Math.min(...ys, 0) / step) * step, hi = fixed ? 1 : Math.ceil(Math.max(...ys, 0) / step) * step;
  const X = v => L + v / xm * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const s = (t, a, txt) => { const e = document.createElementNS("http://www.w3.org/2000/svg", t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${METRICS[key]} against practice steps, now ${show(ys.at(-1))}` });
  for (let v = lo; v <= hi + step / 2; v += step) svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: `var(${Math.abs(v) < 1e-9 ? "--axis" : "--line"})` }), s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--ink2)" }, show(v)));
  for (let i = 0; i <= 4; i++) svg.append(s("text", { x: X(xm * i / 4), y: H - B + 16, "text-anchor": i === 4 ? "end" : i ? "middle" : "start", "font-size": 11, fill: "var(--ink2)" }, big(Math.round(xm * i / 4))));
  svg.append(s("text", { x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle", "font-size": 11, fill: "var(--ink2)" }, "Practice steps"),
    s("polyline", { points: pts.map(p => `${X(p.steps)},${Y(p[key])}`).join(" "), fill: "none", stroke: "var(--series)", "stroke-width": 2, "stroke-linejoin": "round" }));
  const cross = s("line", { y1: T, y2: H - B, stroke: "var(--axis)", visibility: "hidden" }), dot = s("circle", { r: 4.5, fill: "var(--series)", stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }), tip = h("div", { class: "tip", hidden: true });
  svg.append(cross, dot); el.append(svg, tip);
  el.onpointermove = e => {
    const b = svg.getBoundingClientRect(), at = (e.clientX - b.left) / b.width * W, p = pts.reduce((a, c) => Math.abs(X(c.steps) - at) < Math.abs(X(a.steps) - at) ? c : a), x = X(p.steps);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); dot.setAttribute("cx", x); dot.setAttribute("cy", Y(p[key])); for (const o of [cross, dot]) o.setAttribute("visibility", "visible");
    tip.hidden = false; tip.textContent = `${show(p[key])} at ${big(p.steps)} steps`; tip.style.top = "0"; tip.style.left = x < W / 2 ? x / W * 100 + 2 + "%" : ""; tip.style.right = x < W / 2 ? "" : 102 - x / W * 100 + "%";
  };
  el.onpointerleave = () => { tip.hidden = true; for (const o of [cross, dot]) o.setAttribute("visibility", "hidden"); };
  return el;
}

export async function train(root, app) {
  let source, alive = true, timer, drawn = "", steps = 3, from = "", last = null;
  const top = h("div", { class: "bar" }), live = h("p", { class: "note", role: "status" }), speed = h("p", { class: "note" }), panel = h("div"), results = h("div");
  const canvas = h("canvas", { class: "view", "aria-label": "Live 3D view. Drag or use the arrow keys to turn it, scroll to zoom." });
  root.append(top, h("div", { class: "cols" }, h("div", { class: "card sticky" }, h("h2", {}, "Live view"), canvas, live, speed), h("div", {}, h("div", { class: "card" }, panel), h("div", { class: "card" }, results))));
  const scene = new Scene(canvas), robot = () => app.state.robots.find(r => r.name === app.robot);
  const trained = () => Object.entries(robot().skills).filter(([, s]) => s.trained).map(([t]) => t);

  function watch() {
    source?.close(); scene.shapes = []; scene.poses = []; scene.marks = []; scene.draw(); live.textContent = ""; speed.textContent = "";
    if (!robot().skills[app.task]) { live.textContent = "Not trained yet. Start training to watch it learn."; source = null; return; }
    source = new EventSource(`/api/live/${app.robot}/${app.task}`); let sized = false, saved = "";
    source.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.waiting) live.textContent = m.waiting;
      if (m.shapes) { scene.shapes = m.shapes; sized = false; }
      if (m.saved) { saved = "Showing what it had learned by " + new Date(m.saved * 1000).toLocaleTimeString(); live.textContent = saved; scene.marks = m.goal ? [{ at: m.goal, r: .15, color: [.2, .75, .3] }] : []; }
      if (m.poses) { scene.poses = m.poses; scene.at = m.at; if (!sized) { sized = true; scene.dist = 3.5 * m.at[2] + .8; } speed.textContent = `Speed ${m.speed.toFixed(2)} m/s, asked for ${m.wanted.toFixed(2)}`; scene.draw(); }
      if (m.result) live.textContent = `${saved}. Last try: ${m.result.toLowerCase()}.`;
    };
    source.onerror = () => live.textContent = "Reconnecting to the live view…";
  }
  function bar() {
    fill(top, field("Robot", select(app.state.robots.map(r => r.name), app.robot, v => { app.robot = v; from = ""; change(); })),
      field("Skill", select(Object.entries(SKILLS), app.task, v => { app.task = v; from = ""; change(); })));
  }
  function change() { drawn = ""; last = null; if (app.task !== "stand" && app.task !== "walk" && trained().includes("walk")) from = "walk"; bar(); watch(); poll(); }

  async function begin() {
    const again = robot().skills[app.task]?.trained;
    if (again && !await ask(from === app.task ? `Keep practising "${SKILLS[app.task]}"? The saved skill will be replaced by the improved one.` : `Replace the "${SKILLS[app.task]}" skill ${app.robot} already has?`, { ok: from === app.task ? "Keep practising" : "Replace" })) return;
    await api("train", { robot: app.robot, task: app.task, steps: Math.round(steps * 1e6), from: from || null, overwrite: !!again });
    toast("Training started"); drawn = ""; setTimeout(async () => { await app.refresh(); watch(); poll(); }, 2500);
  }
  async function poll() {
    clearTimeout(timer); const who = app.robot + app.task;
    try { const r = await api(`run/${app.robot}/${app.task}`); if (alive && who === app.robot + app.task) show(r); } catch (e) { if (alive) live.textContent = e.message; }
    if (alive) { clearTimeout(timer); timer = setTimeout(poll, 4000); }
  }
  function show(r) {
    const key = JSON.stringify([r.progress.length, r.job, r.test, r.log, r.changed, app.state.job, metric]); if (key === drawn) return;
    const typing = panel.contains(document.activeElement) && document.activeElement.matches("input,select"), jobNow = JSON.stringify(r.job);
    if (last !== null && last !== jobNow) app.refresh().then(() => { if (!source) watch(); });
    drawn = key; const now = r.progress.at(-1), busy = r.job;
    if (!typing || last !== jobNow) fill(panel, h("h2", {}, busy ? busy.kind === "train" ? "Training now" : "Testing now" : r.trained ? "Trained" : "Not trained yet"),
      r.changed && h("p", { class: "error" }, "The design or its parts changed after this was trained. Train again so the skill fits the new robot."),
      busy ? h("p", {}, h("button", { onclick: attempt(async () => { await api("stop", { robot: app.robot, task: app.task }); toast("Stopping. What it has learned so far is saved."); }) }, busy.kind === "train" ? "Stop and save" : "Stop"))
        : h("form", { class: "fields", onsubmit: attempt(async e => { e.preventDefault(); await begin(); }) },
          field("Practice (million steps)", h("input", { type: "number", min: .01, max: 1000, step: "any", value: steps, oninput: e => steps = e.target.valueAsNumber })),
          field("Start from", select([["", "Nothing (from scratch)"], ...trained().map(t => [t, SKILLS[t] + (t === app.task ? " (keep practising)" : "")])], from, v => from = v)),
          h("button", { class: "main" }, "Start training"),
          r.trained && h("button", { type: "button", onclick: attempt(async () => { await api("play", { robot: app.robot, task: app.task }); toast("Testing. Results appear in about a minute."); setTimeout(poll, 2500); }) }, "Test and measure motors")),
      !busy && !["stand", "walk"].includes(app.task) && !trained().includes("walk") && h("p", { class: "note" }, "Teach it to walk first. This skill is much easier to learn starting from walking."));
    last = jobNow;
    const stat = (k, v) => h("div", {}, h("span", {}, k), h("b", {}, v)), keys = Object.keys(METRICS).filter(k => now && k in now); if (!keys.includes(metric)) metric = "reward";
    const left = busy?.kind === "train" && now ? now.seconds / now.steps * Math.max(0, busy.steps - now.steps) / 60 : null;
    const failed = !busy && /(^|\n)(Error:|Traceback)/.test(r.log);
    if (!results.contains(document.activeElement) || !document.activeElement.matches("select")) fill(results, h("h2", {}, "Progress"), failed && h("p", { class: "error" }, "The last job stopped with a problem:"), failed && h("pre", {}, r.log),
      !now ? h("p", { class: "note" }, busy ? "Numbers appear after about 15 seconds." : "Nothing yet.") : h("div", {},
        h("div", { class: "stats" }, stat("Practice steps", big(now.steps)), stat("Training time", now.seconds < 90 ? now.seconds + " s" : Math.round(now.seconds / 60) + " min"), left != null && stat("Time left", left < 1 ? "under 1 min" : "about " + Math.round(left) + " min"), stat("Stayed up", pct(now.stayed_up)), "success" in now && stat("Reached the goal", pct(now.success))),
        field("Show", select(keys.map(k => [k, METRICS[k]]), metric, v => { metric = v; document.activeElement.blur(); drawn = ""; show(r); })), chart(r.progress, metric),
        h("details", {}, h("summary", {}, "Numbers as a table"), h("div", { class: "scroll", style: "max-height:16rem" }, h("table", {}, h("tr", {}, h("th", { class: "n" }, "Steps"), keys.map(k => h("th", { class: "n" }, METRICS[k]))), r.progress.map(p => h("tr", {}, h("td", { class: "n" }, p.steps.toLocaleString()), keys.map(k => h("td", { class: "n" }, p[k])))))))),
      r.test && h("div", {}, h("h2", { style: "margin-top:1rem" }, "Last test"), h("div", { class: "stats" }, stat("Falls", `${r.test.falls} of ${r.test.episodes} tries`), r.test.finished != null && stat("Finished", `${r.test.finished} of ${r.test.episodes}`), stat("Speed", `${r.test.speed.toFixed(2)} m/s`), stat("Asked for", `${r.test.wanted.toFixed(2)} m/s`), r.test.stair_cm && stat("Stairs", r.test.stair_cm.toFixed(1) + " cm")),
        h("div", { class: "scroll" }, h("table", {}, h("tr", {}, ["Joint", "Motor", "Heat load", "Peak torque used", ""].map((t, i) => h("th", { class: i === 2 || i === 3 ? "n" : "" }, t))), r.test.joints.map(j => h("tr", {}, h("td", {}, j.joint.replaceAll("_", " ")), h("td", {}, j.motor), h("td", { class: "n" }, pct(j.heat)), h("td", { class: "n" }, pct(j.peak)), verdictCell(j.verdict))))),
        h("p", { class: "note" }, "Heat load above 100% means the real motor would overheat doing this for long.")));
  }
  change();
  return () => { alive = false; clearTimeout(timer); source?.close(); };
}
