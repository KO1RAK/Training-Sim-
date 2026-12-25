import { h, api, ask, attempt, field, fill, nameFrom, num, select, toast } from "./ui.js";
import { Scene } from "./scene.js";

let name = "example", course = null, dirty = false;
export const unsaved = () => dirty;
const NS = "http://www.w3.org/2000/svg";

export async function courses(root, app) {
  let picked = null, tool = "move", half = 5, source = null, scene, path = [], here = null, trail = [], task = "walk";
  const top = h("div", { class: "bar" }), tools = h("div", { class: "bar" }), detail = h("div"), status = h("p", { class: "note", role: "status" });
  const map = document.createElementNS(NS, "svg"); map.id = "map"; map.setAttribute("role", "img"); map.setAttribute("aria-label", "Course seen from above");
  const canvas = h("canvas", { class: "view", "aria-label": "3D view of the course. Drag or use the arrow keys to turn it." });
  root.append(top, h("div", { class: "cols" }, h("div", { class: "card" }, h("h2", {}, "Course from above"), tools, map, h("p", { class: "note" }, "The robot starts at the arrow, facing up. Drag things to move them. Each grid square is 1 m."), detail), h("div", { class: "card sticky" }, h("h2", {}, "Run"), canvas, status)));
  scene = new Scene(canvas); scene.dist = 3;

  async function open(n) { stop(); if (n) course = await api("course/" + n); else course = { obstacles: [], points: [] }; name = n; dirty = false; picked = null; fit(); all(); }
  const fit = () => half = Math.max(3, ...course.points.flat().map(v => Math.abs(v) + 1), ...course.obstacles.flatMap(o => o.at.map(v => Math.abs(v) + Math.max(...o.size) / 2 + .5)));
  const changed = () => { path = []; trail = []; here = null; if (!dirty) { dirty = true; bar(); } draw(); };
  const mayLeave = async () => !dirty || await ask("Discard your unsaved course changes?", { ok: "Discard" });
  async function store() {
    const n = name || await ask("Name this course", { value: "my_course", ok: "Save" }); if (!n) return false;
    try { await api("course", { name: n, course, replace: n === name }); } catch (e) { if (e.status !== 409 || !await ask(e.message + " Replace it?", { ok: "Replace" })) throw e; await api("course", { name: n, course, replace: true }); }
    name = n; dirty = false; await app.refresh(); bar(); return true;
  }
  const can = () => app.state.robots.filter(r => ["walk", "run"].some(t => r.skills[t]));

  function bar() {
    const ready = can(); if (ready.length && !ready.some(r => r.name === app.robot)) app.robot = ready[0].name;
    const r = ready.find(x => x.name === app.robot), skills = ["walk", "run"].filter(t => r?.skills[t]); if (!skills.includes(task)) task = skills[0];
    fill(top, field("Course", select([...app.state.courses, ["", "New course"]], name || "", attempt(async v => { if (await mayLeave()) await open(v || null); else bar(); }))),
      h("button", { disabled: !dirty, onclick: attempt(async () => { if (await store()) toast("Course saved"); }) }, "Save"),
      name && h("button", { onclick: attempt(async () => { if (!await ask(`Delete the course ${name}?`, { ok: "Delete" })) return; await api("course", { name, course: null }); await app.refresh(); await open(app.state.courses[0] || null); }) }, "Delete"),
      h("span", { class: "gap" }),
      ready.length ? [field("Robot", select(ready.map(x => x.name), app.robot, v => { app.robot = v; bar(); })), field("Using", select(skills, task, v => task = v)),
        source ? h("button", { onclick: () => { stop(); status.textContent = "Stopped."; } }, "Stop") : h("button", { class: "main", onclick: attempt(run) }, dirty ? "Save and run" : "Run course")]
        : h("span", { class: "note" }, "Train a robot to walk first, then it can run courses."));
  }
  function stop() { source?.close(); source = null; bar(); }
  async function run() {
    if (!course.points.length) throw new Error("Add at least one point for the robot to reach.");
    if (dirty && !await store()) return;
    trail = []; path = []; status.textContent = "Starting…"; let sized = false;
    // Errors come as a normal reply, which EventSource can't read, so stream by hand.
    const ctl = new AbortController(), mine = source = { close: () => ctl.abort() }; bar();
    try {
      const r = await fetch(`/api/course/${name}/run/${app.robot}/${task}`, { signal: ctl.signal }); if (!r.ok) throw new Error((await r.json()).error);
      const rd = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", end = false;
      while (true) {
        const { value, done } = await rd.read(); if (done) break; buf += value; const bits = buf.split("\n\n"); buf = bits.pop();
        for (const b of bits) {
          const m = JSON.parse(b.slice(6));
          if (m.waiting) throw new Error(m.waiting);
          if (m.shapes) { scene.shapes = m.shapes; scene.marks = course.points.map(p => ({ at: p, r: .12, color: [.2, .75, .3] })); }
          if (m.poses) { scene.poses = m.poses; scene.at = m.at; if (!sized) { sized = true; scene.dist = 5 * m.at[2] + 1.5; scene.az = Math.PI + .5; scene.el = .6; } scene.draw(); here = m.at; path = m.path; if (!trail.length || Math.hypot(trail.at(-1)[0] - here[0], trail.at(-1)[1] - here[1]) > .05) trail.push(here.slice(0, 2));
            scene.marks.forEach((k, i) => k.color = i < m.reached ? [.55, .58, .6] : [.2, .75, .3]); status.textContent = `Heading for point ${Math.min(m.reached + 1, course.points.length)} of ${course.points.length}. ${m.time.toFixed(0)} s, ${m.speed.toFixed(2)} m/s, ${m.bumps} bumps`; draw(); }
          if (m.done) { status.textContent = m.result; path = []; draw(); end = true; }
        }
      }
      if (!end) status.textContent = "The run was cut off. Try again.";
    } catch (e) { if (mine === source) status.textContent = e.message; }
    if (mine === source) stop();
  }

  // On screen, forward (+x) is up and left (+y) is left.
  const S = (t, a, ...kids) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); e.append(...kids); return e; };
  function draw() {
    map.setAttribute("viewBox", `${-half} ${-half} ${2 * half} ${2 * half}`); const px = half / 250, items = [];
    for (let v = -Math.floor(half); v <= half; v++) items.push(S("path", { d: `M${v} ${-half}V${half}M${-half} ${v}H${half}`, stroke: `var(${v ? "--line" : "--axis"})`, "stroke-width": px }));
    const pt = p => `${-p[1]},${-p[0]}`, on = (kind, i) => picked && picked.kind === kind && picked.i === i;
    if (trail.length > 1) items.push(S("polyline", { points: trail.map(pt).join(" "), fill: "none", stroke: "var(--series)", "stroke-width": 3 * px }));
    if (path.length && here) items.push(S("polyline", { points: [here, ...path].map(pt).join(" "), fill: "none", stroke: "var(--ink2)", "stroke-width": 1.5 * px, "stroke-dasharray": `${6 * px} ${5 * px}` }));
    course.obstacles.forEach((o, i) => { const a = { fill: "#b8733f", stroke: on("obstacles", i) ? "var(--accent)" : "none", "stroke-width": 5 * px, style: "cursor:move" };
      const e = o.type === "box" ? S("rect", { x: -o.size[1] / 2, y: -o.size[0] / 2, width: o.size[1], height: o.size[0], transform: `translate(${pt(o.at)}) rotate(${-o.turn || 0})`, ...a }) : S("circle", { cx: -o.at[1], cy: -o.at[0], r: o.size[0] / 2, ...a }); grab(e, "obstacles", i); items.push(e); });
    course.points.forEach((p, i) => { const g = S("g", { transform: `translate(${pt(p)})`, style: "cursor:move" }, S("circle", { r: 13 * px, fill: "#006c10", stroke: on("points", i) ? "var(--accent)" : "var(--surface)", "stroke-width": 4 * px }), S("text", { "text-anchor": "middle", y: 5 * px, "font-size": 14 * px, fill: "#fff" }, String(i + 1))); grab(g, "points", i); items.push(g); });
    const r = here || [0, 0]; items.push(S("path", { d: `M0 ${-12 * px}L${8 * px} ${9 * px}H${-8 * px}Z`, transform: `translate(${pt(r)})`, fill: "var(--ink)", "pointer-events": "none" }));
    map.replaceChildren(...items);
  }
  const spot = e => { const b = map.getBoundingClientRect(), r = v => Math.round(Math.max(-50, Math.min(50, v)) * 20) / 20; return [r(half - (e.clientY - b.top) / b.height * 2 * half), r(half - (e.clientX - b.left) / b.width * 2 * half)]; };
  const get = () => picked && course[picked.kind][picked.i], place = at => { if (picked.kind === "points") course.points[picked.i] = at; else get().at = at; };
  let moving = false;
  const grab = (e, kind, i) => e.addEventListener("pointerdown", ev => { if (tool !== "move" || source) return; ev.stopPropagation(); picked = { kind, i }; moving = true; map.setPointerCapture(ev.pointerId); draw(); details(); });
  map.addEventListener("pointermove", e => { if (moving) { place(spot(e)); changed(); } });
  map.addEventListener("pointerup", () => { if (moving) { moving = false; details(); } });
  map.addEventListener("pointerdown", e => { if (source) return; if (tool === "move") { picked = null; draw(); details(); } else add(tool, spot(e)); });
  function add(kind, at) {
    if (kind === "point") course.points.push(at); else course.obstacles.push(kind === "box" ? { type: "box", at, size: [.3, 1, .4], turn: 0 } : { type: "cylinder", at, size: [.4, .6] });
    const k = kind === "point" ? "points" : "obstacles"; picked = { kind: k, i: course[k].length - 1 }; tool = "move"; changed(); toolbar(); details();
  }
  function toolbar() {
    const b = (t, l) => h("button", { class: "small", "aria-pressed": tool === t, style: tool === t ? "border-color:var(--accent);font-weight:600" : "", onclick: () => { tool = t; toolbar(); } }, l);
    fill(tools, b("move", "Select and move"), b("box", "+ Box"), b("cylinder", "+ Pillar"), b("point", "+ Point to reach"), h("span", { class: "gap" }), h("button", { class: "small", onclick: () => { half = Math.min(50, half * 1.3); draw(); } }, "Zoom out"), h("button", { class: "small", onclick: () => { half = Math.max(1.5, half / 1.3); draw(); } }, "Zoom in"),
      tool !== "move" && h("span", { class: "note" }, "Click on the map to place it."));
  }
  function details() {
    const o = get(); if (!o) return fill(detail); const pos = picked.kind === "points" ? o : o.at, c = { changed };
    fill(detail, h("h3", {}, picked.kind === "points" ? `Point ${picked.i + 1}` : o.type === "box" ? "Box" : "Pillar"), h("div", { class: "fields", style: "margin-top:.5rem" }, field("Forward (m)", num(pos, 0, c)), field("Left (m)", num(pos, 1, c)),
      picked.kind === "obstacles" && (o.type === "box" ? ["Depth", "Width", "Height"] : ["Diameter", "Height"]).map((l, i) => field(l + " (cm)", num(o.size, i, { ...c, unit: 100, min: 1 }))), o.type === "box" && field("Turned (°)", num(o, "turn", c)),
      picked.kind === "points" && picked.i > 0 && h("button", { class: "small", onclick: () => { const p = course.points; [p[picked.i - 1], p[picked.i]] = [p[picked.i], p[picked.i - 1]]; picked.i--; changed(); details(); } }, "Visit earlier"),
      h("button", { class: "small", onclick: () => { course[picked.kind].splice(picked.i, 1); picked = null; changed(); details(); } }, "Remove")));
  }
  function all() { bar(); toolbar(); details(); draw(); }
  if (course && (dirty || app.state.courses.includes(name))) { fit(); all(); } else await open(app.state.courses[0] || null);
  return () => source?.close();
}
