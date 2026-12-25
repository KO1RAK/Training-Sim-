import { h, api, ask, attempt, field, fill, num, pickFile, nameFrom, pct, select, toast, verdictCell } from "./ui.js";
import { Scene } from "./scene.js";

let name = null, cfg = null, dirty = false;   // survive moving between screens
export const unsaved = () => dirty;
const copy = o => JSON.parse(JSON.stringify(o));
const newJoint = motor => ({ name: "joint", axis: "pitch", range: [-90, 90], stand: 0, motor, link: { length: .1, direction: "down", mass: .1, radius: .015 } });

export async function design(root, app) {
  const st = app.state;
  let scene, timer, turn = 0, live = true;
  const side = h("div"), form = h("div"), top = h("div", { class: "bar" });

  async function open(n) {
    cfg = copy(await api("robot/" + n)); name = n; dirty = false; app.robot = n; render();
  }
  const mayLeave = async () => !dirty || await ask(`Discard your unsaved changes to ${name}?`, { ok: "Discard" });
  const changed = () => { if (!dirty) { dirty = true; bar(); } clearTimeout(timer); timer = setTimeout(check, 250); };
  const rebuilt = () => { changed(); editor(); };

  async function store(n, replace) {
    try { await api("save", { name: n, cfg, replace }); }
    catch (e) {
      if (e.status === 409 && !replace && await ask(e.message + " Replace it?", { ok: "Replace" })) return store(n, true);
      throw e;
    }
    name = n; dirty = false; app.robot = n; await app.refresh(); bar(); toast(`Saved ${n}`);
  }
  const saveAs = async () => { const n = await ask("Save this design as", { value: isExample() ? "my_" + name : name, ok: "Save" }); if (n) await store(n, false); };
  const isExample = () => app.state.robots.find(r => r.name === name)?.example;

  function bar() {
    fill(top, 
      field("Robot", select(app.state.robots.map(r => [r.name, r.name.replaceAll("_", " ") + (r.example ? " (example)" : "")]), name,
        attempt(async v => { if (await mayLeave()) await open(v); else bar(); }))),
      h("button", { class: "main", disabled: !dirty && !isExample(), onclick: attempt(() => isExample() ? saveAs() : store(name, true)) }, isExample() ? "Save as my robot" : "Save"),
      !isExample() && h("button", { onclick: attempt(saveAs) }, "Save as…"),
      h("button", { onclick: () => pickFile(".yaml,.yml", attempt(async f => {
        if (!await mayLeave()) return;
        const text = await f.text(), n = await ask("Upload this design as", { value: nameFrom(f.name), ok: "Upload" }); if (!n) return;
        const send = replace => api("upload", { name: n, text, replace });
        try { await send(false); } catch (e) { if (e.status !== 409 || app.state.robots.find(r => r.name === n)?.example || !await ask(e.message + " Replace it?", { ok: "Replace" })) throw e; await send(true); }
        await app.refresh(); await open(n); toast(`Uploaded ${n}`);
      })) }, "Upload design"),
      h("button", { disabled: dirty, title: dirty ? "Save first" : "", onclick: () => h("a", { href: `/api/robot/${name}/file`, download: name + ".yaml" }).click() }, "Download"),
      !isExample() && h("button", { onclick: attempt(async () => {
        if (!await ask(`Delete ${name}? Skills it has learned stay in the runs folder.`, { ok: "Delete" })) return;
        await api("delete", { name }); dirty = false; await app.refresh(); await open("quadruped");
      }) }, "Delete"),
      h("span", { class: "gap" }), dirty && h("span", { class: "note" }, "Unsaved changes"),
      h("button", { onclick: attempt(async () => { if (dirty) return toast("Save your design first, then train it."); location.hash = "train"; }) }, "Train this robot →"));
  }

  async function check() {
    const mine = ++turn; let r;
    try { r = await api("preview", { cfg }); } catch (e) { if (mine === turn && live) fill(info, h("p", { class: "error", role: "alert" }, e.message)); return; }
    if (mine !== turn || !live) return;
    scene.shapes = r.shapes; scene.poses = r.poses; scene.at = [0, 0, r.height * .55];
    if (scene.sized !== name) { scene.dist = 2.6 * r.height + .5; scene.sized = name; }
    scene.colors = Object.fromEntries(r.joints.filter(j => j.verdict !== "OK").map(j => ["motor_" + j.joint, j.verdict === "TIGHT" ? [.98, .70, .08] : [.86, .23, .24]]));
    scene.draw();
    // Left and right are mirror images, so show one row for both.
    const rows = r.joints.filter(j => !(j.joint.startsWith("right_") && r.joints.some(k => k.joint === "left_" + j.joint.slice(6))));
    const stat = (k, v) => h("div", {}, h("span", {}, k), h("b", {}, v));
    fill(info, h("div", { class: "stats" }, stat("Weight", r.mass.toFixed(2) + " kg"), stat("Motors", r.joints.length), stat("Body height", Math.round(r.height * 100) + " cm"), stat("Balance", r.balanced ? "✓ Over its feet" : "✕ Will tip over")),
      !r.balanced && h("p", { class: "error" }, "The weight isn't above the feet. Move the battery or change the standing angles."),
      h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Joint", "Motor", "Standing", "Can hold", "Walking load", ""].map((t, i) => h("th", { class: i > 1 && i < 5 ? "n" : "" }, t)))),
        h("tbody", {}, rows.map(j => h("tr", {}, h("td", {}, j.joint.replace(/^left_/, "").replaceAll("_", " ")), h("td", {}, j.motor), h("td", { class: "n" }, j.torque.toFixed(2) + " Nm"), h("td", { class: "n" }, j.continuous.toFixed(2) + " Nm"), h("td", { class: "n" }, pct(j.load)), verdictCell(j.verdict)))))),
      h("p", { class: "note" }, "Walking load is a rough guide. Running, climbing and landing need more. After training, use Test on the Train screen for measured loads."));
  }
  const info = h("div");

  function editor() {
    const t = cfg.torso, cm = (o, k, more = {}) => num(o, k, { unit: 100, changed, ...more }), n = (o, k, more = {}) => num(o, k, { changed, ...more });
    const motors = Object.keys(app.state.motors), parts = Object.keys(app.state.electronics);
    t.parts ||= []; for (const p of t.parts) p.at ||= [0, 0, 0];
    const drop = (list, i) => h("button", { class: "small", title: "Remove", "aria-label": "Remove", onclick: () => { list.splice(i, 1); rebuilt(); } }, "✕");
    const opened = new Set([...form.querySelectorAll("details[open]")].map(d => d.dataset.k)), first = !form.children.length;
    fill(form, 
      h("div", { class: "card" }, h("h2", {}, "Body"),
        h("div", { class: "fields" }, ["Length", "Width", "Height"].map((l, i) => field(l + " (cm)", cm(t.size, i, { min: 1 }))), field("Frame weight (kg)", n(t, "mass", { min: .001 }))),
        h("h3", {}, "Battery, computer and sensors"),
        t.parts.length > 0 && h("div", { class: "scroll" }, h("table", { class: "edit" }, h("tr", {}, ["Part", "Forward (cm)", "Left (cm)", "Up (cm)", ""].map(x => h("th", {}, x))),
          t.parts.map((p, i) => h("tr", {}, h("td", {}, select(parts.includes(p.part) ? parts : [p.part, ...parts], p.part, v => { p.part = v; changed(); }, { "aria-label": "Part" })), [0, 1, 2].map(k => h("td", {}, cm(p.at, k, { "aria-label": ["Forward", "Left", "Up"][k] }))), h("td", {}, drop(t.parts, i)))))),
        h("p", {}, h("button", { class: "small", onclick: () => { t.parts.push({ part: parts[0], at: [0, 0, 0] }); rebuilt(); } }, "+ Add part"))),
      h("div", { class: "card" }, h("h2", {}, "Legs and arms"),
        h("p", { class: "note" }, "Joints run from the body outwards, and each one moves the link after it. Angles are in degrees. For forward/back joints, positive swings a hanging leg backwards."),
        Object.entries(cfg.limbs).map(([key, limb], li) => {
          const e = limb.end;
          return h("details", { open: first ? li === 0 : opened.has(key), "data-k": key }, h("summary", {}, `${key.replaceAll("_", " ")}${limb.mirror ? " (left and right)" : ""}, ${limb.joints.length} joints`),
            h("div", { class: "fields" }, ["Forward", "Left", "Up"].map((l, i) => field(`Attached ${l.toLowerCase()} (cm)`, cm(limb.attach, i))),
              h("label", { class: "check" }, h("input", { type: "checkbox", checked: !!limb.mirror, onchange: ev => { limb.mirror = ev.target.checked; delete limb.gait_phase; rebuilt(); } }), "Mirror left/right")),
            limb.joints.map((j, i) => { j.count ??= 1; j.gear ??= 1; j.stand ??= 0; j.link.radius ??= .015; j.link.direction ??= "down"; return h("div", { class: "joint", role: "group", "aria-label": j.name },
              h("div", { class: "fields" },
                field("Joint", h("input", { type: "text", value: j.name, onchange: ev => { j.name = nameFrom(ev.target.value); ev.target.value = j.name; changed(); } })),
                field("Motor", select(motors.includes(j.motor) ? motors : [j.motor, ...motors], j.motor, v => { j.motor = v; changed(); })),
                field("Motors", n(j, "count", { min: 1, step: 1 })), field("Gearing", n(j, "gear", { min: .1, title: "2 = double the torque at half the speed" })), h("span", { class: "gap" }), limb.joints.length > 1 && drop(limb.joints, i)),
              h("div", { class: "fields" },
                field("Turns", select([["roll", "sideways"], ["pitch", "forward/back"], ["yaw", "twist"]], j.axis, v => { j.axis = v; changed(); })),
                field("Min angle", n(j.range, 0)), field("Max angle", n(j.range, 1)), field("Standing", n(j, "stand"))),
              h("div", { class: "fields" }, field("Link points", select(["down", "out", "forward", "up"], j.link.direction, v => { j.link.direction = v; changed(); })),
                field("Length (cm)", cm(j.link, "length", { min: .5 })), field("Thick (cm)", num(j.link, "radius", { unit: 200, min: .2, changed })), field("Weight (kg)", n(j.link, "mass", { min: .001 })))); }),
            h("p", {}, h("button", { class: "small", onclick: () => { limb.joints.push({ ...newJoint(limb.joints.at(-1).motor), name: "joint_" + (limb.joints.length + 1) }); rebuilt(); } }, "+ Add joint")),
            h("div", { class: "fields" }, field("Ends in a", select([["ball_foot", "ball foot"], ["flat_foot", "flat foot"], ["hand", "ball hand"]], e.type, v => { limb.end = v === "flat_foot" ? { type: v, size: [.15, .08, .02], forward: .02, mass: e.mass } : { type: v, radius: e.radius || .02, mass: e.mass }; rebuilt(); })),
              e.type === "flat_foot" ? ["Length", "Width", "Thickness"].map((l, i) => field(l + " (cm)", cm(e.size, i, { min: .5 }))) : field("Diameter (cm)", num(e, "radius", { unit: 200, min: .5, changed })), field("Weight (kg)", n(e, "mass", { min: .001 }))),
            h("div", { class: "bar" },
              h("button", { class: "small", onclick: () => { let k = key + "_copy"; while (cfg.limbs[k]) k += "2"; cfg.limbs[k] = copy(limb); rebuilt(); } }, "Copy limb"),
              Object.keys(cfg.limbs).length > 1 && h("button", { class: "small", onclick: () => { delete cfg.limbs[key]; rebuilt(); } }, "Remove limb"),
              h("button", { class: "small", onclick: attempt(async () => { const k = await ask("Rename this limb", { value: key }); if (!k || k === key) return; if (cfg.limbs[k]) throw new Error("Another limb has that name."); cfg.limbs = Object.fromEntries(Object.entries(cfg.limbs).map(([a, b]) => [a === key ? k : a, b])); rebuilt(); }) }, "Rename")));
        })));
  }
  function render() { fill(form); bar(); editor(); check(); }

  const canvas = h("canvas", { class: "view", "aria-label": "3D preview. Drag or use the arrow keys to turn it, scroll to zoom." });
  side.append(h("div", { class: "card" }, canvas, h("p", { class: "note" }, "Drag to turn, scroll to zoom. Orange motors are close to their limit; red ones are too weak."), info));
  root.append(top, h("div", { class: "cols" }, form, h("div", { class: "sticky" }, side)));
  scene = new Scene(canvas);
  if (cfg && (dirty || name === app.robot)) render(); else await open(st.robots.some(r => r.name === app.robot) ? app.robot : "quadruped");
  return () => { live = false; clearTimeout(timer); };
}
