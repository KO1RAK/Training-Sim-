import { h, api, ask, attempt, field, fill, nameFrom, toast } from "./ui.js";

const KINDS = {
  motors: { title: "Motors", one: "motor", fields: [["mass", "Weight (kg)"], ["peak_torque", "Peak torque (Nm)"], ["continuous_torque", "Continuous torque (Nm)"], ["max_speed", "Top speed (rad/s)"]], size: ["Diameter (cm)", "Thickness (cm)"] },
  electronics: { title: "Batteries, boards and sensors", one: "part", fields: [["mass", "Weight (kg)"]], size: ["Length (cm)", "Width (cm)", "Height (cm)"] },
};
export async function parts(root, app) {
  function draw() {
    fill(root, h("p", { class: "note" }, "The supplied values are approximate. Check them against the datasheet for your exact model and voltage."), ...Object.entries(KINDS).map(([kind, k]) => section(kind, k)));
  }
  function section(kind, k) {
    const inputs = {}, mk = (id, label, need) => field(label, inputs[id] = h("input", { type: "number", step: "any", min: 0, required: need }));
    const name = h("input", { type: "text", required: true, placeholder: "e.g. my_servo" });
    const form = h("form", { onsubmit: attempt(async e => {
      e.preventDefault();
      const n = nameFrom(name.value), part = { ...app.state[kind][n] };
      for (const [f] of k.fields) part[f] = inputs[f].valueAsNumber;
      const size = k.size.map((_, i) => inputs["s" + i].valueAsNumber / 100);
      if (size.every(v => v > 0)) part.size = size; else if (size.some(v => v > 0)) throw new Error("Fill in every size, or leave them all empty."); else delete part.size;
      if (app.state[kind][n] && !await ask(`Change ${n}? Every robot using it will change too.`, { ok: "Change" })) return;
      await api("part", { kind, name: n, part }); await app.refresh(); draw(); toast(`Saved ${n}`);
    }) }, h("div", { class: "fields" }, field("Name", name), k.fields.map(([f, l]) => mk(f, l, true)), k.size.map((l, i) => mk("s" + i, l + ", optional", false)), h("button", { class: "main" }, `Save ${k.one}`)),
      kind === "motors" && h("p", { class: "note" }, "kg·cm × 0.098 = Nm.  rpm × 0.105 = rad/s.  For a servo rated in seconds per 60°, top speed = 1.047 ÷ seconds. If continuous torque isn't listed, use a third of the peak."));
    const edit = (n, p) => { name.value = n; for (const [f] of k.fields) inputs[f].value = p[f]; k.size.forEach((_, i) => inputs["s" + i].value = p.size ? +(p.size[i] * 100).toFixed(2) : ""); form.scrollIntoView({ block: "center" }); inputs.mass.focus(); };
    return h("section", { class: "card" }, h("h2", {}, k.title), h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Name"), k.fields.map(f => h("th", { class: "n" }, f[1])), h("th", {}))),
      h("tbody", {}, Object.entries(app.state[kind]).map(([n, p]) => { const mine = app.state.mine[kind].includes(n); return h("tr", {}, h("td", {}, n, mine && h("span", { class: "note" }, "  (yours)")), k.fields.map(([f]) => h("td", { class: "n" }, p[f])),
        h("td", {}, h("button", { class: "small", onclick: () => edit(n, p) }, "Edit"), " ", mine && h("button", { class: "small", onclick: attempt(async () => {
          if (!await ask(`Remove your version of ${n}? Robots that use it can't be built unless a supplied part has the same name.`, { ok: "Remove" })) return;
          await api("part", { kind, name: n, part: null }); await app.refresh(); draw();
        }) }, "Remove"))); })))),
      h("h3", { style: "margin:1rem 0 .5rem" }, `Add or change a ${k.one}`), form);
  }
  draw();
}
