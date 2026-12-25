// Small helpers shared by every screen.
export function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else if (k in e && k !== "list") e[k] = v;
    else if (v != null) e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter(k => k != null && k !== false));
  return e;
}
// Replace what's inside an element, skipping false and null like h() does.
export const fill = (e, ...kids) => e.replaceChildren(...kids.flat().filter(k => k != null && k !== false));
export async function api(path, body) {
  const r = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .catch(() => { throw new Error("Can't reach the dashboard. Is it still running in the terminal?"); });
  const data = await r.json().catch(() => ({ error: "Unexpected reply from the dashboard." }));
  if (!r.ok) throw Object.assign(new Error(data.error), { status: r.status });
  return data;
}
let timer;
export function toast(text) {
  const t = document.getElementById("toast"); t.textContent = text; t.hidden = false;
  clearTimeout(timer); timer = setTimeout(() => t.hidden = true, 6000);
}
export const attempt = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message); } };
// Ask for a name (when `value` is a string) or a yes/no. Resolves to the name, true, or null.
export function ask(text, { value, ok = "OK" } = {}) {
  const d = document.getElementById("ask");
  return new Promise(done => {
    const input = value !== undefined && h("input", { type: "text", value, required: true, pattern: "[a-z0-9][a-z0-9_]{0,40}", title: "Small letters, numbers and underscores" });
    let result = null;
    const form = h("form", { onsubmit: e => { e.preventDefault(); result = input ? input.value : true; d.close(); } }, h("p", {}, text),
      input && h("p", {}, h("label", {}, "Name (small letters, numbers, _)", input)),
      h("div", { class: "bar" }, h("button", { class: "main" }, ok), h("button", { type: "button", onclick: () => d.close() }, "Cancel")));
    fill(d, form); d.onclose = () => done(result); d.showModal(); input && input.select();
  });
}
export const nameFrom = s => s.toLowerCase().replace(/\.[^.]*$/, "").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40) || "my_robot";
export const field = (label, control) => h("label", {}, label, control);
export const select = (options, value, onchange, extra = {}) => {
  const s = h("select", { onchange: e => onchange && onchange(e.target.value), ...extra }, options.map(o => { const [v, t] = Array.isArray(o) ? o : [o, String(o).replaceAll("_", " ")]; return h("option", { value: v }, t); }));
  s.value = value; return s;
};
// A number box bound to obj[key]; `unit` converts what's stored to what's shown.
export const num = (obj, key, { unit = 1, changed, ...attrs } = {}) => h("input", {
  type: "number", step: "any", value: obj[key] == null ? "" : +(obj[key] * unit).toFixed(4), ...attrs,
  oninput: e => { if (e.target.value === "" || !e.target.validity.valid) return; obj[key] = +(e.target.valueAsNumber / unit).toFixed(6); changed && changed(); }
});
export const verdictCell = v => h("td", { class: v.split(" ")[0] }, { OK: "✓ OK", TIGHT: "! Tight", "TOO WEAK": "✕ Too weak" }[v]);
export const pct = v => Math.round(v * 100) + "%";
export const save = (name, text) => { const a = h("a", { href: URL.createObjectURL(new Blob([text])), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); };
export function pickFile(accept, then) { const i = h("input", { type: "file", accept, onchange: () => i.files[0] && then(i.files[0]) }); i.click(); }
