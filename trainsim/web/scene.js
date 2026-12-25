// A small 3D view: draws the simulator's shapes, with an orbiting camera.
const VS = `#version 300 es
in vec3 p; in vec3 n; uniform mat4 vp; uniform vec3 s, t; uniform vec4 q; uniform float flat_;
out vec3 N, W;
vec3 rot(vec3 v){ return v + 2.*cross(q.yzw, cross(q.yzw, v) + q.x*v); }
void main(){ W = rot(p*s) + t; N = rot(n/s);
  if(flat_ > .5) W = vec3(W.xy + vec2(-.25,-.2)*W.z, .002);
  gl_Position = vp*vec4(W,1.); }`;
const FS = `#version 300 es
precision highp float; in vec3 N, W; uniform vec3 color, eye, sky; uniform int mode; out vec4 o;
void main(){
  vec3 c = color; float d = distance(W, eye);
  if(mode == 0){ vec3 n = normalize(N); float l = max(dot(n, normalize(vec3(.35,.28,1.))), 0.);
    c = color*(.5 + .25*n.z*.5 + .55*l); }
  if(mode == 1){ vec2 g = abs(fract(W.xy*2. - .5) - .5)/fwidth(W.xy*2.); vec2 m = abs(fract(W.xy*.5 - .5) - .5)/fwidth(W.xy*.5);
    c = mix(color, color*.86, 1. - min(min(g.x, g.y), 1.)); c = mix(c, color*.7, 1. - min(min(m.x, m.y), 1.)); }
  o = vec4(mix(c, sky, mode == 3 ? 0. : smoothstep(6., 40., d)), 1.); }`;

function mesh(kind) { // unit shapes, as triangles: position then normal
  const v = [], put = (p, n) => v.push(...p, ...n);
  const quad = (a, b, c, d, n) => { for (const [p, i] of [[a, 0], [b, 1], [c, 2], [a, 0], [c, 2], [d, 3]]) put(p, n[i] || n[0]); };
  if (kind === "box") for (let a = 0; a < 3; a++) for (const s of [-1, 1]) {
    const f = (u, w) => { const p = [0, 0, 0]; p[a] = s; p[(a + 1) % 3] = u; p[(a + 2) % 3] = w; return p; };
    const n = [0, 0, 0]; n[a] = s; quad(f(-1, -1), f(1, -1), f(1, 1), f(-1, 1), [n]);
  }
  const K = 24, ring = i => [Math.cos(i * 2 * Math.PI / K), Math.sin(i * 2 * Math.PI / K)];
  if (kind === "tube" || kind === "cylinder") for (let i = 0; i < K; i++) {
    const [a, b] = ring(i), [c, d] = ring(i + 1);
    quad([a, b, -1], [c, d, -1], [c, d, 1], [a, b, 1], [[a, b, 0], [c, d, 0], [c, d, 0], [a, b, 0]]);
    if (kind === "cylinder") for (const z of [-1, 1]) for (const p of [[0, 0, z], [a, b, z], [c, d, z]]) put(p, [0, 0, z]);
  }
  if (kind === "sphere") for (let j = 0; j < 12; j++) for (let i = 0; i < K; i++) {
    const f = (i, j) => { const t = j * Math.PI / 12, [x, y] = ring(i); return [Math.sin(t) * x, Math.sin(t) * y, Math.cos(t)]; };
    const a = f(i, j), b = f(i + 1, j), c = f(i + 1, j + 1), d = f(i, j + 1); quad(a, b, c, d, [a, b, c, d]);
  }
  return new Float32Array(v);
}

export class Scene {
  constructor(canvas) {
    this.canvas = canvas; this.shapes = []; this.poses = []; this.marks = [];
    this.az = 2.3; this.el = 0.35; this.dist = 2; this.at = [0, 0, 0.2]; this.colors = {};
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true });
    if (!gl) { canvas.replaceWith(Object.assign(document.createElement("p"), { textContent: "This browser can't show 3D (WebGL 2 is off)." })); return; }
    const pr = this.pr = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(pr, s);
    }
    gl.linkProgram(pr); gl.useProgram(pr); gl.enable(gl.DEPTH_TEST);
    this.u = Object.fromEntries(["vp", "s", "t", "q", "flat_", "color", "eye", "sky", "mode"].map(k => [k, gl.getUniformLocation(pr, k)]));
    this.m = {};
    for (const k of ["box", "tube", "cylinder", "sphere"]) {
      const data = mesh(k), vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      ["p", "n"].forEach((a, i) => { const l = gl.getAttribLocation(pr, a); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 24, i * 12); });
      this.m[k] = [vao, data.length / 6];
    }
    let drag = null;
    canvas.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => { if (!drag) return; this.turn((drag[0] - e.clientX) * .008, (e.clientY - drag[1]) * .006); drag = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", () => drag = null);
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * .001)); }, { passive: false });
    canvas.tabIndex = 0;
    canvas.addEventListener("keydown", e => {
      const k = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key];
      if (k) { e.preventDefault(); this.turn(...k); } else if (e.key === "+" || e.key === "=") this.zoom(.9); else if (e.key === "-") this.zoom(1.1);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }
  turn(a, e) { this.az += a; this.el = Math.min(1.5, Math.max(.05, this.el + e)); this.draw(); }
  zoom(f) { this.dist = Math.min(30, Math.max(.2, this.dist * f)); this.draw(); }
  draw() { if (this.gl && !this.queued) { this.queued = true; requestAnimationFrame(() => { this.queued = false; this.render(); }); } }
  render() {
    const { gl, u, canvas } = this, r = Math.min(devicePixelRatio, 2), w = canvas.clientWidth * r | 0, h = canvas.clientHeight * r | 0;
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const dark = matchMedia("(prefers-color-scheme: dark)").matches, sky = dark ? [.10, .115, .14] : [.90, .93, .96], floor = dark ? [.20, .22, .25] : [.80, .83, .86];
    gl.viewport(0, 0, w, h); gl.clearColor(...sky, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const ce = Math.cos(this.el), b = [ce * Math.cos(this.az), ce * Math.sin(this.az), Math.sin(this.el)], eye = this.at.map((v, i) => v + b[i] * this.dist);
    const x = [-Math.sin(this.az), Math.cos(this.az), 0], y = [b[1] * x[2] - b[2] * x[1], b[2] * x[0] - b[0] * x[2], b[0] * x[1] - b[1] * x[0]];
    const dot = v => -(v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2]), f = 2.2, a = f * h / w, n = .03, F = 100, A = -(F + n) / (F - n), B = -2 * F * n / (F - n), d = dot(b);
    gl.uniformMatrix4fv(u.vp, false, [a * x[0], f * y[0], A * b[0], -b[0], a * x[1], f * y[1], A * b[1], -b[1], a * x[2], f * y[2], A * b[2], -b[2], a * dot(x), f * dot(y), A * d + B, -d]);
    gl.uniform3fv(u.eye, eye); gl.uniform3fv(u.sky, sky);
    const put = (kind, s, t, q, color, mode, flat = 0) => {
      const [vao, count] = this.m[kind]; gl.bindVertexArray(vao); gl.uniform3fv(u.s, s); gl.uniform3fv(u.t, t); gl.uniform4fv(u.q, q);
      gl.uniform3fv(u.color, color); gl.uniform1i(u.mode, mode); gl.uniform1f(u.flat_, flat); gl.drawArrays(gl.TRIANGLES, 0, count);
    };
    put("box", [60, 60, .01], [this.at[0], this.at[1], -.0105], [1, 0, 0, 0], floor, 1);
    for (const m of this.marks) put("cylinder", [m.r, m.r, .002], [m.at[0], m.at[1], .003], [1, 0, 0, 0], m.color, 3);
    this.shapes.forEach((g, i) => {
      const t = this.poses.slice(i * 7, i * 7 + 3), q = this.poses.slice(i * 7 + 3, i * 7 + 7);
      if (t.length < 3 || t[2] < -10 || t[2] > 20) return;  // parked out of the way
      const [r, l] = g.size, color = this.colors[g.name] || g.color, all = (mode, c, flat) => {
        if (g.type === 6) put("box", g.size, t, q, c, mode, flat);
        else if (g.type === 2) put("sphere", [r, r, r], t, q, c, mode, flat);
        else if (g.type === 5) put("cylinder", [r, r, l], t, q, c, mode, flat);
        else if (g.type === 3) {
          put("tube", [r, r, l], t, q, c, mode, flat);
          const ax = [2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)];
          for (const s of [-1, 1]) put("sphere", [r, r, r], t.map((v, k) => v + s * l * ax[k]), q, c, mode, flat);
        }
      };
      all(0, color, 0);
      if (!g.name.startsWith("step")) all(2, floor.map(v => v * .72), 1);
    });
  }
}
