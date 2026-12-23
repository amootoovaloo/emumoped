// The interactive figure of the landing page: a Gaussian Process learning one MOPED coefficient
// of JLA as a function of Omega_m, from a few runs of the exact model. The numbers come from
// tools/make_docs_data.py (demo.json); this file only draws them.

const NS = "http://www.w3.org/2000/svg";
const W = 720, H = 520, M = { left: 70, right: 20, top: 22, bottom: 52 }, GAP = 34, SPLIT = 0.62;

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function scale(domain, range) {
  const [d0, d1] = domain, [r0, r1] = range;
  return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
}

function ticks(lo, hi, count) {
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / count)));
  const nice = [1, 2, 5, 10].map((m) => m * step).find((s) => (hi - lo) / s <= count) ?? step * 10;
  const out = [];
  for (let v = Math.ceil(lo / nice) * nice; v <= hi + 1e-12; v += nice) out.push(+v.toFixed(10));
  return out;
}

function percent(error) {
  const p = 100 * error;
  return p >= 10 ? `${p.toFixed(0)}%` : p >= 1 ? `${p.toFixed(1)}%` : `${p.toFixed(2)}%`;
}

export async function mount(host, base) {
  const data = await fetch(`${base}/demo.json`).then((r) => r.json());
  const { grid, exact, frames } = data;
  const yLo = Math.min(...exact), yHi = Math.max(...exact), pad = 0.08 * (yHi - yLo);
  const top = { y0: M.top, y1: M.top + SPLIT * (H - M.top - M.bottom - GAP) };
  const low = { y0: top.y1 + GAP, y1: H - M.bottom };
  const px = scale([grid[0], grid[grid.length - 1]], [M.left, W - M.right]);
  const py = scale([yLo - pad, yHi + pad], [top.y1, top.y0]);
  const errorRange = 1.5;  // in units of the noise of the compressed data
  const pe = scale([-errorRange, errorRange], [low.y1, low.y0]);

  host.innerHTML = "";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "A Gaussian Process learning a MOPED coefficient of JLA from a few runs of the exact model" }, host);
  const defs = el("defs", {}, svg);
  for (const [id, panel] of [["em-clip-top", top], ["em-clip-low", low]]) {
    el("rect", { x: M.left, y: panel.y0, width: W - M.left - M.right, height: panel.y1 - panel.y0 }, el("clipPath", { id }, defs));
  }

  const axes = el("g", { class: "axes" }, svg);
  const yTicks = (panel, values, f) => {
    for (const v of values) {
      el("line", { x1: M.left - 5, x2: M.left, y1: f(v), y2: f(v) }, axes);
      el("text", { x: M.left - 9, y: f(v) + 4, "text-anchor": "end" }, axes).textContent = v;
    }
    el("rect", { class: "frame", x: M.left, y: panel.y0, width: W - M.left - M.right, height: panel.y1 - panel.y0 }, axes);
  };
  yTicks(top, ticks(yLo - pad, yHi + pad, 4), py);
  yTicks(low, [-1, 0, 1], pe);
  for (const v of ticks(grid[0], grid[grid.length - 1], 6)) {
    el("line", { x1: px(v), x2: px(v), y1: low.y1, y2: low.y1 + 5 }, axes);
    el("text", { x: px(v), y: low.y1 + 20, "text-anchor": "middle" }, axes).textContent = v;
  }
  const xLabel = el("text", { class: "label", x: (M.left + W - M.right) / 2, y: H - 10, "text-anchor": "middle" }, axes);
  xLabel.innerHTML = 'Ω<tspan baseline-shift="sub" font-size="12">m</tspan>';
  const yLabel = (panel, text) => {
    const y = (panel.y0 + panel.y1) / 2;
    el("text", { class: "label", x: 18, y, "text-anchor": "middle", transform: `rotate(-90 18 ${y})` }, axes).textContent = text;
  };
  yLabel(top, `coefficient y${data.coefficient + 1}`);
  yLabel(low, "error / noise");

  const upperPlot = el("g", { "clip-path": "url(#em-clip-top)" }, svg);
  const band = el("path", { class: "band" }, upperPlot);
  const exactLine = el("path", { class: "exact" }, upperPlot);
  const meanLine = el("path", { class: "mean" }, upperPlot);
  const points = el("g", { class: "points" }, upperPlot);
  exactLine.setAttribute("d", grid.map((x, i) => `${i ? "L" : "M"}${px(x).toFixed(1)},${py(exact[i]).toFixed(1)}`).join(""));

  const lowerPlot = el("g", { "clip-path": "url(#em-clip-low)" }, svg);
  el("rect", { class: "noise", x: M.left, y: pe(1), width: W - M.left - M.right, height: pe(-1) - pe(1) }, lowerPlot);
  el("text", { class: "noise-label", x: W - M.right - 8, y: pe(1) + 15, "text-anchor": "end" }, lowerPlot).textContent = "the noise of the data (±1)";
  el("line", { class: "zero", x1: M.left, x2: W - M.right, y1: pe(0), y2: pe(0) }, lowerPlot);
  const errorBand = el("path", { class: "band" }, lowerPlot);
  const errorLine = el("path", { class: "mean" }, lowerPlot);
  const errorPoints = el("g", { class: "points" }, lowerPlot);

  const bar = document.createElement("div");
  bar.className = "em-demo-bar";
  bar.innerHTML = `<label>Runs of the exact model <input type="range" min="0" max="${frames.length - 1}" value="0" step="1"></label>
                   <span class="em-demo-readout"></span>`;
  host.appendChild(bar);
  const legend = document.createElement("div");
  legend.className = "em-demo-legend";
  legend.innerHTML = '<span><i class="exact"></i>exact model</span><span><i class="mean"></i>emulator</span>' +
                     '<span><i class="band"></i>its uncertainty (2σ)</span><span><i class="point"></i>training runs</span>';
  host.appendChild(legend);
  const slider = bar.querySelector("input"), readout = bar.querySelector(".em-demo-readout");

  const curve = (values, f) => grid.map((x, i) => `${i ? "L" : "M"}${px(x).toFixed(1)},${f(values[i]).toFixed(1)}`).join("");
  const area = (lowerValues, upperValues, f) =>
    curve(upperValues, f) + grid.map((x, i) => `L${px(x).toFixed(1)},${f(lowerValues[i]).toFixed(1)}`).reverse().join("") + "Z";

  function show(k) {
    const f = frames[k];
    const error = f.mean.map((m, i) => m - exact[i]);
    band.setAttribute("d", area(f.mean.map((m, i) => m - 2 * f.sd[i]), f.mean.map((m, i) => m + 2 * f.sd[i]), py));
    meanLine.setAttribute("d", curve(f.mean, py));
    errorBand.setAttribute("d", area(error.map((e, i) => e - 2 * f.sd[i]), error.map((e, i) => e + 2 * f.sd[i]), pe));
    errorLine.setAttribute("d", curve(error, pe));
    points.innerHTML = "";
    errorPoints.innerHTML = "";
    f.x.forEach((x, i) => {
      el("circle", { cx: px(x), cy: py(f.y[i]), r: 5.5 }, points);
      el("circle", { cx: px(x), cy: pe(0), r: 4 }, errorPoints);
    });
    readout.innerHTML = `<b>${f.n}</b> runs · largest error <b>${percent(f.error)}</b> of the noise`;
    slider.value = String(k);
  }
  slider.addEventListener("input", () => { stop(); show(Number(slider.value)); });

  let timer = null;
  function stop() { if (timer) clearInterval(timer); timer = null; }
  function play() {
    stop();
    let k = 0;
    show(k);
    timer = setInterval(() => { k += 1; if (k >= frames.length) return stop(); show(k); }, 1100);
  }
  show(0);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    let started = false;
    new IntersectionObserver((entries) => {
      if (!started && entries.some((e) => e.isIntersecting) && !document.hidden) { started = true; play(); }
    }, { threshold: 0.3 }).observe(host);
  }
}
