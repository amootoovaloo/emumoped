// The method in three beats, on a canvas of 16:10: compress, emulate, sample. About 12 s a loop.
// The canvas tells its page which step it shows, with an "em-beat" event (0 to 3: compress,
// emulate, sample, evidence), so that the page can light the step up.
// Everything is computed here: a Gaussian Process on the points drawn, and the contours of a
// curved posterior. It pauses off-screen, and shows its last frame if motion is reduced.

const palette = { // one light palette, for the light and the dark theme of the page alike
  paper: "#fdfcf9",
  paperEdge: "#f2f0ea",
  teal: "#0f9d8a",
  amber: "#e08a12",
  text: "#2a3230",
  dots: "rgba(42, 50, 48, 0.55)",
  band: "rgba(15, 157, 138, 0.14)",
  outer: "rgba(15, 157, 138, 0.22)",
  inner: "rgba(15, 157, 138, 0.55)",
  dashed: "#1c2321",
};
const loop = 12.4; // seconds
const beats = { compress: [0, 3.6], emulate: [3.6, 7.9], sample: [7.9, 12.0] };

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
const ease = (x) => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2; };
const within = (t, [a, b]) => (t - a) / (b - a);

function random(seed) { // a small reproducible generator, so that every loop is the same
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
const rand = random(7);
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

// --- beat 1: many noisy numbers fall into one bead per parameter ---------------------------
const truth = (x) => 0.55 * Math.sin(2 * Math.PI * (1.05 * x) + 0.5) + 0.22 * Math.sin(2 * Math.PI * 2.2 * x + 1.4);
const beads = 6;
const dots = Array.from({ length: 168 }, (_, i) => {
  const x = rand();
  return { x, y: truth(x) + 0.28 * gauss(), bead: i % beads, delay: 0.25 + 1.1 * rand() };
});

// --- beat 2: a Gaussian Process learns the curve, one run at a time -----------------------
const runs = [0.5, 0.16, 0.84, 0.33, 0.67, 0.04, 0.96, 0.42, 0.58, 0.25, 0.75];
const scale = 0.105; // length scale of the kernel, in units of the axis
const kernel = (a, b) => Math.exp(-((a - b) ** 2) / (2 * scale * scale));

function gp(n, grid) { // mean and standard deviation on the grid, from the first n runs
  const xs = runs.slice(0, n), ys = xs.map(truth);
  if (n === 0) return grid.map(() => [0, 1]);
  const K = xs.map((a, i) => xs.map((b, j) => kernel(a, b) + (i === j ? 1e-6 : 0)));
  const L = K.map(() => new Array(n).fill(0)); // Cholesky
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = K[i][j];
    for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
  }
  const solve = (b) => { // (L L^T)^{-1} b, and L^{-1} b
    const z = b.slice();
    for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) z[i] -= L[i][k] * z[k]; z[i] /= L[i][i]; }
    const w = z.slice();
    for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) w[i] -= L[k][i] * w[k]; w[i] /= L[i][i]; }
    return [w, z];
  };
  const [alpha] = solve(ys);
  return grid.map((x) => {
    const k = xs.map((a) => kernel(a, x));
    const [, v] = solve(k);
    const mean = k.reduce((s, ki, i) => s + ki * alpha[i], 0);
    return [mean, Math.sqrt(Math.max(1 - v.reduce((s, vi) => s + vi * vi, 0), 0))];
  });
}
const grid = Array.from({ length: 181 }, (_, i) => i / 180);
const states = runs.map((_, n) => gp(n, grid)).concat([gp(runs.length, grid)]);

// --- beat 3: walkers settle into a curved posterior, and the exact one lands on it --------
const bend = 0.32;
const banana = (u, v) => [u, v + bend * (u * u - 1)]; // a Gaussian, curved, as a degeneracy
function contour(radius) {
  return Array.from({ length: 241 }, (_, i) => {
    const a = (2 * Math.PI * i) / 240;
    return banana(radius * Math.cos(a), 0.45 * radius * Math.sin(a));
  });
}
const levels = [contour(2.45), contour(1.52)]; // 95% and 68% of a Gaussian in two dimensions
const outer = levels[0].reduce(([x0, x1, y0, y1], [x, y]) =>
  [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y)], [Infinity, -Infinity, Infinity, -Infinity]);
const walkers = Array.from({ length: 90 }, () => {
  let u, v;
  do { [u, v] = [gauss(), gauss()]; } while (u * u + v * v > 2.3 * 2.3); // inside the 95% contour
  v *= 0.45;
  return { target: banana(u, v), start: [0.12 * gauss(), 0.12 * gauss()], jitter: rand() * 6.28, delay: 0.4 * rand() };
});

// --- drawing --------------------------------------------------------------------------------
export function mount(canvas, still = null, changes = {}) {
  // still: draw only the frame at that time, in seconds (also when motion is reduced);
  // changes: colours to replace, such as { paper: "#ffffff", paperEdge: "#ffffff" } for a white page
  const colours = { ...palette, ...changes };
  const context = canvas.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let width = 0, height = 0, visible = true, start = performance.now(), paused = 0, shown = -1;

  function resize() {
    const ratio = window.devicePixelRatio || 1;
    width = canvas.clientWidth; height = canvas.clientHeight;
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  const box = () => { // the drawing area, inside margins
    const left = 0, right = width, top = height * 0.12, bottom = height * 0.74; // edge to edge
    return { left, right, top, bottom, x: (u) => left + u * (right - left), y: (v) => (top + bottom) / 2 - v * (bottom - top) * 0.58 };
  };

  function caption(parts, alpha) { // parts: text, or [text] for italic (a symbol), centred
    if (alpha <= 0) return;
    const size = Math.max(13, Math.min(width * 0.024, height * 0.052));
    const font = (italic) => `${italic ? "italic " : ""}500 ${size}px "Source Sans 3", system-ui, sans-serif`;
    const pieces = parts.map((part) => (Array.isArray(part) ? [part[0], true] : [part, false]));
    const widths = pieces.map(([text, italic]) => { context.font = font(italic); return context.measureText(text).width; });
    let x = width / 2 - widths.reduce((a, b) => a + b, 0) / 2;
    context.save();
    context.globalAlpha = alpha;
    context.fillStyle = colours.text;
    context.textBaseline = "alphabetic";
    pieces.forEach(([text, italic], i) => { context.font = font(italic); context.fillText(text, x, height * 0.9); x += widths[i]; });
    context.restore();
  }

  function glow(x, y, r, colour, blur) {
    context.save();
    context.shadowColor = colour; context.shadowBlur = blur;
    context.fillStyle = colour;
    context.beginPath(); context.arc(x, y, r, 0, 2 * Math.PI); context.fill();
    context.restore();
  }

  function drawCompress(p, fade) {
    const b = box();
    const beadX = (i) => width / 2 + (i - (beads - 1) / 2) * Math.min(56, width * 0.06);
    const beadY = height * 0.45;
    let gathered = new Array(beads).fill(0);
    for (const d of dots) {
      const q = ease((p * 3.6 - d.delay) / 1.5);
      gathered[d.bead] += q;
      const x = b.x(d.x) + (beadX(d.bead) - b.x(d.x)) * q;
      const y = b.y(d.y) + (beadY - b.y(d.y)) * q;
      context.globalAlpha = fade * (1 - q) * 0.75;
      context.fillStyle = colours.dots;
      context.beginPath(); context.arc(x, y, Math.max(1.4, height * 0.007), 0, 2 * Math.PI); context.fill();
    }
    context.globalAlpha = 1;
    const per = dots.length / beads;
    gathered.forEach((g, i) => {
      const s = smooth(g / per);
      if (s > 0.01) glow(beadX(i), beadY, height * 0.03 * (0.4 + 0.6 * s), colours.teal, 10 * s * fade);
    });
    caption([["N"], " noisy data → ", ["p"], " numbers, one per parameter (", ["N"], " ≫ ", ["p"], ")"],
            fade * smooth((p - 0.35) * 4));
  }

  function curve(points, b, colour, lineWidth, blur) {
    context.save();
    context.strokeStyle = colour; context.lineWidth = lineWidth; context.lineJoin = "round";
    context.shadowColor = colour; context.shadowBlur = blur;
    context.beginPath();
    points.forEach(([x, y], i) => (i ? context.lineTo(b.x(x), b.y(y)) : context.moveTo(b.x(x), b.y(y))));
    context.stroke();
    context.restore();
  }

  function drawEmulate(p, fade) {
    const b = box();
    const progress = clamp(p * 1.12) * runs.length; // the runs appear one by one
    const n = Math.floor(progress), f = smooth(progress - n);
    const from = states[n], to = states[Math.min(n + 1, states.length - 1)];
    const now = grid.map((x, i) => [x, from[i][0] + (to[i][0] - from[i][0]) * f, from[i][1] + (to[i][1] - from[i][1]) * f]);
    context.globalAlpha = fade;
    context.fillStyle = colours.band; // the band: two standard deviations
    context.beginPath();
    now.forEach(([x, m, s], i) => (i ? context.lineTo(b.x(x), b.y(m + 2 * s * 0.4)) : context.moveTo(b.x(x), b.y(m + 2 * s * 0.4))));
    for (let i = now.length - 1; i >= 0; i--) context.lineTo(b.x(now[i][0]), b.y(now[i][1] - 2 * now[i][2] * 0.4));
    context.fill();
    curve(now.map(([x, m]) => [x, m]), b, colours.teal, Math.max(2, height * 0.009), 6);
    runs.forEach((x, i) => {
      const a = smooth(progress - i);
      if (a > 0) glow(b.x(x), b.y(truth(x)), height * 0.016 * a, colours.amber, 6 * a);
    });
    context.globalAlpha = 1;
    caption(["a few hundred runs of the model → a Gaussian Process"], fade * smooth((p - 0.1) * 4));
  }

  function path(points, b2) {
    context.beginPath();
    points.forEach(([x, y], i) => (i ? context.lineTo(b2.x(x), b2.y(y)) : context.moveTo(b2.x(x), b2.y(y))));
    context.closePath();
  }

  function drawSample(p, fade) {
    // the outer contour fills the middle of the frame, above the caption
    const [x0, x1, y0, y1] = outer, top = height * 0.1, bottom = height * 0.76;
    const unit = Math.min((bottom - top) / (y1 - y0), (width * 0.42) / (x1 - x0));
    const b2 = { x: (u) => width / 2 + (u - (x0 + x1) / 2) * unit, y: (v) => (top + bottom) / 2 - (v - (y0 + y1) / 2) * unit };
    const settle = ease(p * 1.6);
    context.globalAlpha = fade * smooth((p - 0.3) * 3);
    context.fillStyle = colours.outer; path(levels[0], b2); context.fill();
    context.fillStyle = colours.inner; path(levels[1], b2); context.fill();
    for (const w of walkers) {
      const q = ease((settle - w.delay) / (1 - w.delay));
      const wobble = 0.05 * (1 - q) * Math.sin(p * 30 + w.jitter);
      const x = w.start[0] + (w.target[0] - w.start[0]) * q + wobble;
      const y = w.start[1] + (w.target[1] - w.start[1]) * q - wobble;
      context.globalAlpha = fade * (1 - 0.6 * smooth((p - 0.55) * 3));
      glow(b2.x(x), b2.y(y), Math.max(1.6, height * 0.008), colours.amber, 3);
    }
    const draw = smooth((p - 0.55) * 2.6); // the exact posterior, dashed, drawn on top
    if (draw > 0) {
      context.save();
      context.globalAlpha = fade;
      context.strokeStyle = colours.dashed; context.lineWidth = 1.6; context.setLineDash([6, 5]);
      for (const level of levels) {
        const k = Math.max(2, Math.round(level.length * draw));
        context.beginPath();
        level.slice(0, k).forEach(([x, y], i) => (i ? context.lineTo(b2.x(x), b2.y(y)) : context.moveTo(b2.x(x), b2.y(y))));
        context.stroke();
      }
      context.restore();
    }
    context.globalAlpha = 1;
    caption(["the emulator's posterior (filled) is the exact model's (dashed)"], fade * smooth((p - 0.1) * 4));
  }

  function frame(t) {
    context.clearRect(0, 0, width, height);
    const background = context.createLinearGradient(0, 0, width, height);
    background.addColorStop(0, colours.paper); background.addColorStop(1, colours.paperEdge);
    context.fillStyle = background; context.fillRect(0, 0, width, height);
    const fadeIn = (beat, edge = 0.35) => {
      const [a, b] = beats[beat];
      return smooth((t - a) / edge) * smooth((b - t) / edge);
    };
    if (t < beats.compress[1]) drawCompress(within(t, beats.compress), fadeIn("compress"));
    else if (t < beats.emulate[1]) drawEmulate(within(t, beats.emulate), fadeIn("emulate"));
    else if (t < beats.sample[1]) drawSample(within(t, beats.sample), fadeIn("sample"));
    // which step is shown: the evidence follows from the samples, at the end of the last beat
    const step = t < beats.compress[1] ? 0 : t < beats.emulate[1] ? 1 : within(t, beats.sample) < 0.72 ? 2 : 3;
    if (step !== shown) { shown = step; canvas.dispatchEvent(new CustomEvent("em-beat", { detail: step })); }
  }

  function tick(now) {
    if (visible && !document.hidden) frame(((now - start) / 1000) % loop);
    requestAnimationFrame(tick);
  }

  resize();
  window.addEventListener("resize", resize);
  if (still !== null || reduced) {
    const draw = () => frame(still ?? beats.sample[1] - 0.4);
    draw();
    window.addEventListener("resize", draw);
    return;
  }
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting && visible) paused = performance.now();
    if (entry.isIntersecting && !visible) start += performance.now() - paused; // resume where it was
    visible = entry.isIntersecting;
  }).observe(canvas);
  requestAnimationFrame(tick);
}
