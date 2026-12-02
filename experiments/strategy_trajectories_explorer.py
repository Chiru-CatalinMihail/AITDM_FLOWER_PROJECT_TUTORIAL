"""Interactive version of the strategy-trajectory figures: PC1 x PC2 of the
server's weights, with the round t on a slider (or the arrow keys),
and below it the same curves in 3D (PC1, PC2, PC3), rotated with the mouse.

    python experiments/strategy_trajectories_explorer.py

Reads outputs/strategy_trajectories/projection_<base>.json (written by
plot_strategy_trajectories.py, one per base run) and writes ONE self-contained
page, docs/visualisations/strategy_trajectories_explorer.html: the data is embedded, so it
opens straight from disk in any browser, no server and no installation needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORDER = ["fedavg", "fedavgm", "fedprox", "fedadam", "fedyogi"]


def compact(value, digits: int = 4):
    """Round every float (the page stays small)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [compact(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: compact(v, digits) for k, v in value.items()}
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/strategy_trajectories")
    parser.add_argument("--html", type=Path,
                        default=REPO_ROOT / "docs/visualisations/strategy_trajectories_explorer.html")
    args = parser.parse_args()

    files = {p.stem.removeprefix("projection_"): p for p in args.out.glob("projection_*.json")}
    if not files:
        raise SystemExit(f"No projection_<base>.json in {args.out}: "
                         "run experiments/plot_strategy_trajectories.py first.")
    data = {b: compact(json.loads(files[b].read_text()))
            for b in sorted(files, key=lambda b: ORDER.index(b) if b in ORDER else 99)}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(html)
    print(f"saved {args.html} ({len(html) / 1e6:.1f} MB), bases: {', '.join(data)}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Strategy trajectories explorer</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-0: #f6f6f4; --surface-1: #ffffff; --border: #e2e2de;
  --text-primary: #191919; --text-secondary: #666666; --grid: #ececea;
  --fedavg: #257de0; --fedprox: #00b894; --fedavgm: #ec4647;
  --fedadam: #6a4ce2; --fedyogi: #f47230; --start: #8a8a8a;
  --accent: #257de0;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-0: #121212; --surface-1: #191919; --border: #2e2e2e;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626;
    --fedavg: #338ced; --fedprox: #00a888; --fedavgm: #eb6263;
    --fedadam: #9887ef; --fedyogi: #e76624; --start: #8a8a8a; --accent: #338ced;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --surface-0: #121212; --surface-1: #191919; --border: #2e2e2e;
  --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626;
  --fedavg: #338ced; --fedprox: #00a888; --fedavgm: #eb6263;
  --fedadam: #9887ef; --fedyogi: #e76624; --start: #8a8a8a; --accent: #338ced;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root {
  min-height: 100vh; background: var(--surface-0); color: var(--text-primary);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  padding: 28px 20px 40px;
}
.wrap { max-width: 1180px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 6px; font-weight: 650; letter-spacing: -0.01em; }
.lede { color: var(--text-secondary); margin: 0 0 18px; max-width: 80ch; }
.controls {
  display: flex; flex-wrap: wrap; gap: 14px 22px; align-items: center;
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  padding: 12px 16px; margin-bottom: 14px;
}
.group { display: flex; align-items: center; gap: 8px; }
.group > span { color: var(--text-secondary); font-size: 12px; text-transform: uppercase;
  letter-spacing: 0.05em; }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.seg button {
  border: 0; background: transparent; color: var(--text-primary); padding: 6px 12px;
  font: inherit; cursor: pointer;
}
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--accent); color: #fff; }
.time { flex: 1 1 340px; display: flex; align-items: center; gap: 10px; }
.time input { flex: 1; accent-color: var(--accent); }
.play {
  width: 34px; height: 34px; border-radius: 50%; border: 1px solid var(--border);
  background: var(--surface-1); color: var(--text-primary); cursor: pointer; font-size: 13px;
}
.tval { font-variant-numeric: tabular-nums; min-width: 9ch; font-weight: 600; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 14px; }
@media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; }
.card h2 { font-size: 14px; margin: 0 0 2px; font-weight: 600; }
.card .sub { color: var(--text-secondary); font-size: 12.5px; margin: 0 0 8px; }
svg { display: block; width: 100%; height: auto; user-select: none; }
.axis, .tick { fill: var(--text-secondary); font-size: 11px; }
.axis { font-size: 12px; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.zero { stroke: var(--text-secondary); stroke-opacity: 0.35; stroke-dasharray: 2 3; }
.label { font-size: 12px; fill: var(--text-primary); paint-order: stroke;
  stroke: var(--surface-1); stroke-width: 3px; stroke-linejoin: round; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 10px; font-size: 12.5px; }
.legend label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
.legend input { margin: 0; accent-color: var(--accent); }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 4px; text-align: right; border-bottom: 1px solid var(--border); }
th { color: var(--text-secondary); font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
.sw { display: inline-block; width: 18px; height: 0; border-top: 2px solid; vertical-align: middle;
  margin-right: 6px; }
.sw.dash { border-top-style: dashed; }
.note { color: var(--text-secondary); font-size: 12px; margin-top: 10px; }
.tip {
  position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 12px;
  box-shadow: 0 4px 16px rgba(0,0,0,.12); opacity: 0; transition: opacity .08s; z-index: 5;
  font-variant-numeric: tabular-nums;
}
.tip b { font-weight: 600; }
.head { display: flex; gap: 16px; align-items: flex-start; justify-content: space-between; }
.head .seg { flex: none; font-size: 12.5px; }
.zoombox { fill: var(--accent); fill-opacity: 0.08; stroke: var(--accent); stroke-width: 1;
  stroke-dasharray: 4 3; pointer-events: none; }
.zr { border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary);
  border-radius: 8px; padding: 3px 10px; font: inherit; font-size: 12.5px; cursor: pointer; flex: none; }
.zr[hidden] { display: none; }
.hint { color: var(--text-secondary); font-size: 12px; margin: 6px 0 0; }
.card3 { margin-top: 14px; }
#chart3 { cursor: grab; touch-action: none; }
#chart3.drag { cursor: grabbing; }
.axis3 { stroke: var(--text-secondary); stroke-opacity: 0.55; stroke-width: 1; }
.box3 { stroke: var(--grid); stroke-width: 1; fill: none; }
.drop { stroke-width: 1; stroke-dasharray: 2 3; stroke-opacity: 0.7; }
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap">
  <div class="head"><h1>How the server's weights move: FedAvg, FedProx, FedAvgM, FedAdam, FedYogi</h1>
    <div class="seg" id="theme"><button data-v="light">Light</button><button data-v="dark">Dark</button></div></div>
  <p class="lede">Each curve is the global model of one strategy (mean of the seeds), compressed
  from all weights to 2 coordinates with <b>one</b> PCA shared by every curve. Drag the slider,
  press play, or use ← / → to move through the rounds; pinch on the touchpad to zoom. Solid: real runs.
  Dashed, lighter: at every round, the model another strategy <i>would</i> produce from the
  base run's model in one step; the base then continues with its own update.
  Below, the same curves in 3D with a third component (PC3).
  To draw the updates yourself on a server with 2 or 3 weights, open the
  <a href="fl_optimizers_playground.html" style="color:var(--accent)">optimizers playground</a>.</p>

  <div class="controls">
    <div class="group"><span>Steps from</span><div class="seg" id="base"></div></div>
    <div class="group"><span>View</span><div class="seg" id="view">
      <button data-v="absolute">Absolute</button><button data-v="relative">Minus base</button>
    </div></div>
    <div class="group"><span>Path</span><div class="seg" id="trail">
      <button data-v="ghost">Whole, faded</button><button data-v="sofar">Up to t</button>
    </div></div>
    <div class="time">
      <button class="play" id="play" aria-label="Play">&#9654;</button>
      <input type="range" id="t" min="0" value="0" aria-label="Round">
      <span class="tval" id="tval"></span>
    </div>
  </div>

  <div class="layout">
    <div class="card">
      <div class="head"><h2 id="ctitle"></h2><button class="zr" id="zr" hidden>Reset zoom</button></div>
      <p class="sub" id="csub"></p>
      <svg id="chart" viewBox="0 0 760 520" role="img" aria-label="PC1 against PC2"></svg>
      <div class="legend" id="legend"></div>
      <p class="hint">Zoom: pinch on the touchpad (or Ctrl + wheel) where you want to zoom in or out; over an axis, only that axis. Once zoomed, scroll to pan. Also: drag a box to zoom into it, drag an axis to pan it, double-click to reset. Rounds: ← / → (Shift: 10 at a time), Home / End.</p>
    </div>
    <div class="card">
      <h2>At round <span id="tval2"></span></h2>
      <p class="sub">Mean over seeds. Distance: L2 over all weights, to the base model of
      the same round (no projection).</p>
      <table id="table"></table>
      <h2 style="margin-top:16px">Final test set</h2>
      <p class="sub">Evaluated once, after the last round (mean &plusmn; std).</p>
      <table id="test"></table>
      <p class="note" id="explained"></p>
    </div>
  </div>

  <div class="card card3" id="card3">
    <div class="head"><div><h2 id="ctitle3"></h2><p class="sub" id="csub3"></p></div>
      <div style="display:flex; gap:10px; flex-wrap:wrap; justify-content:flex-end">
        <div class="seg" id="scale3"><button data-v="fit">Fit each axis</button><button data-v="true">True proportions</button></div>
        <div class="seg" id="cam3"><button data-v="3d">3D</button><button data-v="top">Top view</button><button data-v="proj">2D from this angle</button></div>
      </div></div>
    <svg id="chart3" viewBox="0 0 1140 620" role="img" aria-label="PC1, PC2 and PC3 in 3D"></svg>
    <div class="time" style="margin-top:6px">
      <button class="play" id="play3" aria-label="Play">&#9654;</button>
      <input type="range" id="t3" min="0" value="0" aria-label="Round">
      <span class="tval" id="tval3"></span>
    </div>
    <p class="note" id="explained3"></p>
  </div>
</div>
<div class="tip" id="tip"></div>
</div>
<script>
const DATA = /*DATA*/null;
const NAMES = {fedavg: "FedAvg", fedprox: "FedProx", fedavgm: "FedAvgM", fedadam: "FedAdam",
               fedyogi: "FedYogi"};
const ORDER = ["fedavg", "fedprox", "fedavgm", "fedadam", "fedyogi"];
const W = 760, H = 520, M = {l: 70, r: 22, t: 14, b: 44};
const state = {base: Object.keys(DATA)[0], view: "absolute", trail: "ghost", i: 0,
               hidden: new Set(), playing: null, zoom: null, scale3: "fit", yaw: -0.6, pitch: 0.42, mode3: "3d", cam: null, zoom3: null, v3: {k: 1, tx: 0, ty: 0}};
const $ = id => document.getElementById(id);
const svg = $("chart"), NS = "http://www.w3.org/2000/svg";
const color = (s, light) => light
  ? `color-mix(in oklab, var(--${s}) 50%, var(--surface-1))` : `var(--${s})`;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(lo, hi, n = 6) {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}
// same number of decimals for every tick of an axis, from its step
const fmtTicks = ts => { const st = ts.length > 1 ? Math.abs(ts[1] - ts[0]) : 1;
  const dec = Math.max(0, -Math.floor(Math.log10(st) + 1e-9) + (st / 10 ** Math.floor(Math.log10(st)) % 1 ? 1 : 0));
  return ts.map(t => t.toFixed(dec)); };

function series() {
  const d = DATA[state.base], v = d[state.view], out = [];
  for (const s of ORDER) if (v.real[s]) out.push({s, cf: false, pts: v.real[s]});
  for (const s of ORDER) if (v.counterfactual[s]) out.push({s, cf: true, pts: v.counterfactual[s]});
  return out;
}

let scale;
function draw() {
  const d = DATA[state.base], all = series(), i = state.i, base = NAMES[d.base];
  svg.textContent = "";
  // fixed extent over ALL rounds, so the axes never move while you scrub
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const {pts} of all) for (const [x, y] of pts) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const px = (x1 - x0) * 0.06 || 1, py = (y1 - y0) * 0.08 || 1;
  x0 -= px; x1 += px; y0 -= py; y1 += py;
  if (state.zoom) ({x0, x1, y0, y1} = state.zoom);
  $("zr").hidden = !state.zoom;
  const sx = x => M.l + (x - x0) / (x1 - x0) * (W - M.l - M.r);
  const sy = y => H - M.b - (y - y0) / (y1 - y0) * (H - M.t - M.b);
  scale = {sx, sy, x0, x1, y0, y1};
  const g = el("g", {}, svg);
  const xt = niceTicks(x0, x1), yt = niceTicks(y0, y1), xl = fmtTicks(xt), yl = fmtTicks(yt);
  xt.forEach((t, k) => {
    el("line", {x1: sx(t), x2: sx(t), y1: M.t, y2: H - M.b, class: "gridline"}, g);
    el("text", {x: sx(t), y: H - M.b + 16, "text-anchor": "middle", class: "tick"}, g).textContent = xl[k];
  });
  yt.forEach((t, k) => {
    el("line", {x1: M.l, x2: W - M.r, y1: sy(t), y2: sy(t), class: "gridline"}, g);
    el("text", {x: M.l - 8, y: sy(t) + 4, "text-anchor": "end", class: "tick"}, g).textContent = yl[k];
  });
  if (x0 < 0 && x1 > 0) el("line", {x1: sx(0), x2: sx(0), y1: M.t, y2: H - M.b, class: "zero"}, g);
  if (y0 < 0 && y1 > 0) el("line", {x1: M.l, x2: W - M.r, y1: sy(0), y2: sy(0), class: "zero"}, g);
  const ex = d[state.view].explained;
  el("text", {x: (M.l + W - M.r) / 2, y: H - 8, "text-anchor": "middle", class: "axis"}, svg)
    .innerHTML = `<tspan>PC1 (${(ex[0] * 100).toFixed(0)}% of variance)</tspan>`;
  el("text", {x: 14, y: (M.t + H - M.b) / 2, "text-anchor": "middle", class: "axis",
              transform: `rotate(-90 14 ${(M.t + H - M.b) / 2})`}, svg)
    .innerHTML = `<tspan>PC2 (${(ex[1] * 100).toFixed(0)}% of variance)</tspan>`;

  // everything below is clipped to the plot area (it can leave it when zoomed)
  const clip = el("clipPath", {id: "clip2d"}, el("defs", {}, svg));
  el("rect", {x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b}, clip);
  const plot = el("g", {"clip-path": "url(#clip2d)"}, svg);
  const path = (pts, a, b) => pts.slice(a, b + 1)
    .map(([x, y], k) => `${k ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
  const visible = all.filter(r => !state.hidden.has(r.s + (r.cf ? ":cf" : "")));
  // faded whole path
  if (state.trail === "ghost") for (const r of visible) {
    el("path", {d: path(r.pts, r.cf ? 1 : 0, r.pts.length - 1), fill: "none",
      stroke: color(r.s, r.cf), "stroke-width": 1.5, "stroke-opacity": 0.22,
      "stroke-dasharray": r.cf ? "5 4" : "none"}, plot);
  }
  // path up to t
  for (const r of visible) if (i >= (r.cf ? 1 : 0)) {
    el("path", {d: path(r.pts, r.cf ? 1 : 0, i), fill: "none", stroke: color(r.s, r.cf),
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": r.cf ? "5 4" : "none"}, plot);
  }
  // shared start (same initial model for every strategy)
  const st = visible.find(r => !r.cf);
  if (st) {
    el("circle", {cx: sx(st.pts[0][0]), cy: sy(st.pts[0][1]), r: 4, fill: "var(--start)",
      stroke: "var(--surface-1)", "stroke-width": 2}, plot);
  }
  // heads + direct labels (no two labels on top of each other)
  const heads = [];
  for (const r of visible) {
    if (r.cf && i === 0) continue;
    const [x, y] = r.pts[i];
    el("circle", {cx: sx(x), cy: sy(y), r: r.cf ? 4.5 : 5.5,
      fill: r.cf ? "var(--surface-1)" : color(r.s, false), stroke: r.cf ? color(r.s, true) : "var(--surface-1)",
      "stroke-width": r.cf ? 2.2 : 2}, plot);
    heads.push({x: sx(x), y: sy(y), s: r.s, cf: r.cf});
  }
  // heads closer than 12 px share ONE label (hover the point for the details)
  const groups = [];
  for (const h of heads) {
    const g2 = groups.find(gr => Math.hypot(gr.x - h.x, gr.y - h.y) < 12);
    g2 ? g2.items.push(h) : groups.push({x: h.x, y: h.y, items: [h]});
  }
  const placed = [];
  groups.sort((a, b) => a.y - b.y);
  for (const gr of groups) {
    const real = gr.items.filter(h => !h.cf).map(h => NAMES[h.s]);
    const cfs = gr.items.filter(h => h.cf).map(h => NAMES[h.s]);
    let text = real.join(", ");
    if (cfs.length) text += real.length
      ? (cfs.length > 1 ? ` + ${cfs.length} steps` : ` + ${cfs[0]} step`)
      : (cfs.length > 1 ? `${cfs.length} steps` : `${cfs[0]} step`);
    let ly = Math.min(Math.max(gr.y + 4, M.t + 10), H - M.b - 4);
    for (const p of placed) if (Math.abs(p.x - gr.x) < 110 && Math.abs(p.y - ly) < 14) ly = p.y + 14;
    placed.push({x: gr.x, y: ly});
    const right = gr.x < W - 170;
    el("text", {x: gr.x + (right ? 9 : -9), y: ly, "text-anchor": right ? "start" : "end",
      class: "label", "font-style": real.length ? "normal" : "italic"}, plot).textContent = text;
  }
  $("ctitle").textContent = state.view === "absolute"
    ? "Server weights, PC1 against PC2"
    : `Server weights minus ${base}'s of the same round`;
  $("csub").textContent = state.view === "absolute"
    ? `One PCA over all curves. Dashed: one step of another strategy from ${base}'s model.`
    : `${base} is the origin (0, 0) at every round. Dashed: how far one step of another strategy lands from ${base}'s next model.`;
  const r = d.rounds[i];
  $("tval").textContent = $("tval3").textContent = `t = ${r}`;
  $("tval2").textContent = r;
  table();
  draw3d();
}

// --- 3D view: PC1, PC2, PC3 ------------------------------------------------
// The same curves and the same PCA, with its third component. PC1 and PC2 lie in
// the floor, PC3 points up; from straight above (Top view) this is the chart above.
const svg3 = $("chart3"), W3 = 1140, H3 = 620;
const has3d = () => series().every(r => r.pts[0].length >= 3);
let proj3 = null;
function draw3d() {
  if (!has3d()) { $("card3").style.display = "none"; return; }
  const d = DATA[state.base], all = series(), i = state.i, base = NAMES[d.base];
  svg3.textContent = "";
  // fixed extent over ALL rounds (the box never moves while you scrub)
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const {pts} of all) for (const p of pts) for (let a = 0; a < 3; a++) {
    lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]);
  }
  const mid = lo.map((v, a) => (v + hi[a]) / 2);
  let half = lo.map((v, a) => (hi[a] - v) / 2 * 1.05 || 1);
  if (state.scale3 === "true") { const m = Math.max(...half); half = [m, m, m]; }
  const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  // unit-cube coordinates in [-1, 1]^3 -> rotated [x, up, depth]
  const rotU = ([a, b, c]) => {
    const x1 = a * cy - b * sy, y1 = a * sy + b * cy;
    return [x1, y1 * sp + c * cp, y1 * cp - c * sp];
  };
  // fit the rotated box in the frame (margins for the tick and axis labels)
  let bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity;
  for (const a of [-1, 1]) for (const b of [-1, 1]) for (const c of [-1, 1]) {
    const [x, u] = rotU([a, b, c]);
    bx0 = Math.min(bx0, x); bx1 = Math.max(bx1, x); by0 = Math.min(by0, u); by1 = Math.max(by1, u);
  }
  const S = Math.min((W3 - 2 * 90) / (bx1 - bx0), (H3 - 2 * 60) / (by1 - by0));
  const ox = W3 / 2 - S * (bx0 + bx1) / 2, oy = H3 / 2 + S * (by0 + by1) / 2;
  const V = state.v3;   // pinch zoom / pan of the 3D view
  const cube = q => { const [x, u, z] = rotU(q); return [V.tx + V.k * (ox + S * x), V.ty + V.k * (oy - S * u), z]; };
  const norm = p => [0, 1, 2].map(a => (p[a] - mid[a]) / half[a]);
  const P = p => cube(norm(p));
  proj3 = P;
  // flat 2D chart of this same view (the screen's right and up directions)
  if (state.mode3 === "proj")
    return drawProj(all, i, mid, half, [cy, -sy, 0], [sy * sp, cy * sp, cp], d[state.view].explained);
  // box
  const corners = [];
  for (const a of [-1, 1]) for (const b of [-1, 1]) for (const c of [-1, 1]) corners.push([a, b, c]);
  const g = el("g", {}, svg3);
  for (let u = 0; u < 8; u++) for (let v = u + 1; v < 8; v++) {
    const A = corners[u], B = corners[v];
    if (A.filter((x, k) => x !== B[k]).length !== 1) continue;
    const [x1, y1] = cube(A), [x2, y2] = cube(B);
    el("line", {x1, y1, x2, y2, class: "box3"}, g);
  }
  // the three axes from the corner nearest to the viewer, on the floor / a vertical edge
  const ex = d[state.view].explained;
  const pick = cs => cs.reduce((m, c) => cube(c)[2] < cube(m)[2] ? c : m);
  const o = pick(corners.filter(c => c[2] === -1));
  const axes = [0, 1, 2].map(a => {
    const end = o.slice(); end[a] = -o[a];
    return {a, from: o, end};
  });
  for (const {a, from, end} of axes) {
    const [x1, y1] = cube(from), [x2, y2] = cube(end);
    el("line", {x1, y1, x2, y2, class: "axis3"}, g);
    // ticks: nice values of the real coordinate along this edge
    const span = [mid[a] - half[a], mid[a] + half[a]], ts = niceTicks(span[0], span[1], 4), tl = fmtTicks(ts);
    ts.forEach((t, k) => {
      const q = from.slice(); q[a] = (t - mid[a]) / half[a];
      if (Math.abs(q[a]) > 1) return;
      const [tx, ty] = cube(q);
      // push the label away from the box centre
      const [cx0, cy0] = cube([0, 0, from[2]]);
      const dx = tx - cx0, dy = ty - cy0, n = Math.hypot(dx, dy) || 1;
      el("text", {x: tx + dx / n * 14, y: ty + dy / n * 14 + 4, "text-anchor": "middle", class: "tick"}, g)
        .textContent = tl[k];
    });
    const q = from.slice(); q[a] = 0;
    const [lx, ly] = cube(q), [cx0, cy0] = cube([0, 0, a === 2 ? 0 : from[2]]);
    const dx = lx - cx0, dy = ly - cy0, n = Math.hypot(dx, dy) || 1;
    el("text", {x: lx + dx / n * 38, y: ly + dy / n * 38 + 4, "text-anchor": "middle", class: "axis"}, g)
      .textContent = `PC${a + 1} (${(ex[a] * 100).toFixed(0)}%)`;
  }

  const path = (pts, a, b) => pts.slice(a, b + 1)
    .map((p, k) => { const [x, y] = P(p); return `${k ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`; }).join("");
  const visible = all.filter(r => !state.hidden.has(r.s + (r.cf ? ":cf" : "")));
  if (state.trail === "ghost") for (const r of visible)
    el("path", {d: path(r.pts, r.cf ? 1 : 0, r.pts.length - 1), fill: "none",
      stroke: color(r.s, r.cf), "stroke-width": 1.5, "stroke-opacity": 0.22,
      "stroke-dasharray": r.cf ? "5 4" : "none"}, svg3);
  for (const r of visible) if (i >= (r.cf ? 1 : 0))
    el("path", {d: path(r.pts, r.cf ? 1 : 0, i), fill: "none", stroke: color(r.s, r.cf),
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": r.cf ? "5 4" : "none"}, svg3);
  const st = visible.find(r => !r.cf);
  if (st) { const [x, y] = P(st.pts[0]);
    el("circle", {cx: x, cy: y, r: 4, fill: "var(--start)", stroke: "var(--surface-1)", "stroke-width": 2}, svg3); }
  // heads, with a drop line to the floor (PC1-PC2 plane) for depth
  const heads = [];
  for (const r of visible) {
    if (r.cf && i === 0) continue;
    const n = norm(r.pts[i]), [x, y, z] = cube(n), [fx, fy] = cube([n[0], n[1], -1]);
    if (!r.cf) el("line", {x1: x, y1: y, x2: fx, y2: fy, class: "drop", stroke: color(r.s, false)}, svg3);
    heads.push({x, y, z, r});
  }
  heads.sort((a, b) => b.z - a.z);   // far ones first
  for (const {x, y, r} of heads)
    el("circle", {cx: x, cy: y, r: r.cf ? 4.5 : 5.5,
      fill: r.cf ? "var(--surface-1)" : color(r.s, false), stroke: r.cf ? color(r.s, true) : "var(--surface-1)",
      "stroke-width": r.cf ? 2.2 : 2}, svg3);
  const groups = [];
  for (const h of heads) {
    const g2 = groups.find(gr => Math.hypot(gr.x - h.x, gr.y - h.y) < 12);
    g2 ? g2.items.push(h) : groups.push({x: h.x, y: h.y, items: [h]});
  }
  const placed = [];
  groups.sort((a, b) => a.y - b.y);
  for (const gr of groups) {
    const real = gr.items.filter(h => !h.r.cf).map(h => NAMES[h.r.s]);
    const cfs = gr.items.filter(h => h.r.cf).map(h => NAMES[h.r.s]);
    let text = real.join(", ");
    if (cfs.length) text += real.length
      ? (cfs.length > 1 ? ` + ${cfs.length} steps` : ` + ${cfs[0]} step`)
      : (cfs.length > 1 ? `${cfs.length} steps` : `${cfs[0]} step`);
    let ly = Math.min(Math.max(gr.y + 4, 14), H3 - 6);
    for (const p of placed) if (Math.abs(p.x - gr.x) < 110 && Math.abs(p.y - ly) < 14) ly = p.y + 14;
    placed.push({x: gr.x, y: ly});
    const right = gr.x < W3 - 170;
    el("text", {x: gr.x + (right ? 9 : -9), y: ly, "text-anchor": right ? "start" : "end",
      class: "label", "font-style": real.length ? "normal" : "italic"}, svg3).textContent = text;
  }
  $("ctitle3").textContent = state.view === "absolute"
    ? "Server weights in 3D: PC1, PC2, PC3"
    : `Server weights minus ${base}'s, in 3D: PC1, PC2, PC3`;
  $("csub3").textContent = "Same PCA as above, plus its third component (up). Drag to rotate, "
    + "pinch to zoom where the cursor is, scroll to pan once zoomed; ← / → or the slider below move through the rounds; double-click for the default angle and zoom. Thin dashed lines drop the current points to the PC1-PC2 floor.";
  $("explained3").textContent = `The 3 components keep ${((ex[0] + ex[1] + ex[2]) * 100).toFixed(0)}% of the variance of this view (PC3: ${(ex[2] * 100).toFixed(1)}%). `
    + (state.scale3 === "fit" ? "Each axis is stretched to the box, so the scales differ (see the ticks)."
                              : "Same scale on the 3 axes: the shape is the true one, but PC2 and PC3 look flat.");
}

function nearestVal(arr) {
  const d = DATA[state.base], r = d.rounds[state.i];
  let k = -1;
  d.val_rounds.forEach((vr, j) => { if (vr <= r) k = j; });
  return k < 0 ? null : arr[k];
}
function table() {
  const d = DATA[state.base], i = state.i, dist = d.relative.distance;
  let h = `<tr><th>Strategy</th><th>Val acc</th><th>Dist. run</th><th>Dist. 1 step</th></tr>`;
  for (const s of ORDER) {
    const va = nearestVal(d.val_accuracy[s]);
    const dr = s === d.base ? 0 : dist[`${s}:real`]?.[i];
    const dc = dist[`${s}:cf`]?.[i];
    h += `<tr><td><span class="sw" style="border-color:${color(s, false)}"></span>${NAMES[s]}${s === d.base ? " (base)" : ""}</td>
      <td>${va == null ? "&ndash;" : va.toFixed(3)}</td><td>${dr == null ? "&ndash;" : dr.toFixed(2)}</td>
      <td>${dc == null || i === 0 ? "&ndash;" : dc.toFixed(2)}</td></tr>`;
  }
  $("table").innerHTML = h;
  let t = `<tr><th>Strategy</th><th>Accuracy</th><th>Balanced</th></tr>`;
  const ms = a => { const m = a.reduce((x, y) => x + y, 0) / a.length;
    const sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); return `${m.toFixed(3)} &plusmn; ${sd.toFixed(3)}`; };
  for (const s of ORDER) {
    const runs = d.test[s];
    t += `<tr><td><span class="sw" style="border-color:${color(s, false)}"></span>${NAMES[s]}</td>
      <td>${ms(runs.map(x => x.accuracy))}</td><td>${ms(runs.map(x => x.balanced_accuracy))}</td></tr>`;
  }
  $("test").innerHTML = t;
  const ex = d[state.view].explained;
  $("explained").textContent = `The 2 components keep ${((ex[0] + ex[1]) * 100).toFixed(0)}% of the variance of this view; `
    + `the axes have different scales (PC1 spreads much more than PC2). Seeds: ${d.seeds.join(", ")}; `
    + `a point every ${d.rounds[1] - d.rounds[0]} rounds.`;
}

function legend() {
  const d = DATA[state.base];
  let h = "";
  for (const s of ORDER) {
    const key = s;
    h += `<label><input type="checkbox" data-k="${key}" ${state.hidden.has(key) ? "" : "checked"}>
      <span class="sw" style="border-color:${color(s, false)}"></span>${NAMES[s]}</label>`;
  }
  for (const s of d.counterfactuals) {
    const key = s + ":cf";
    h += `<label><input type="checkbox" data-k="${key}" ${state.hidden.has(key) ? "" : "checked"}>
      <span class="sw dash" style="border-color:${color(s, true)}"></span>${NAMES[s]} step from ${NAMES[d.base]}</label>`;
  }
  $("legend").innerHTML = h;
  $("legend").querySelectorAll("input").forEach(c => c.onchange = () => {
    c.checked ? state.hidden.delete(c.dataset.k) : state.hidden.add(c.dataset.k); draw();
  });
}

function seg(id, key, onset) {
  const box = $(id);
  const sync = () => box.querySelectorAll("button").forEach(b =>
    b.setAttribute("aria-pressed", String(b.dataset.v === state[key])));
  box.querySelectorAll("button").forEach(b => b.onclick = () => {
    state[key] = b.dataset.v; sync(); if (onset) onset(); draw();
  });
  sync();
}

function setRound(i) {
  const n = DATA[state.base].rounds.length;
  state.i = Math.max(0, Math.min(n - 1, i));
  $("t").value = $("t3").value = state.i;
  draw();
}

// --- "2D from this angle": the 3D view flattened into a normal 2D chart ------
// u and v are the screen's right and up directions of the 3D view, written as
// directions in PC space. With "Fit each axis" the box stretches PC1/2/3
// differently, so u and v are not perpendicular in PC space; with "True
// proportions" they are, and distances on the chart are true distances.
const M3 = {l: 70, r: 22, t: 14, b: 48};
let scale3p = null;
const combo = c => c.map((x, k) => [x, `PC${k + 1}`]).filter(([x]) => Math.abs(x) >= 0.005)
  .map(([x, n], k) => `${k ? (x < 0 ? " − " : " + ") : (x < 0 ? "−" : "")}${Math.abs(x).toFixed(2)}·${n}`).join("");
function drawProj(all, i, mid, half, a, b, ex) {
  const base = NAMES[DATA[state.base].base];
  const unit = c => { const w = c.map((x, k) => x / half[k]), n = Math.hypot(...w) || 1; return w.map(x => x / n); };
  const U = unit(a), V = unit(b);
  const dot = (c, p) => c[0] * (p[0] - mid[0]) + c[1] * (p[1] - mid[1]) + c[2] * (p[2] - mid[2]);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const {pts} of all) for (const p of pts) {
    const u = dot(U, p), v = dot(V, p);
    x0 = Math.min(x0, u); x1 = Math.max(x1, u); y0 = Math.min(y0, v); y1 = Math.max(y1, v);
  }
  const iw = W3 - M3.l - M3.r, ih = H3 - M3.t - M3.b;
  if (state.scale3 === "true") {
    // same scale on u and v: the picture keeps the true shape
    const k = Math.max((x1 - x0) / iw, (y1 - y0) / ih) * 1.12 || 1, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    x0 = cx - k * iw / 2; x1 = cx + k * iw / 2; y0 = cy - k * ih / 2; y1 = cy + k * ih / 2;
  } else {
    const px = (x1 - x0) * 0.06 || 1, py = (y1 - y0) * 0.08 || 1;
    x0 -= px; x1 += px; y0 -= py; y1 += py;
  }
  if (state.zoom3) ({x0, x1, y0, y1} = state.zoom3);
  const fx = x => M3.l + (x - x0) / (x1 - x0) * iw, fy = y => H3 - M3.b - (y - y0) / (y1 - y0) * ih;
  scale3p = {x0, x1, y0, y1};
  const P = p => [fx(dot(U, p)), fy(dot(V, p))];
  proj3 = P;
  const g = el("g", {}, svg3);
  const xt = niceTicks(x0, x1), yt = niceTicks(y0, y1), xl = fmtTicks(xt), yl = fmtTicks(yt);
  xt.forEach((t, k) => {
    el("line", {x1: fx(t), x2: fx(t), y1: M3.t, y2: H3 - M3.b, class: "gridline"}, g);
    el("text", {x: fx(t), y: H3 - M3.b + 16, "text-anchor": "middle", class: "tick"}, g).textContent = xl[k];
  });
  yt.forEach((t, k) => {
    el("line", {x1: M3.l, x2: W3 - M3.r, y1: fy(t), y2: fy(t), class: "gridline"}, g);
    el("text", {x: M3.l - 8, y: fy(t) + 4, "text-anchor": "end", class: "tick"}, g).textContent = yl[k];
  });
  el("text", {x: (M3.l + W3 - M3.r) / 2, y: H3 - 8, "text-anchor": "middle", class: "axis"}, svg3)
    .textContent = `u (right) = ${combo(U)}`;
  el("text", {x: 14, y: (M3.t + H3 - M3.b) / 2, "text-anchor": "middle", class: "axis",
    transform: `rotate(-90 14 ${(M3.t + H3 - M3.b) / 2})`}, svg3).textContent = `v (up) = ${combo(V)}`;
  const clip = el("clipPath", {id: "clip3p"}, el("defs", {}, svg3));
  el("rect", {x: M3.l, y: M3.t, width: iw, height: ih}, clip);
  const plot = el("g", {"clip-path": "url(#clip3p)"}, svg3);
  const path = (pts, s0, s1) => pts.slice(s0, s1 + 1)
    .map((p, k) => { const [x, y] = P(p); return `${k ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`; }).join("");
  const visible = all.filter(r => !state.hidden.has(r.s + (r.cf ? ":cf" : "")));
  if (state.trail === "ghost") for (const r of visible)
    el("path", {d: path(r.pts, r.cf ? 1 : 0, r.pts.length - 1), fill: "none",
      stroke: color(r.s, r.cf), "stroke-width": 1.5, "stroke-opacity": 0.22,
      "stroke-dasharray": r.cf ? "5 4" : "none"}, plot);
  for (const r of visible) if (i >= (r.cf ? 1 : 0))
    el("path", {d: path(r.pts, r.cf ? 1 : 0, i), fill: "none", stroke: color(r.s, r.cf),
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": r.cf ? "5 4" : "none"}, plot);
  const st = visible.find(r => !r.cf);
  if (st) { const [x, y] = P(st.pts[0]);
    el("circle", {cx: x, cy: y, r: 4, fill: "var(--start)", stroke: "var(--surface-1)", "stroke-width": 2}, plot); }
  const heads = [];
  for (const r of visible) {
    if (r.cf && i === 0) continue;
    const [x, y] = P(r.pts[i]);
    el("circle", {cx: x, cy: y, r: r.cf ? 4.5 : 5.5,
      fill: r.cf ? "var(--surface-1)" : color(r.s, false), stroke: r.cf ? color(r.s, true) : "var(--surface-1)",
      "stroke-width": r.cf ? 2.2 : 2}, plot);
    heads.push({x, y, r});
  }
  const groups = [];
  for (const h of heads) {
    const g2 = groups.find(gr => Math.hypot(gr.x - h.x, gr.y - h.y) < 12);
    g2 ? g2.items.push(h) : groups.push({x: h.x, y: h.y, items: [h]});
  }
  const placed = [];
  groups.sort((p1, p2) => p1.y - p2.y);
  for (const gr of groups) {
    const real = gr.items.filter(h => !h.r.cf).map(h => NAMES[h.r.s]);
    const cfs = gr.items.filter(h => h.r.cf).map(h => NAMES[h.r.s]);
    let text = real.join(", ");
    if (cfs.length) text += real.length
      ? (cfs.length > 1 ? ` + ${cfs.length} steps` : ` + ${cfs[0]} step`)
      : (cfs.length > 1 ? `${cfs.length} steps` : `${cfs[0]} step`);
    let ly = Math.min(Math.max(gr.y + 4, M3.t + 10), H3 - M3.b - 4);
    for (const q of placed) if (Math.abs(q.x - gr.x) < 110 && Math.abs(q.y - ly) < 14) ly = q.y + 14;
    placed.push({x: gr.x, y: ly});
    const right = gr.x < W3 - 170;
    el("text", {x: gr.x + (right ? 9 : -9), y: ly, "text-anchor": right ? "start" : "end",
      class: "label", "font-style": real.length ? "normal" : "italic"}, plot).textContent = text;
  }
  $("ctitle3").textContent = state.view === "absolute"
    ? "The 3D view, flattened: 2D projection from your angle"
    : `Minus ${base}, flattened: 2D projection from your angle`;
  $("csub3").textContent = "What you saw in 3D, as a 2D chart: u points right on your screen, v up. "
    + "“3D” goes back to the same angle. Zoom: pinch where you want (over an axis: only that axis), scroll to pan "
    + "once zoomed, drag a box to zoom into it; double-click resets. Rounds: ← / →.";
  $("explained3").textContent = state.scale3 === "true"
    ? "True proportions: u and v are perpendicular directions in PC space and have the same scale, so lengths and angles are true."
    : "Fit each axis: the box stretched PC1, PC2 and PC3 differently, so u and v are not perpendicular in PC space; "
      + "the ticks are still distances along each of them (switch to True proportions for a true picture).";
}

// --- zoom on a 2D chart ---------------------------------------------------
// Like a PDF viewer: a touchpad pinch (the browser sends it as Ctrl + wheel, so
// Ctrl + mouse wheel works too) zooms around the cursor, over an axis only that
// axis; once zoomed, two-finger scroll pans (when not zoomed the page scrolls).
// Also: drag a box to zoom into it, drag an axis to pan it, double-click resets.
function attachZoom(svg, o) {
  const {W, H, M} = o, iw = W - M.l - M.r, ih = H - M.t - M.b;
  const pt = e => { const b = svg.getBoundingClientRect();
    return [(e.clientX - b.left) * W / b.width, (e.clientY - b.top) * H / b.height]; };
  const where = ([x, y]) => x >= M.l && x <= W - M.r && y >= M.t && y <= H - M.b ? "plot"
    : y > H - M.b && x >= M.l && x <= W - M.r ? "x"
    : x < M.l && y >= M.t && y <= H - M.b ? "y" : null;
  const inv = ([x, y], d) => [d.x0 + (x - M.l) / iw * (d.x1 - d.x0), d.y0 + (H - M.b - y) / ih * (d.y1 - d.y0)];
  let drag = null, rect = null;
  const off = () => o.active && !o.active();
  svg.addEventListener("pointerdown", e => {
    if (e.button !== 0 || off()) return;
    const p = pt(e), w = where(p);
    if (!w) return;
    drag = {w, p, d: {...o.domain()}};
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove", e => {
    const p = pt(e);
    if (!drag) {
      if (off()) { svg.style.cursor = ""; return; }
      const w = where(p);
      svg.style.cursor = w === "x" ? "ew-resize" : w === "y" ? "ns-resize" : w === "plot" ? "crosshair" : "";
      return;
    }
    const d = drag.d;
    if (drag.w === "x") {
      const s = (p[0] - drag.p[0]) / iw * (d.x1 - d.x0);
      o.set({...d, x0: d.x0 - s, x1: d.x1 - s});
    } else if (drag.w === "y") {
      const s = (p[1] - drag.p[1]) / ih * (d.y1 - d.y0);
      o.set({...d, y0: d.y0 + s, y1: d.y1 + s});
    } else {
      if (!rect || !rect.isConnected) rect = el("rect", {class: "zoombox"}, svg);
      const cx = v => Math.max(M.l, Math.min(W - M.r, v)), cy = v => Math.max(M.t, Math.min(H - M.b, v));
      const xa = cx(Math.min(drag.p[0], p[0])), xb = cx(Math.max(drag.p[0], p[0]));
      const ya = cy(Math.min(drag.p[1], p[1])), yb = cy(Math.max(drag.p[1], p[1]));
      for (const [k, v] of Object.entries({x: xa, y: ya, width: xb - xa, height: yb - ya})) rect.setAttribute(k, v);
      drag.box = [xa, ya, xb, yb];
    }
  });
  const end = () => {
    if (drag && drag.box) {
      const [xa, ya, xb, yb] = drag.box;
      if (xb - xa > 6 && yb - ya > 6) {
        const [x0, y0] = inv([xa, yb], drag.d), [x1, y1] = inv([xb, ya], drag.d);
        o.set({x0, x1, y0, y1});
      }
    }
    if (rect) rect.remove();
    rect = null; drag = null;
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  svg.addEventListener("dblclick", () => { if (!off()) o.set(null); });
  svg.addEventListener("wheel", e => {
    if (off()) return;
    const p = pt(e), w = where(p);
    if (!w) return;
    const px = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;   // lines / pages -> pixels
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const d = {...o.domain()}, [cx, cy] = inv(p, d);
      const f = Math.exp(Math.max(-0.3, Math.min(0.3, e.deltaY * px * 0.01)));
      if (w !== "y") { d.x0 = cx + (d.x0 - cx) * f; d.x1 = cx + (d.x1 - cx) * f; }
      if (w !== "x") { d.y0 = cy + (d.y0 - cy) * f; d.y1 = cy + (d.y1 - cy) * f; }
      o.set(d);
    } else if (o.zoomed()) {
      e.preventDefault();
      const d = o.domain(), sx = e.deltaX * px / iw * (d.x1 - d.x0), sy = e.deltaY * px / ih * (d.y1 - d.y0);
      o.set({x0: d.x0 + sx, x1: d.x1 + sx, y0: d.y0 - sy, y1: d.y1 - sy});
    }
  }, {passive: false});
}

// 3D views: pinch (or Ctrl + wheel) zooms around the cursor, scroll pans once
// zoomed. v = {k, tx, ty}: screen = (tx, ty) + k * (the unzoomed drawing).
function wheel3(e, svgEl, Wv, v, redraw) {
  const b = svgEl.getBoundingClientRect(), k = Wv / b.width;
  const px = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    const mx = (e.clientX - b.left) * k, my = (e.clientY - b.top) * k;
    const f = Math.exp(-Math.max(-0.3, Math.min(0.3, e.deltaY * px * 0.01)));
    v.tx = mx + f * (v.tx - mx); v.ty = my + f * (v.ty - my); v.k *= f;
    redraw();
  } else if (v.k !== 1 || v.tx || v.ty) {
    e.preventDefault();
    v.tx -= e.deltaX * px * k; v.ty -= e.deltaY * px * k;
    redraw();
  }
}
// <- / -> move through the rounds (Shift: 10 at a time), Home / End jump to the ends
function arrowKeys(last) {
  document.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.target.closest && e.target.closest("input, textarea, select")) return;   // sliders keep their keys
    const step = e.shiftKey ? 10 : 1;
    const to = {ArrowRight: state.i + step, ArrowLeft: state.i - step, Home: 0, End: last()}[e.key];
    if (to === undefined) return;
    e.preventDefault();
    setRound(to);
  });
}

// --- init ----------------------------------------------------------------
$("base").innerHTML = Object.keys(DATA).map(b => `<button data-v="${b}">${NAMES[b] || b}</button>`).join("");
seg("base", "base", () => { state.zoom = state.zoom3 = null; $("t").max = $("t3").max = DATA[state.base].rounds.length - 1; legend(); });
seg("view", "view", () => { state.zoom = state.zoom3 = null; });
seg("trail", "trail");
state.theme = document.documentElement.dataset.theme
  || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
seg("theme", "theme", () => { document.documentElement.dataset.theme = state.theme; });
$("t").max = $("t3").max = DATA[state.base].rounds.length - 1;
$("t").oninput = $("t3").oninput = e => setRound(+e.target.value);
attachZoom(svg, {W, H, M, domain: () => scale, set: z => { state.zoom = z; draw(); },
  zoomed: () => !!state.zoom});
arrowKeys(() => DATA[state.base].rounds.length - 1);
$("zr").onclick = () => { state.zoom = null; draw(); };
// two play buttons (top and 3D card), one timer
const playIcon = h => { $("play").innerHTML = $("play3").innerHTML = h; };
$("play3").onclick = () => $("play").click();
$("play").onclick = () => {
  if (state.playing) { clearInterval(state.playing); state.playing = null; playIcon("&#9654;"); return; }
  const n = DATA[state.base].rounds.length;
  if (state.i >= n - 1) state.i = 0;
  playIcon("&#10074;&#10074;");
  state.playing = setInterval(() => {
    if (state.i >= n - 1) { $("play").click(); return; }
    setRound(state.i + Math.max(1, Math.round(n / 250)));
  }, 30);
};
// hover: nearest point of any visible curve, up to the current round
const tip = $("tip");
svg.addEventListener("mousemove", e => {
  const box = svg.getBoundingClientRect(), k = W / box.width;
  const mx = (e.clientX - box.left) * k, my = (e.clientY - box.top) * k;
  const d = DATA[state.base];
  let best = null;
  for (const r of series()) {
    if (state.hidden.has(r.s + (r.cf ? ":cf" : ""))) continue;
    const last = state.trail === "ghost" ? r.pts.length - 1 : state.i;
    for (let j = r.cf ? 1 : 0; j <= last; j++) {
      const dx = scale.sx(r.pts[j][0]) - mx, dy = scale.sy(r.pts[j][1]) - my, dd = dx * dx + dy * dy;
      if (!best || dd < best.dd) best = {dd, r, j};
    }
  }
  if (!best || best.dd > 400) { tip.style.opacity = 0; return; }
  const [x, y] = best.r.pts[best.j];
  tip.innerHTML = `<b>${NAMES[best.r.s]}${best.r.cf ? ` step from ${NAMES[d.base]}` : ""}</b><br>`
    + `round ${d.rounds[best.j]}<br>PC1 ${x.toFixed(2)} &middot; PC2 ${y.toFixed(2)}`;
  tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 12}px`; tip.style.opacity = 1;
});
svg.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
// 3D: drag to rotate, pinch = zoom at the cursor, scroll = pan when zoomed,
// double-click = default camera and zoom.
// "Top view" and "2D from this angle" remember the camera, "3D" goes back to it.
const CAM0 = {yaw: -0.6, pitch: 0.42}, TOP = {yaw: 0, pitch: Math.PI / 2};
const syncCam = () => $("cam3").querySelectorAll("button").forEach(b =>
  b.setAttribute("aria-pressed", String(b.dataset.v === state.mode3)));
let rot = null;
svg3.addEventListener("pointerdown", e => {
  if (state.mode3 === "proj") return;   // the flat chart zooms instead (attachZoom)
  svg3.setPointerCapture(e.pointerId); rot = {x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch};
  svg3.classList.add("drag"); tip.style.opacity = 0;
});
svg3.addEventListener("pointermove", e => {
  if (rot) {
    state.yaw = rot.yaw - (e.clientX - rot.x) * 0.01;
    state.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, rot.pitch + (e.clientY - rot.y) * 0.01));
    if (state.mode3 === "top") { state.mode3 = "3d"; syncCam(); }   // rotated away from the top view
    draw3d(); return;
  }
  // hover: nearest point of any visible curve
  if (!proj3) return;
  const box = svg3.getBoundingClientRect(), k = W3 / box.width;
  const mx = (e.clientX - box.left) * k, my = (e.clientY - box.top) * k, d = DATA[state.base];
  let best = null;
  for (const r of series()) {
    if (state.hidden.has(r.s + (r.cf ? ":cf" : ""))) continue;
    const last = state.trail === "ghost" ? r.pts.length - 1 : state.i;
    for (let j = r.cf ? 1 : 0; j <= last; j++) {
      const [x, y] = proj3(r.pts[j]), dd = (x - mx) ** 2 + (y - my) ** 2;
      if (!best || dd < best.dd) best = {dd, r, j};
    }
  }
  if (!best || best.dd > 400) { tip.style.opacity = 0; return; }
  const [x, y, z] = best.r.pts[best.j];
  tip.innerHTML = `<b>${NAMES[best.r.s]}${best.r.cf ? ` step from ${NAMES[d.base]}` : ""}</b><br>`
    + `round ${d.rounds[best.j]}<br>PC1 ${x.toFixed(2)} &middot; PC2 ${y.toFixed(2)} &middot; PC3 ${z.toFixed(2)}`;
  tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 12}px`; tip.style.opacity = 1;
});
const endRot = () => { rot = null; svg3.classList.remove("drag"); };
svg3.addEventListener("pointerup", endRot);
svg3.addEventListener("pointercancel", endRot);
svg3.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
svg3.addEventListener("dblclick", () => {
  if (state.mode3 === "proj") return;
  Object.assign(state, CAM0, {mode3: "3d", v3: {k: 1, tx: 0, ty: 0}}); syncCam(); draw3d();
});
attachZoom(svg3, {W: W3, H: H3, M: M3, active: () => state.mode3 === "proj", domain: () => scale3p,
  set: z => { state.zoom3 = z; draw3d(); }, zoomed: () => !!state.zoom3});
svg3.addEventListener("wheel", e => {
  if (state.mode3 === "proj") return;   // handled by attachZoom
  wheel3(e, svg3, W3, state.v3, draw3d);
}, {passive: false});
seg("scale3", "scale3", () => { state.zoom3 = null; });
$("cam3").querySelectorAll("button").forEach(b => b.onclick = () => {
  const v = b.dataset.v, m = state.mode3;
  if (v === m) return;
  if (m === "3d") state.cam = {yaw: state.yaw, pitch: state.pitch};   // the angle to come back to
  if (v === "3d") Object.assign(state, state.cam || CAM0);
  if (v === "top") Object.assign(state, TOP);
  if (v === "proj") state.zoom3 = null;   // flattens the current angle (PC1-PC2 if coming from Top view)
  state.mode3 = v; syncCam(); draw3d();
});
syncCam();
legend();
setRound(DATA[state.base].rounds.length - 1);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
