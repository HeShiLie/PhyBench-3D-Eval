#!/usr/bin/env python3
"""V7 Match Visualization Viewer — browse ROI-LPIPS matching results across models."""

import argparse
import json
import re
from pathlib import Path

from flask import Flask, jsonify, send_file

app = Flask(__name__)
EVAL_ROOT = None


def scan_results():
    """Find all v7 result dirs with match_viz/."""
    results = []
    for d in sorted(EVAL_ROOT.iterdir()):
        if not d.is_dir():
            continue
        viz_dir = d / "match_viz"
        if not viz_dir.is_dir():
            continue
        imgs = sorted([f.name for f in viz_dir.glob("*.png")])
        if not imgs:
            continue
        metrics_path = d / "metrics.json"
        metrics = {}
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
        m = re.match(r"(.+?)_v7_(.+)", d.name)
        if not m:
            continue
        case_id, model = m.group(1), m.group(2)
        results.append({
            "dir": d.name,
            "case": case_id,
            "model": model,
            "num_frames": len(imgs),
            "images": imgs,
            "metrics": metrics,
        })
    return results


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/results")
def api_results():
    return jsonify(scan_results())


@app.route("/api/image/<dir_name>/<filename>")
def api_image(dir_name, filename):
    fpath = EVAL_ROOT / dir_name / "match_viz" / filename
    if not fpath.exists():
        return "not found", 404
    return send_file(fpath, mimetype="image/png", conditional=True)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>V7 Match Viewer</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; background:#1a1a2e; color:#eee; }

.top-bar { background:#16213e; padding:12px 20px; display:flex; align-items:center; gap:16px; border-bottom:1px solid #333; flex-wrap:wrap; }
.top-bar h1 { font-size:16px; color:#e94560; }
.top-bar select { padding:6px 12px; border-radius:4px; border:1px solid #555; background:#0f3460; color:#fff; font-size:13px; }
.top-bar .info { font-size:12px; color:#7ec8e3; margin-left:auto; }

.content { display:flex; height:calc(100vh - 52px); }

.model-list { width:220px; overflow-y:auto; background:#0f0f23; border-right:1px solid #333; }
.model-item { padding:10px 14px; cursor:pointer; border-bottom:1px solid #222; font-size:13px; }
.model-item:hover { background:#16213e; }
.model-item.active { background:#0f3460; border-left:3px solid #e94560; }
.model-item .name { font-weight:600; }
.model-item .score { color:#7ec8e3; font-size:12px; margin-top:2px; }

.main-area { flex:1; display:flex; flex-direction:column; overflow:hidden; }

.frame-nav { display:flex; align-items:center; gap:8px; padding:8px 16px; background:#16213e; border-bottom:1px solid #333; }
.frame-nav button { padding:4px 12px; border:1px solid #555; border-radius:4px; background:#0f3460; color:#fff; cursor:pointer; font-size:13px; }
.frame-nav button:hover { background:#1a5276; }
.frame-nav .frame-info { font-size:13px; color:#aaa; }
.frame-dots { display:flex; gap:4px; }
.frame-dots .dot { width:20px; height:20px; border-radius:50%; background:#333; cursor:pointer; display:flex; align-items:center; justify-content:center; font-size:9px; color:#888; }
.frame-dots .dot.active { background:#e94560; color:#fff; }
.frame-dots .dot:hover { background:#555; }

.image-container { flex:1; display:flex; align-items:center; justify-content:center; overflow:auto; padding:8px; background:#111; }
.image-container img { max-width:100%; max-height:100%; object-fit:contain; }

.compare-toggle { padding:8px 16px; background:#16213e; border-top:1px solid #333; display:flex; gap:8px; align-items:center; }
.compare-toggle label { font-size:12px; color:#aaa; }
.compare-toggle input { accent-color:#e94560; }
</style>
</head>
<body>

<div class="top-bar">
  <h1>V7 Match Viewer</h1>
  <select id="case-filter"><option value="all">All cases</option></select>
  <span class="info" id="status">Loading...</span>
</div>

<div class="content">
  <div class="model-list" id="model-list"></div>
  <div class="main-area">
    <div class="frame-nav">
      <button id="prev-btn">&larr; Prev</button>
      <div class="frame-dots" id="frame-dots"></div>
      <button id="next-btn">Next &rarr;</button>
      <span class="frame-info" id="frame-info"></span>
    </div>
    <div class="image-container" id="image-container">
      <div style="color:#666;font-size:16px;">Select a model from the left panel</div>
    </div>
    <div class="compare-toggle">
      <input type="checkbox" id="compare-mode">
      <label for="compare-mode">Compare mode: show same frame across all models</label>
    </div>
  </div>
</div>

<script>
const BASE = location.pathname.replace(/\/$/, '');
let allResults = [];
let currentModel = null;
let currentFrameIdx = 0;
let compareMode = false;

async function init() {
  const resp = await fetch(BASE + '/api/results');
  allResults = await resp.json();

  const cases = [...new Set(allResults.map(r => r.case))];
  const caseSel = document.getElementById('case-filter');
  cases.forEach(c => { const o = document.createElement('option'); o.value=c; o.textContent=c; caseSel.appendChild(o); });
  caseSel.onchange = renderModelList;

  renderModelList();
  document.getElementById('status').textContent = `${allResults.length} results loaded`;
}

function getFiltered() {
  const caseFilter = document.getElementById('case-filter').value;
  return caseFilter === 'all' ? allResults : allResults.filter(r => r.case === caseFilter);
}

function renderModelList() {
  const filtered = getFiltered();
  const list = document.getElementById('model-list');
  list.innerHTML = filtered.map(r => {
    const score = r.metrics.final_score != null ? r.metrics.final_score.toFixed(4) : '—';
    const lpips = r.metrics.mean_lpips != null ? r.metrics.mean_lpips.toFixed(4) : '—';
    return `<div class="model-item" data-dir="${r.dir}" onclick="selectModel('${r.dir}')">
      <div class="name">${r.model}</div>
      <div class="score">${r.case} | score=${score} | ${r.num_frames} frames</div>
    </div>`;
  }).join('');
  if (filtered.length > 0 && !currentModel) selectModel(filtered[0].dir);
}

function selectModel(dir) {
  currentModel = dir;
  currentFrameIdx = 0;
  document.querySelectorAll('.model-item').forEach(el => el.classList.toggle('active', el.dataset.dir === dir));

  if (compareMode) { renderCompare(); return; }
  renderFrame();
}

function getResult(dir) { return allResults.find(r => r.dir === dir); }

function renderFrame() {
  const r = getResult(currentModel);
  if (!r) return;

  // dots
  const dots = document.getElementById('frame-dots');
  dots.innerHTML = r.images.map((_, i) =>
    `<div class="dot ${i===currentFrameIdx?'active':''}" onclick="goFrame(${i})">${i}</div>`
  ).join('');

  // image
  const fn = r.images[currentFrameIdx];
  document.getElementById('image-container').innerHTML =
    `<img src="${BASE}/api/image/${r.dir}/${fn}">`;
  document.getElementById('frame-info').textContent = `${fn} (${currentFrameIdx+1}/${r.num_frames})`;
}

function renderCompare() {
  const filtered = getFiltered();
  const container = document.getElementById('image-container');
  const html = filtered.map(r => {
    const fn = r.images[currentFrameIdx] || r.images[0];
    return `<div style="margin:4px;text-align:center;">
      <div style="font-size:11px;color:#aaa;margin-bottom:2px;">${r.model}</div>
      <img src="${BASE}/api/image/${r.dir}/${fn}" style="max-width:600px;max-height:340px;">
    </div>`;
  }).join('');
  container.innerHTML = `<div style="display:flex;flex-wrap:wrap;justify-content:center;align-items:flex-start;gap:8px;">${html}</div>`;

  const r = getResult(currentModel) || filtered[0];
  const dots = document.getElementById('frame-dots');
  dots.innerHTML = (r ? r.images : []).map((_, i) =>
    `<div class="dot ${i===currentFrameIdx?'active':''}" onclick="goFrame(${i})">${i}</div>`
  ).join('');
  document.getElementById('frame-info').textContent = `Frame ${currentFrameIdx} | Compare mode`;
}

function goFrame(idx) {
  currentFrameIdx = idx;
  if (compareMode) renderCompare(); else renderFrame();
}

document.getElementById('prev-btn').onclick = () => { if (currentFrameIdx > 0) goFrame(currentFrameIdx - 1); };
document.getElementById('next-btn').onclick = () => {
  const r = getResult(currentModel) || getFiltered()[0];
  if (r && currentFrameIdx < r.num_frames - 1) goFrame(currentFrameIdx + 1);
};

document.getElementById('compare-mode').onchange = (e) => {
  compareMode = e.target.checked;
  if (compareMode) renderCompare(); else renderFrame();
};

document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight') document.getElementById('next-btn').click();
  else if (e.key === 'ArrowLeft') document.getElementById('prev-btn').click();
});

init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V7 Match Viewer")
    parser.add_argument("--eval_root", required=True, help="Dir containing *_v7_*/match_viz/")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    EVAL_ROOT = Path(args.eval_root).resolve()
    print(f"Eval root: {EVAL_ROOT}")
    results = scan_results()
    print(f"Found {len(results)} result sets: {[r['model'] for r in results]}")
    print(f"Starting on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
