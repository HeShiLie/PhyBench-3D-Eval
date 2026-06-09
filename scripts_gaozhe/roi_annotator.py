#!/usr/bin/env python3
"""ROI & Ignore Region Annotation Tool for GT Bank.

Flask single-file app for manually annotating:
  - ROI regions per GT frame (for ROI LPIPS scoring)
  - Global ignore regions (model watermark/WASD areas excluded from LPIPS)

Usage:
    python scripts_gaozhe/roi_annotator.py \
        --gt_bank_root test_suite_shikewei/physics-3d-0606/1st_data \
        --port 7861
"""

import argparse
import json
import re
from pathlib import Path

from flask import Flask, jsonify, request, send_file

app = Flask(__name__)
GT_BANK_ROOT = None


def scan_cases():
    cases = []
    for scene_dir in sorted(GT_BANK_ROOT.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene_name = scene_dir.name
        for case_dir in sorted(scene_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            gt_bank = case_dir / "gt_bank"
            if not gt_bank.is_dir():
                continue
            pngs = sorted([f.name for f in gt_bank.glob("*.png")])
            if pngs:
                cases.append({
                    "id": f"{scene_name}/{case_dir.name}",
                    "num_frames": len(pngs),
                })
    return cases


def _gt_bank_path(case_id):
    return GT_BANK_ROOT / case_id / "gt_bank"


def _extract_index(stem):
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/cases")
def api_cases():
    return jsonify(scan_cases())


@app.route("/api/case/<path:case_id>/frames")
def api_frames(case_id):
    gt_bank = _gt_bank_path(case_id)
    if not gt_bank.exists():
        return jsonify({"error": "not found"}), 404
    pngs = sorted([f.name for f in gt_bank.glob("*.png")], key=lambda n: _extract_index(Path(n).stem))
    return jsonify(pngs)


@app.route("/api/case/<path:case_id>/image/<filename>")
def api_image(case_id, filename):
    fpath = _gt_bank_path(case_id) / filename
    if not fpath.exists():
        return "not found", 404
    return send_file(fpath, mimetype="image/png", conditional=True)


@app.route("/api/case/<path:case_id>/annotations", methods=["GET"])
def api_get_annotations(case_id):
    gt_bank = _gt_bank_path(case_id)
    ann_path = gt_bank / "annotations.json"
    if ann_path.exists():
        with open(ann_path) as f:
            return jsonify(json.load(f))
    return jsonify({
        "case": case_id,
        "image_width": None,
        "image_height": None,
        "roi_regions": {},
        "ignore_regions": [],
    })


@app.route("/api/case/<path:case_id>/annotations", methods=["POST"])
def api_save_annotations(case_id):
    gt_bank = _gt_bank_path(case_id)
    if not gt_bank.exists():
        return jsonify({"error": "gt_bank not found"}), 404
    data = request.get_json()
    data["case"] = case_id
    ann_path = gt_bank / "annotations.json"
    with open(ann_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return jsonify({"status": "saved", "path": str(ann_path)})


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>ROI Annotator</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; background:#1a1a2e; color:#eee; height:100vh; overflow:hidden; }

.top-bar { background:#16213e; padding:10px 20px; display:flex; align-items:center; gap:16px; border-bottom:1px solid #333; }
.top-bar select, .top-bar button { padding:6px 12px; border-radius:4px; border:1px solid #555; background:#0f3460; color:#fff; font-size:13px; cursor:pointer; }
.top-bar button:hover { background:#1a5276; }
.top-bar button.active { background:#e94560; border-color:#e94560; }
.top-bar .save-btn { background:#27ae60; border-color:#27ae60; }
.top-bar .save-btn:hover { background:#2ecc71; }
.top-bar .mode-label { font-size:12px; color:#aaa; }
.top-bar .status { margin-left:auto; font-size:12px; color:#7ec8e3; }

.main { display:flex; height:calc(100vh - 50px); }

.frame-strip { width:100px; overflow-y:auto; background:#0f0f23; border-right:1px solid #333; padding:4px; }
.frame-strip .thumb { width:90px; height:50px; object-fit:cover; border:2px solid transparent; border-radius:4px; cursor:pointer; margin-bottom:4px; display:block; }
.frame-strip .thumb.active { border-color:#e94560; }
.frame-strip .thumb-label { font-size:10px; text-align:center; color:#888; margin-bottom:6px; }

.canvas-area { flex:1; display:flex; align-items:center; justify-content:center; position:relative; overflow:hidden; background:#111; }
.canvas-area canvas { cursor:crosshair; }

.panel { width:280px; overflow-y:auto; background:#16213e; border-left:1px solid #333; padding:12px; }
.panel h3 { font-size:14px; margin-bottom:8px; color:#e94560; }
.panel .section { margin-bottom:16px; }
.box-item { background:#0f3460; border-radius:4px; padding:6px 8px; margin-bottom:4px; display:flex; justify-content:space-between; align-items:center; font-size:12px; }
.box-item.roi { border-left:3px solid #2ecc71; }
.box-item.ignore { border-left:3px solid #e74c3c; }
.box-item .del-btn { background:none; border:none; color:#e74c3c; cursor:pointer; font-size:14px; padding:2px 6px; }
.box-item .del-btn:hover { color:#ff6b6b; }
.copy-btn { width:100%; padding:6px; margin-top:4px; background:#2c3e50; border:1px solid #555; border-radius:4px; color:#eee; cursor:pointer; font-size:12px; }
.copy-btn:hover { background:#34495e; }
</style>
</head>
<body>

<div class="top-bar">
  <select id="case-select"><option value="">Loading...</option></select>
  <span class="mode-label">Mode:</span>
  <button id="mode-roi" class="active">ROI (green)</button>
  <button id="mode-ignore">Ignore (red)</button>
  <button class="save-btn" id="save-btn">Save</button>
  <span class="status" id="status">Ready</span>
</div>

<div class="main">
  <div class="frame-strip" id="frame-strip"></div>
  <div class="canvas-area" id="canvas-area">
    <canvas id="canvas"></canvas>
  </div>
  <div class="panel">
    <div class="section">
      <h3>ROI Regions (this frame)</h3>
      <div id="roi-list"></div>
      <button class="copy-btn" id="copy-prev-btn">Copy ROI from prev frame</button>
    </div>
    <div class="section">
      <h3>Ignore Regions (global)</h3>
      <div id="ignore-list"></div>
    </div>
  </div>
</div>

<script>
const BASE = location.pathname.replace(/\/$/, '');
let cases = [];
let currentCase = null;
let frames = [];
let currentFrameIdx = 0;
let annotations = { roi_regions: {}, ignore_regions: [] };
let imgNatW = 0, imgNatH = 0;
let mode = 'roi'; // 'roi' or 'ignore'
let drawing = false, startX = 0, startY = 0;
let img = new Image();
let dirty = false;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

async function init() {
  const resp = await fetch(BASE + '/api/cases');
  cases = await resp.json();
  const sel = document.getElementById('case-select');
  sel.innerHTML = '<option value="">-- select case --</option>' +
    cases.map(c => `<option value="${c.id}">${c.id} (${c.num_frames})</option>`).join('');
  sel.onchange = () => loadCase(sel.value);
}

async function loadCase(caseId) {
  if (!caseId) return;
  if (dirty && currentCase) await save();
  currentCase = caseId;
  const [framesResp, annResp] = await Promise.all([
    fetch(BASE + `/api/case/${caseId}/frames`),
    fetch(BASE + `/api/case/${caseId}/annotations`)
  ]);
  frames = await framesResp.json();
  annotations = await annResp.json();
  if (!annotations.roi_regions) annotations.roi_regions = {};
  if (!annotations.ignore_regions) annotations.ignore_regions = [];
  currentFrameIdx = 0;
  renderFrameStrip();
  loadFrame(0);
  setStatus('Loaded ' + caseId);
}

function renderFrameStrip() {
  const strip = document.getElementById('frame-strip');
  strip.innerHTML = frames.map((f, i) => {
    const src = BASE + `/api/case/${currentCase}/image/${f}`;
    const hasRoi = (annotations.roi_regions[f] || []).length > 0;
    return `<div>
      <img class="thumb ${i === currentFrameIdx ? 'active' : ''}" src="${src}" data-idx="${i}" onclick="loadFrame(${i})">
      <div class="thumb-label">${f.replace(/\.(png|jpg)/, '')}${hasRoi ? ' *' : ''}</div>
    </div>`;
  }).join('');
}

function loadFrame(idx) {
  currentFrameIdx = idx;
  const fn = frames[idx];
  img = new Image();
  img.onload = () => {
    imgNatW = img.naturalWidth;
    imgNatH = img.naturalHeight;
    annotations.image_width = imgNatW;
    annotations.image_height = imgNatH;
    fitCanvas();
    render();
    renderPanel();
    renderFrameStrip();
  };
  img.src = BASE + `/api/case/${currentCase}/image/${fn}`;
}

function fitCanvas() {
  const area = document.getElementById('canvas-area');
  const maxW = area.clientWidth - 20;
  const maxH = area.clientHeight - 20;
  const scale = Math.min(maxW / imgNatW, maxH / imgNatH, 1);
  canvas.width = Math.round(imgNatW * scale);
  canvas.height = Math.round(imgNatH * scale);
}

function getScale() { return canvas.width / imgNatW; }

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const s = getScale();
  const fn = frames[currentFrameIdx];
  // draw ROI boxes (green)
  const rois = annotations.roi_regions[fn] || [];
  rois.forEach((r, i) => {
    const [x1,y1,x2,y2] = r.bbox_xyxy;
    ctx.strokeStyle = '#2ecc71';
    ctx.lineWidth = 2;
    ctx.strokeRect(x1*s, y1*s, (x2-x1)*s, (y2-y1)*s);
    ctx.fillStyle = 'rgba(46,204,113,0.15)';
    ctx.fillRect(x1*s, y1*s, (x2-x1)*s, (y2-y1)*s);
    ctx.fillStyle = '#2ecc71';
    ctx.font = '11px sans-serif';
    ctx.fillText(r.label || `roi_${i}`, x1*s+2, y1*s-3);
  });
  // draw Ignore boxes (red)
  annotations.ignore_regions.forEach((r, i) => {
    const [x1,y1,x2,y2] = r.bbox_xyxy;
    ctx.strokeStyle = '#e74c3c';
    ctx.lineWidth = 2;
    ctx.setLineDash([6,3]);
    ctx.strokeRect(x1*s, y1*s, (x2-x1)*s, (y2-y1)*s);
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(231,76,60,0.15)';
    ctx.fillRect(x1*s, y1*s, (x2-x1)*s, (y2-y1)*s);
    ctx.fillStyle = '#e74c3c';
    ctx.font = '11px sans-serif';
    ctx.fillText(r.label || `ignore_${i}`, x1*s+2, y1*s-3);
  });
}

function renderPanel() {
  const fn = frames[currentFrameIdx];
  const rois = annotations.roi_regions[fn] || [];
  document.getElementById('roi-list').innerHTML = rois.map((r, i) =>
    `<div class="box-item roi"><span>${r.label} [${r.bbox_xyxy.join(',')}]</span><button class="del-btn" onclick="delRoi(${i})">×</button></div>`
  ).join('') || '<div style="color:#666;font-size:12px;">No ROI boxes</div>';

  document.getElementById('ignore-list').innerHTML = annotations.ignore_regions.map((r, i) =>
    `<div class="box-item ignore"><span>${r.label} [${r.bbox_xyxy.join(',')}]</span><button class="del-btn" onclick="delIgnore(${i})">×</button></div>`
  ).join('') || '<div style="color:#666;font-size:12px;">No ignore boxes</div>';
}

function delRoi(idx) {
  const fn = frames[currentFrameIdx];
  annotations.roi_regions[fn].splice(idx, 1);
  dirty = true;
  render(); renderPanel();
}

function delIgnore(idx) {
  annotations.ignore_regions.splice(idx, 1);
  dirty = true;
  render(); renderPanel();
}

// Drawing
canvas.addEventListener('mousedown', e => {
  drawing = true;
  const rect = canvas.getBoundingClientRect();
  startX = e.clientX - rect.left;
  startY = e.clientY - rect.top;
});

canvas.addEventListener('mousemove', e => {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  render();
  ctx.strokeStyle = mode === 'roi' ? '#2ecc71' : '#e74c3c';
  ctx.lineWidth = 2;
  ctx.setLineDash([4,4]);
  ctx.strokeRect(startX, startY, cx-startX, cy-startY);
  ctx.setLineDash([]);
});

canvas.addEventListener('mouseup', e => {
  if (!drawing) return;
  drawing = false;
  const rect = canvas.getBoundingClientRect();
  const endX = e.clientX - rect.left;
  const endY = e.clientY - rect.top;
  const s = getScale();
  let x1 = Math.round(Math.min(startX, endX) / s);
  let y1 = Math.round(Math.min(startY, endY) / s);
  let x2 = Math.round(Math.max(startX, endX) / s);
  let y2 = Math.round(Math.max(startY, endY) / s);
  // ignore tiny accidental clicks
  if ((x2-x1) < 10 || (y2-y1) < 10) { render(); return; }
  // clamp to image
  x1 = Math.max(0, x1); y1 = Math.max(0, y1);
  x2 = Math.min(imgNatW, x2); y2 = Math.min(imgNatH, y2);

  const fn = frames[currentFrameIdx];
  const label = mode === 'roi'
    ? `roi_${(annotations.roi_regions[fn]||[]).length}`
    : `ignore_${annotations.ignore_regions.length}`;

  const box = { label: label, bbox_xyxy: [x1, y1, x2, y2] };
  if (mode === 'roi') {
    if (!annotations.roi_regions[fn]) annotations.roi_regions[fn] = [];
    annotations.roi_regions[fn].push(box);
  } else {
    annotations.ignore_regions.push(box);
  }
  dirty = true;
  render(); renderPanel();
});

// Copy from prev frame
document.getElementById('copy-prev-btn').onclick = () => {
  if (currentFrameIdx === 0) { alert('No previous frame'); return; }
  const prevFn = frames[currentFrameIdx - 1];
  const fn = frames[currentFrameIdx];
  const prevRois = annotations.roi_regions[prevFn] || [];
  if (!prevRois.length) { alert('Previous frame has no ROI boxes'); return; }
  if (!annotations.roi_regions[fn]) annotations.roi_regions[fn] = [];
  prevRois.forEach(r => {
    annotations.roi_regions[fn].push({ ...r });
  });
  dirty = true;
  render(); renderPanel();
};

// Mode toggle
document.getElementById('mode-roi').onclick = () => { mode='roi'; updateModeUI(); };
document.getElementById('mode-ignore').onclick = () => { mode='ignore'; updateModeUI(); };
function updateModeUI() {
  document.getElementById('mode-roi').className = mode==='roi' ? 'active' : '';
  document.getElementById('mode-ignore').className = mode==='ignore' ? 'active' : '';
}

// Save
document.getElementById('save-btn').onclick = save;
async function save() {
  if (!currentCase) return;
  const resp = await fetch(BASE + `/api/case/${currentCase}/annotations`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(annotations)
  });
  const result = await resp.json();
  dirty = false;
  setStatus('Saved: ' + (result.path || 'ok'));
}

// Keyboard nav
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
    if (currentFrameIdx < frames.length - 1) loadFrame(currentFrameIdx + 1);
  } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
    if (currentFrameIdx > 0) loadFrame(currentFrameIdx - 1);
  } else if (e.key === 's' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault(); save();
  }
});

function setStatus(msg) { document.getElementById('status').textContent = msg; }

// Resize handler
window.addEventListener('resize', () => { if (img.complete && imgNatW) { fitCanvas(); render(); } });

init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ROI Annotation Tool")
    parser.add_argument("--gt_bank_root", required=True, help="Root dir containing scene/case/gt_bank/")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    GT_BANK_ROOT = Path(args.gt_bank_root).resolve()
    if not GT_BANK_ROOT.exists():
        print(f"ERROR: {GT_BANK_ROOT} does not exist")
        exit(1)

    print(f"GT Bank Root: {GT_BANK_ROOT}")
    cases = scan_cases()
    print(f"Found {len(cases)} cases: {[c['id'] for c in cases]}")
    print(f"Starting on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
