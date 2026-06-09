#!/usr/bin/env python3
"""PhyBench Case Viewer — Flask 单文件应用，浏览评估结果和视频。"""

import argparse
import json
import os
import re
from pathlib import Path

from flask import Flask, jsonify, send_file, Response

MODELS = ["genie3", "hy1.5_worldplay", "lingbot", "matrix_game_2", "matrix_game_3", "happy_oyster"]

app = Flask(__name__)
PROJECT_ROOT = None
RESULTS_DIR = None
TEST_SUITE_DIR = None
CACHED_DATA = None


def configure_paths(root: Path):
    global PROJECT_ROOT, RESULTS_DIR, TEST_SUITE_DIR
    PROJECT_ROOT = root
    RESULTS_DIR = PROJECT_ROOT / "results" / "physics_batch"
    TEST_SUITE_DIR = PROJECT_ROOT / "test_suite" / "physics-v5"


def load_all_results():
    global CACHED_DATA
    if CACHED_DATA is not None:
        return CACHED_DATA
    all_data = {}
    for model in MODELS:
        fpath = RESULTS_DIR / model / "eval_v2_results_latest.json"
        if not fpath.exists():
            print(f"  [WARN] not found: {fpath}")
            continue
        with open(fpath) as f:
            raw = json.load(f)
        results = []
        for r in raw.get("results", []):
            results.append({
                "case_id": r["case_id"],
                "video_path": r["video_path"],
                "viewpoint": r.get("viewpoint", ""),
                "taxonomy": r.get("taxonomy", {}),
                "valid": r["valid"],
                "score": r["score"],
                "triggers": _simplify_triggers(r.get("triggers", [])),
            })
        all_data[model] = {
            "eval_meta": raw.get("eval_meta", {}),
            "results": results,
        }
        print(f"  [OK] {model}: {len(results)} cases")
    CACHED_DATA = all_data
    return all_data


def _simplify_triggers(triggers):
    out = []
    for t in triggers:
        item = {
            "id": t.get("id"),
            "role": t.get("role"),
            "question": t.get("question"),
            "expected_answer": t.get("expected_answer"),
            "final_answer": t.get("final_answer"),
            "final_matched": t.get("final_matched"),
            "eval_method": t.get("eval_method"),
        }
        if "batches" in t:
            item["num_batches"] = len(t["batches"])
            yes_count = sum(1 for b in t["batches"] if b.get("answer") == "yes")
            item["yes_batches"] = yes_count
        out.append(item)
    return out


def case_id_to_first_frame(case_id: str) -> Path | None:
    m = re.match(r"physics-(1st_data|3rd_data)-(\w+)-(\d+)", case_id)
    if not m:
        return None
    view, scene, num = m.groups()
    return TEST_SUITE_DIR / view / scene / num / "first_frame.png"


@app.route("/")
def index():
    data_json = json.dumps(load_all_results(), ensure_ascii=True)
    return HTML_PAGE.replace('"__INLINE_DATA_PLACEHOLDER__"', data_json)


@app.route("/api/data")
def api_data():
    return jsonify(load_all_results())


@app.route("/api/debug")
def api_debug():
    info = {
        "project_root": str(PROJECT_ROOT),
        "results_dir": str(RESULTS_DIR),
        "results_dir_exists": RESULTS_DIR.exists(),
        "test_suite_dir": str(TEST_SUITE_DIR),
        "test_suite_dir_exists": TEST_SUITE_DIR.exists(),
        "models_found": [],
    }
    for m in MODELS:
        fpath = RESULTS_DIR / m / "eval_v2_results_latest.json"
        info["models_found"].append({"model": m, "json_exists": fpath.exists()})
    return jsonify(info)


@app.route("/video/<path:vpath>")
def serve_video(vpath):
    full = PROJECT_ROOT / vpath
    if not full.exists():
        return f"Video not found: {full}", 404
    return send_file(full, mimetype="video/mp4", conditional=True)


@app.route("/first_frame/<case_id>")
def serve_first_frame(case_id):
    fp = case_id_to_first_frame(case_id)
    if fp is None or not fp.exists():
        return "Image not found", 404
    return send_file(fp, mimetype="image/png", conditional=True)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>PhyBench Case Viewer</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background:#f5f5f5; color:#333; }

.top-bar { background:#1a1a2e; color:#fff; padding:12px 24px; display:flex; align-items:center; gap:20px; flex-wrap:wrap; }
.top-bar h1 { font-size:18px; font-weight:600; white-space:nowrap; }
.top-bar select, .top-bar input { padding:6px 10px; border:1px solid #555; border-radius:4px; background:#16213e; color:#fff; font-size:13px; }
.top-bar select option { background:#16213e; }
.top-bar label { font-size:13px; color:#aaa; margin-right:4px; }
.filter-group { display:flex; align-items:center; gap:6px; }
.stats { margin-left:auto; font-size:13px; color:#7ec8e3; white-space:nowrap; }

.container { display:flex; height:calc(100vh - 52px); }

.case-list { width:420px; min-width:320px; overflow-y:auto; background:#fff; border-right:1px solid #ddd; }
.case-list table { width:100%; border-collapse:collapse; font-size:13px; }
.case-list th { position:sticky; top:0; background:#e8e8e8; padding:8px 6px; text-align:left; font-weight:600; border-bottom:2px solid #ccc; }
.case-list td { padding:6px; border-bottom:1px solid #eee; cursor:pointer; }
.case-list tr:hover td { background:#e3f2fd; }
.case-list tr.active td { background:#bbdefb; font-weight:600; }
.case-list .valid-tag { display:inline-block; padding:1px 6px; border-radius:3px; font-size:11px; font-weight:600; }
.case-list .valid-tag.yes { background:#c8e6c9; color:#2e7d32; }
.case-list .valid-tag.no { background:#ffcdd2; color:#c62828; }
.score-cell { font-family: monospace; font-weight:600; }
.score-high { color:#2e7d32; }
.score-mid { color:#f57f17; }
.score-low { color:#c62828; }

.detail-panel { flex:1; overflow-y:auto; padding:20px; }
.detail-panel .empty { text-align:center; color:#999; margin-top:100px; font-size:16px; }

.detail-header { display:flex; align-items:center; gap:16px; margin-bottom:16px; flex-wrap:wrap; }
.detail-header h2 { font-size:18px; }
.detail-header .badge { padding:3px 10px; border-radius:4px; font-size:13px; font-weight:600; }
.detail-header .badge.valid { background:#c8e6c9; color:#2e7d32; }
.detail-header .badge.invalid { background:#ffcdd2; color:#c62828; }

.media-row { display:flex; gap:16px; margin-bottom:20px; flex-wrap:wrap; }
.media-box { background:#000; border-radius:8px; overflow:hidden; position:relative; }
.media-box video { max-width:560px; max-height:380px; display:block; }
.media-box img { max-width:400px; max-height:380px; display:block; }
.media-box .label { position:absolute; top:8px; left:8px; background:rgba(0,0,0,0.7); color:#fff; padding:2px 8px; border-radius:4px; font-size:12px; }

.trigger-card { background:#fff; border:1px solid #ddd; border-radius:8px; padding:16px; margin-bottom:12px; }
.trigger-card h3 { font-size:14px; margin-bottom:8px; color:#1a1a2e; }
.trigger-card .row { display:flex; gap:8px; margin-bottom:4px; font-size:13px; }
.trigger-card .row .lbl { color:#888; min-width:80px; }
.trigger-card .matched { color:#2e7d32; font-weight:600; }
.trigger-card .unmatched { color:#c62828; font-weight:600; }

.compare-section { margin-top:24px; }
.compare-section h3 { font-size:16px; margin-bottom:12px; color:#1a1a2e; }
.compare-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(300px, 1fr)); gap:16px; }
.compare-card { background:#fff; border:1px solid #ddd; border-radius:8px; overflow:hidden; }
.compare-card .card-header { background:#e8e8e8; padding:8px 12px; font-weight:600; font-size:13px; display:flex; justify-content:space-between; }
.compare-card video { width:100%; display:block; }
.compare-card .no-video { padding:40px; text-align:center; color:#999; font-size:13px; }
</style>
</head>
<body>

<div class="top-bar">
  <h1>PhyBench Case Viewer</h1>
  <div class="filter-group">
    <label>Model:</label>
    <select id="f-model"><option value="">Loading...</option></select>
  </div>
  <div class="filter-group">
    <label>Status:</label>
    <select id="f-valid">
      <option value="all">All</option>
      <option value="valid">Valid</option>
      <option value="invalid">Invalid</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Domain:</label>
    <select id="f-domain"><option value="all">All</option></select>
  </div>
  <div class="filter-group">
    <label>Category:</label>
    <select id="f-category"><option value="all">All</option></select>
  </div>
  <div class="filter-group">
    <label>View:</label>
    <select id="f-viewpoint">
      <option value="all">All</option>
      <option value="fpv">FPV</option>
      <option value="tpv">TPV</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Search:</label>
    <input id="f-search" type="text" placeholder="case id...">
  </div>
  <div class="stats" id="stats-bar">-</div>
</div>

<div class="container">
  <div class="case-list">
    <table>
      <thead><tr><th>Case ID</th><th>Category</th><th>Score</th><th>Valid</th></tr></thead>
      <tbody id="case-tbody"></tbody>
    </table>
  </div>
  <div class="detail-panel" id="detail-panel">
    <div class="empty">Select a case from the left to view details</div>
  </div>
</div>

<script>
// Base URL: auto-detect from current page so it works behind reverse proxies (e.g. Jupyter notebook proxy)
const BASE = location.pathname.replace(/\/$/, '');

let DATA = "__INLINE_DATA_PLACEHOLDER__";
let currentModel = '';
let currentCaseId = null;

async function init() {
  try {
    if (typeof DATA === 'string') {
      const resp = await fetch(BASE + '/api/data');
      if (!resp.ok) throw new Error('API returned ' + resp.status);
      DATA = await resp.json();
    }
  } catch(e) {
    document.getElementById('stats-bar').textContent = 'ERROR: ' + e.message;
    document.getElementById('detail-panel').innerHTML = '<div class="empty">Failed to load data: ' + e.message + '<br>Visit <a href="' + BASE + '/api/debug">api/debug</a> to check paths.</div>';
    return;
  }
  const models = Object.keys(DATA);
  if (models.length === 0) {
    document.getElementById('stats-bar').textContent = 'ERROR: no models loaded';
    document.getElementById('detail-panel').innerHTML = '<div class="empty">No data loaded. Visit <a href="' + BASE + '/api/debug">api/debug</a></div>';
    return;
  }
  const sel = document.getElementById('f-model');
  sel.innerHTML = models.map(m => `<option value="${m}">${m}</option>`).join('');
  currentModel = models[0] || '';
  populateFilters();
  renderList();
  document.getElementById('f-model').addEventListener('change', e => { currentModel = e.target.value; currentCaseId = null; populateFilters(); renderList(); clearDetail(); });
  ['f-valid','f-domain','f-category','f-viewpoint'].forEach(id => document.getElementById(id).addEventListener('change', renderList));
  document.getElementById('f-search').addEventListener('input', renderList);
}

function populateFilters() {
  const results = (DATA[currentModel] || {}).results || [];
  const domains = new Set(), categories = new Set();
  results.forEach(r => {
    if (r.taxonomy.domain) domains.add(r.taxonomy.domain);
    if (r.taxonomy.category) categories.add(r.taxonomy.category);
  });
  const domSel = document.getElementById('f-domain');
  domSel.innerHTML = '<option value="all">All</option>' + [...domains].sort().map(d => `<option value="${d}">${d}</option>`).join('');
  const catSel = document.getElementById('f-category');
  catSel.innerHTML = '<option value="all">All</option>' + [...categories].sort().map(c => `<option value="${c}">${c}</option>`).join('');
}

function getFiltered() {
  const results = (DATA[currentModel] || {}).results || [];
  const fValid = document.getElementById('f-valid').value;
  const fDomain = document.getElementById('f-domain').value;
  const fCat = document.getElementById('f-category').value;
  const fView = document.getElementById('f-viewpoint').value;
  const fSearch = document.getElementById('f-search').value.toLowerCase();
  return results.filter(r => {
    if (fValid === 'valid' && !r.valid) return false;
    if (fValid === 'invalid' && r.valid) return false;
    if (fDomain !== 'all' && r.taxonomy.domain !== fDomain) return false;
    if (fCat !== 'all' && r.taxonomy.category !== fCat) return false;
    if (fView !== 'all' && r.viewpoint !== fView) return false;
    if (fSearch && !r.case_id.toLowerCase().includes(fSearch)) return false;
    return true;
  });
}

function renderList() {
  const filtered = getFiltered();
  const all = (DATA[currentModel] || {}).results || [];
  const validCount = all.filter(r => r.valid).length;
  const avgScore = validCount > 0 ? (all.filter(r => r.valid).reduce((s, r) => s + r.score, 0) / validCount).toFixed(4) : '-';
  document.getElementById('stats-bar').textContent =
    `${currentModel}: ${all.length} cases | Valid: ${validCount} | Avg: ${avgScore} | Showing: ${filtered.length}`;
  const tbody = document.getElementById('case-tbody');
  tbody.innerHTML = filtered.map(r => {
    const sc = r.valid ? r.score.toFixed(2) : '-1';
    const scClass = !r.valid ? 'score-low' : r.score >= 0.7 ? 'score-high' : r.score >= 0.3 ? 'score-mid' : 'score-low';
    const active = r.case_id === currentCaseId ? ' class="active"' : '';
    return `<tr${active} data-id="${r.case_id}" onclick="selectCase('${r.case_id}')">
      <td>${r.case_id.replace('physics-','')}</td>
      <td>${r.taxonomy.domain}/${r.taxonomy.category}</td>
      <td class="score-cell ${scClass}">${sc}</td>
      <td><span class="valid-tag ${r.valid?'yes':'no'}">${r.valid?'Valid':'Invalid'}</span></td>
    </tr>`;
  }).join('');
}

function clearDetail() {
  document.getElementById('detail-panel').innerHTML = '<div class="empty">Select a case from the left to view details</div>';
}

function selectCase(caseId) {
  currentCaseId = caseId;
  const results = (DATA[currentModel] || {}).results || [];
  const r = results.find(x => x.case_id === caseId);
  if (!r) return;

  renderList();

  const vp = r.video_path.replace(/^\.\//, '');
  const panel = document.getElementById('detail-panel');

  let triggersHtml = r.triggers.map(t => {
    const matchClass = t.final_matched ? 'matched' : (t.final_matched === false ? 'unmatched' : '');
    const matchText = t.final_matched ? 'Matched' : (t.final_matched === false ? 'Not Matched' : '-');
    let extraInfo = '';
    if (t.num_batches !== undefined) {
      extraInfo = `<div class="row"><span class="lbl">Batches:</span> ${t.yes_batches}/${t.num_batches} yes</div>`;
    }
    return `<div class="trigger-card">
      <h3>${t.id} [${t.role}] ${t.eval_method ? '(' + t.eval_method + ')' : ''}</h3>
      <div class="row"><span class="lbl">Question:</span> ${t.question}</div>
      <div class="row"><span class="lbl">Expected:</span> ${t.expected_answer}</div>
      <div class="row"><span class="lbl">Answer:</span> <span class="${matchClass}">${t.final_answer || '-'} (${matchText})</span></div>
      ${extraInfo}
    </div>`;
  }).join('');

  let compareHtml = '';
  const otherModels = Object.keys(DATA).filter(m => m !== currentModel);
  const compareCards = [];
  for (const m of otherModels) {
    const mr = (DATA[m].results || []).find(x => x.case_id === caseId);
    if (mr) {
      const mvp = mr.video_path.replace(/^\.\//, '');
      const msc = mr.valid ? mr.score.toFixed(2) : '-1';
      const mscClass = !mr.valid ? 'score-low' : mr.score >= 0.7 ? 'score-high' : mr.score >= 0.3 ? 'score-mid' : 'score-low';
      compareCards.push(`<div class="compare-card">
        <div class="card-header"><span>${m}</span><span class="score-cell ${mscClass}">${msc}</span></div>
        <video controls preload="metadata" src="${BASE}/video/${mvp}"></video>
      </div>`);
    } else {
      compareCards.push(`<div class="compare-card">
        <div class="card-header"><span>${m}</span><span class="score-cell score-low">N/A</span></div>
        <div class="no-video">No video</div>
      </div>`);
    }
  }
  if (compareCards.length > 0) {
    compareHtml = `<div class="compare-section">
      <h3>Cross-Model Comparison</h3>
      <div class="compare-grid">${compareCards.join('')}</div>
    </div>`;
  }

  panel.innerHTML = `
    <div class="detail-header">
      <h2>${r.case_id}</h2>
      <span class="badge ${r.valid ? 'valid' : 'invalid'}">${r.valid ? 'Valid' : 'Invalid'}</span>
      <span class="score-cell" style="font-size:18px;">${r.valid ? r.score.toFixed(2) : '-1'}</span>
      <span style="color:#888; font-size:13px;">${r.taxonomy.domain} / ${r.taxonomy.category} | ${r.viewpoint}</span>
    </div>
    <div class="media-row">
      <div class="media-box">
        <span class="label">${currentModel}</span>
        <video controls autoplay muted preload="auto" src="${BASE}/video/${vp}"></video>
      </div>
      <div class="media-box">
        <span class="label">First Frame</span>
        <img src="${BASE}/first_frame/${r.case_id}" onerror="this.parentElement.style.display='none'">
      </div>
    </div>
    <h3 style="margin-bottom:8px;">Triggers</h3>
    ${triggersHtml}
    ${compareHtml}
  `;
}

init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhyBench Case Viewer")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--project-root", type=str, default=None,
                        help="Override project root (default: auto-detect from script location)")
    args = parser.parse_args()

    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent.parent
    configure_paths(root)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Results dir:  {RESULTS_DIR}  (exists: {RESULTS_DIR.exists()})")
    print(f"Test suite:   {TEST_SUITE_DIR}  (exists: {TEST_SUITE_DIR.exists()})")
    print("Pre-loading data...")
    data = load_all_results()
    if not data:
        print("[ERROR] No model data found! Check that results dir is correct.")
    print(f"Starting at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
