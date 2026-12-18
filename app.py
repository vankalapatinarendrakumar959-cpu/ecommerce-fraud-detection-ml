"""
Local Interactive Web UI for Classical ML Fraud Detection, Phishing Link Verification,
and Live Custom Dataset Upload / Batch Transaction Checking.
"""

import csv
import json
import os
import sys
import tempfile
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)

from demo import load_champion, predict_transaction
from src.custom_dataset_service import score_transaction_csv, train_on_new_dataset
from src.phishing_detector import load_phishing_detector, predict_url

ACTIVE_TXN_PKG = load_champion()
ACTIVE_PHISH_PKG = None  # Lazy-loaded on first URL check or preloaded if available
reports_dir = os.path.join(base_dir, "reports")
uploads_dir = os.path.join(base_dir, "data", "uploaded")
os.makedirs(uploads_dir, exist_ok=True)


def get_phish_pkg():
    global ACTIVE_PHISH_PKG
    if ACTIVE_PHISH_PKG is None:
        ACTIVE_PHISH_PKG = load_phishing_detector()
    return ACTIVE_PHISH_PKG


def load_benchmark_rows():
    csv_path = os.path.join(reports_dir, "test_evaluation_comparison.csv")
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_audit():
    audit_path = os.path.join(reports_dir, "dataset_audit.json")
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_sample_transactions():
    data_path = ACTIVE_TXN_PKG.get("metadata", {}).get("data_path", os.path.join(base_dir, "data", "creditcard.csv"))
    fallback_path = os.path.join(base_dir, "data", "sample_new_transactions.csv")
    chosen_path = data_path if os.path.exists(data_path) else fallback_path
    samples = {}
    if os.path.exists(chosen_path):
        df = pd.read_csv(chosen_path, nrows=20000)
        target_col = ACTIVE_TXN_PKG.get("metadata", {}).get("target_col", "Class")
        if target_col not in df.columns:
            target_col = "Class" if "Class" in df.columns else None
        drop_cols = [c for c in [target_col, "payment_url", "url", "URL"] if c and c in df.columns]
        if target_col:
            genuine_pool = df[df[target_col] == 0]
            fraud_pool = df[df[target_col] == 1]
            if len(genuine_pool) > 0:
                idx = 42 if len(genuine_pool) > 42 else 0
                row = genuine_pool.iloc[idx].drop(labels=drop_cols).to_dict()
                samples["genuine"] = {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in row.items()}
            if len(fraud_pool) > 0:
                idx1 = 10 if len(fraud_pool) > 10 else 0
                row1 = fraud_pool.iloc[idx1].drop(labels=drop_cols).to_dict()
                samples["fraud_1"] = {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in row1.items()}
            if len(fraud_pool) > 1:
                idx2 = 25 if len(fraud_pool) > 25 else 1
                row2 = fraud_pool.iloc[idx2].drop(labels=drop_cols).to_dict()
                samples["fraud_2"] = {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in row2.items()}
    return samples


def build_html():
    champ_name = ACTIVE_TXN_PKG["model_name"]
    cutoff_pct = f"{ACTIVE_TXN_PKG['optimal_threshold'] * 100:.2f}%"
    summary = ACTIVE_TXN_PKG.get("test_summary", {})
    pr_auc = f"{summary.get('PR-AUC', 0):.4f}"
    recall = f"{summary.get('Recall', 0) * 100:.2f}%"
    fpr = f"{summary.get('False Positive Rate (FPR)', 0) * 100:.3f}%"
    audit = load_audit()
    rows = load_benchmark_rows()

    table_rows_html = ""
    for r in rows:
        name = r.get("", "")
        rec = f"{float(r.get('Recall', 0)) * 100:.2f}%"
        prec = f"{float(r.get('Precision', 0)) * 100:.2f}%"
        f1 = f"{float(r.get('F1-Score', 0)):.4f}"
        prauc = f"{float(r.get('PR-AUC', 0)):.4f}"
        rfpr = f"{float(r.get('False Positive Rate (FPR)', 0)) * 100:.3f}%"
        tp = int(float(r.get("TP", 0)))
        fp = int(float(r.get("FP", 0)))
        table_rows_html += (
            f"<tr><td>{name}</td><td>{rec}</td><td>{prec}</td><td>{f1}</td>"
            f"<td>{prauc}</td><td>{rfpr}</td><td>{tp}</td><td>{fp:,}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Classical ML Fraud & Phishing Link Verification</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 20px; }}
    .grid4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
    .feat-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 10px; max-height: 220px; overflow-y: auto; }}
    label {{ font-size: 11px; color: #94a3b8; display: block; margin-bottom: 3px; }}
    input, select {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px; font-size: 13px; }}
    button {{ background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 9px 14px; cursor: pointer; font-weight: 600; margin-right: 8px; margin-top: 6px; }}
    button.sec {{ background: #334155; }}
    button.green {{ background: #059669; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; }}
    img {{ width: 100%; border-radius: 8px; border: 1px solid #334155; background: #fff; }}
    .val {{ font-size: 26px; font-weight: 800; color: #38bdf8; margin-top: 6px; }}
    .ok {{ color: #34d399; font-weight: 800; font-size: 18px; }}
    .bad {{ color: #f87171; font-weight: 800; font-size: 18px; }}
    .box {{ margin-top: 14px; padding: 14px; background: #0f172a; border-radius: 8px; border: 1px solid #334155; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Adaptive E-Commerce Transaction Fraud Detection & Phishing Link Verification (Classical ML Only)</h1>
    <p style="color:#94a3b8">Active Transaction Model: <strong id="activeModel">{champ_name}</strong> | Dataset Rows: {audit.get('total_rows', 0):,} | Adaptive Cutoff: <strong id="activeCutoff">{cutoff_pct}</strong></p>

    <div class="grid4">
      <div class="card"><div>Champion Test PR-AUC</div><div class="val">{pr_auc}</div></div>
      <div class="card"><div>Champion Test Recall</div><div class="val">{recall}</div></div>
      <div class="card"><div>Champion Test FPR</div><div class="val">{fpr}</div></div>
      <div class="card"><div>Adaptive Cutoff</div><div class="val">{cutoff_pct}</div></div>
    </div>

    <!-- SECTION 1: LIVE URL + TRANSACTION VERIFIER -->
    <div class="grid2">
      <div class="card">
        <h2>1. Live Phishing Link Check</h2>
        <p style="color:#94a3b8; font-size:13px;">Check any checkout, payment, or login URL using our classical ML phishing classifier.</p>
        <label>Payment / Checkout URL</label>
        <input id="urlInput" type="text" value="http://paypa1-secure-verify.xyz/login?cmd=update" />
        <div style="margin-top:8px;">
          <button onclick="checkUrl()">Check Link</button>
          <button class="sec" onclick="document.getElementById('urlInput').value='https://www.amazon.com/gp/cart/view.html'; checkUrl();">Test Legitimate URL</button>
          <button class="sec" onclick="document.getElementById('urlInput').value='http://192.168.1.20/apple-verify/login.php'; checkUrl();">Test Phishing URL</button>
        </div>
        <div id="urlVerdict" class="box">Enter a URL and click Check Link.</div>
      </div>

      <div class="card">
        <h2>2. Live Single Transaction Audit</h2>
        <div style="margin-bottom: 8px;">
          <button class="sec" onclick="loadSample('genuine')">Load Genuine</button>
          <button class="sec" onclick="loadSample('fraud_1')">Load Fraud #1</button>
          <button class="sec" onclick="loadSample('fraud_2')">Load Fraud #2</button>
          <button onclick="predictNow()">Verify Transaction</button>
        </div>
        <div id="feats" class="feat-grid"></div>
        <div id="verdict" class="box"></div>
      </div>
    </div>

    <!-- SECTION 2: ADD NEW DATASET / BATCH CSV CHECKER -->
    <div class="card">
      <h2>3. Add New CSV Dataset &amp; Live Verification</h2>
      <p style="color:#94a3b8; font-size:13px;">Upload any new CSV file to either <strong>(A) Verify every transaction row (Genuine vs Fraud + optional URL column)</strong> using the trained ML model, or <strong>(B) Train all 3 classical ML models live on your new labelled dataset</strong>.</p>
      <div class="grid2">
        <div>
          <label>Select CSV Dataset File (.csv)</label>
          <input id="csvFileInput" type="file" accept=".csv" />
        </div>
        <div>
          <label>Action Mode</label>
          <select id="csvMode">
            <option value="score">Score / Check Transactions in CSV (Genuine vs Fraud + URL Check)</option>
            <option value="train">Train New Classical ML Models on This Labelled CSV</option>
          </select>
        </div>
      </div>
      <div style="margin-top:10px;">
        <button class="green" onclick="uploadAndRunCsv()">Upload &amp; Run Live Check</button>
      </div>
      <div id="csvResultBox" class="box" style="display:none; overflow-x:auto;"></div>
    </div>

    <!-- SECTION 3: BENCHMARK TABLE & PLOTS -->
    <div class="card">
      <h2>Untouched Test Set Comparison</h2>
      <table>
        <thead><tr><th>Model &amp; Threshold</th><th>Recall</th><th>Precision</th><th>F1-Score</th><th>PR-AUC</th><th>FPR</th><th>TP</th><th>FP</th></tr></thead>
        <tbody>{table_rows_html}</tbody>
      </table>
    </div>

    <div class="grid2">
      <div class="card"><h3>Confusion Matrices</h3><img src="/reports/confusion_matrices.png" /></div>
      <div class="card"><h3>Threshold Sensitivity</h3><img src="/reports/threshold_sensitivity_curves.png" /></div>
      <div class="card"><h3>Precision-Recall Curves</h3><img src="/reports/precision_recall_curves.png" /></div>
      <div class="card"><h3>Random Forest Feature Importance</h3><img src="/reports/random_forest_feature_importance.png" /></div>
    </div>
  </div>

  <script>
    let samples = {{}};
    async function init() {{
      const r = await fetch('/api/samples');
      samples = await r.json();
      if (samples.genuine) loadSample('genuine');
      checkUrl();
    }}
    function loadSample(k) {{
      const box = document.getElementById('feats');
      box.innerHTML = '';
      for (const [col, val] of Object.entries(samples[k] || {{}})) {{
        box.innerHTML += `<div><label>${{col}}</label><input id="f_${{col}}" type="text" value="${{val}}" /></div>`;
      }}
      predictNow();
    }}
    async function predictNow() {{
      const txn = {{}};
      document.querySelectorAll('#feats input').forEach(el => {{
        const v = el.value;
        txn[el.id.replace('f_', '')] = isNaN(v) || v === '' ? v : parseFloat(v);
      }});
      const r = await fetch('/api/predict', {{
        method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(txn)
      }});
      const res = await r.json();
      const cls = res.is_fraud_predicted ? 'bad' : 'ok';
      document.getElementById('verdict').innerHTML = `
        <div class="${{cls}}">${{res.classification}}</div>
        <div>Fraud Risk Score: <strong>${{(res.fraud_probability * 100).toFixed(2)}}%</strong> | Cutoff: <strong>${{(res.optimal_threshold * 100).toFixed(2)}}%</strong></div>
        <div>Risk Tier: ${{res.risk_tier}} | Action: <strong>${{res.recommended_action}}</strong></div>
      `;
    }}
    async function checkUrl() {{
      const urlVal = document.getElementById('urlInput').value;
      const r = await fetch('/api/check_url', {{
        method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{url: urlVal}})
      }});
      const res = await r.json();
      if (res.error) {{
        document.getElementById('urlVerdict').innerHTML = `<div class="bad">${{res.error}}</div>`;
        return;
      }}
      const cls = res.is_phishing ? 'bad' : 'ok';
      const sigs = (res.risk_signals || []).map(s => `<li>${{s}}</li>`).join('');
      document.getElementById('urlVerdict').innerHTML = `
        <div class="${{cls}}">${{res.classification}}</div>
        <div>Phishing Risk Score: <strong>${{(res.phishing_probability * 100).toFixed(2)}}%</strong> (Model: ${{res.model_name}})</div>
        <ul style="margin:6px 0 0 18px; font-size:12px; color:#cbd5e1;">${{sigs}}</ul>
      `;
    }}
    async function uploadAndRunCsv() {{
      const fileEl = document.getElementById('csvFileInput');
      if (!fileEl.files.length) {{ alert('Please select a .csv file first.'); return; }}
      const mode = document.getElementById('csvMode').value;
      const text = await fileEl.files[0].text();
      const box = document.getElementById('csvResultBox');
      box.style.display = 'block';
      box.innerHTML = 'Processing dataset with classical ML...';

      const r = await fetch('/api/upload_csv', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{ filename: fileEl.files[0].name, mode: mode, csv_text: text }})
      }});
      const data = await r.json();
      if (data.error) {{
        box.innerHTML = `<div class="bad">Error: ${{data.error}}</div>`;
        return;
      }}
      if (mode === 'score') {{
        let gt = '';
        if (data.summary.ground_truth_metrics) {{
          const m = data.summary.ground_truth_metrics;
          gt = `<div>Ground-Truth Verification -> Recall: <strong>${{(m.Recall*100).toFixed(2)}}%</strong> | Precision: <strong>${{(m.Precision*100).toFixed(2)}}%</strong> | FPR: <strong>${{(m['False Positive Rate (FPR)']*100).toFixed(3)}}%</strong></div>`;
        }}
        let hdr = data.columns.map(c => `<th>${{c}}</th>`).join('');
        let body = data.preview_rows.map(row => `<tr>${{data.columns.map(c => `<td>${{row[c] ?? ''}}</td>`).join('')}}</tr>`).join('');
        box.innerHTML = `
          <div class="ok">Batch Verification Complete (${{data.summary.total_checked}} rows)</div>
          <div>Genuine: <strong>${{data.summary.genuine_count}}</strong> | Flagged Fraud: <strong style="color:#f87171">${{data.summary.flagged_fraud_count}}</strong></div>
          ${{gt}}
          <table style="margin-top:10px;"><thead><tr>${{hdr}}</tr></thead><tbody>${{body}}</tbody></table>
        `;
      }} else {{
        document.getElementById('activeModel').innerText = data.champion_model;
        document.getElementById('activeCutoff').innerText = (data.optimal_threshold * 100).toFixed(2) + '%';
        let hdr = '<th>Model</th><th>Recall</th><th>Precision</th><th>F1</th><th>PR-AUC</th><th>FPR</th>';
        let body = data.metrics_rows.map(r => `<tr><td>${{r.name}}</td><td>${{(r.Recall*100).toFixed(2)}}%</td><td>${{(r.Precision*100).toFixed(2)}}%</td><td>${{r['F1-Score'].toFixed(4)}}</td><td>${{r['PR-AUC'].toFixed(4)}}</td><td>${{(r['False Positive Rate (FPR)']*100).toFixed(3)}}%</td></tr>`).join('');
        box.innerHTML = `
          <div class="ok">Trained Classical ML Models on New Dataset! Active Champion: ${{data.champion_model}}</div>
          <table style="margin-top:10px;"><thead><tr>${{hdr}}</tr></thead><tbody>${{body}}</tbody></table>
        `;
      }}
    }}
    window.onload = init;
  </script>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ["/", "/index.html"]:
            html = build_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html)
        elif path == "/health":
            self._send_json({"status": "ok", "model": ACTIVE_TXN_PKG["model_name"]})
        elif path == "/api/samples":
            self._send_json(load_sample_transactions())
        elif path.startswith("/reports/"):
            fp = os.path.join(reports_dir, os.path.basename(path))
            if os.path.exists(fp):
                self.send_response(200)
                ctype = "image/png" if fp.endswith(".png") else "text/csv"
                self.send_header("Content-Type", ctype)
                self.end_headers()
                with open(fp, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        global ACTIVE_TXN_PKG
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
            if self.path == "/api/predict":
                self._send_json(predict_transaction(payload, ACTIVE_TXN_PKG))
            elif self.path == "/api/check_url":
                self._send_json(predict_url(payload.get("url", ""), get_phish_pkg()))
            elif self.path == "/api/upload_csv":
                safe_name = os.path.basename(payload.get("filename", "uploaded.csv")) or "uploaded.csv"
                dest = os.path.join(uploads_dir, safe_name)
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(payload.get("csv_text", ""))
                mode = payload.get("mode", "score")
                if mode == "train":
                    pkg, df_comp = train_on_new_dataset(dest, save_as_active=True)
                    ACTIVE_TXN_PKG = pkg
                    metrics_rows = []
                    for idx, row in df_comp.iterrows():
                        d = row.to_dict()
                        d["name"] = idx
                        metrics_rows.append(d)
                    self._send_json({
                        "champion_model": pkg["model_name"],
                        "optimal_threshold": pkg["optimal_threshold"],
                        "metrics_rows": metrics_rows,
                    })
                else:
                    df_out, summary = score_transaction_csv(dest, ACTIVE_TXN_PKG)
                    preview = df_out.head(25).fillna("").to_dict(orient="records")
                    self._send_json({
                        "summary": summary,
                        "columns": list(df_out.columns),
                        "preview_rows": preview,
                    })
            else:
                self.send_error(404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def log_message(self, format, *args):
        pass


def run_server(port=None):
    if port is None:
        port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0")
    httpd = HTTPServer((host, port), DashboardHandler)
    print(f"Dashboard running at http://127.0.0.1:{port} (listening on {host}:{port})")
    httpd.serve_forever()


if __name__ == "__main__":
    run_server()
