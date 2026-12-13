"""Build a single self-contained static HTML version of the ReplenishAI dashboard.

Keeps static/index.html as is and replaces only its api() helper with an in-page version that
answers the same routes from data embedded at build time, following replenishai/service.py:
  /series, /forecast, /replenish, /compare  -> computed from artifacts/ exactly like the API
  /chat                                     -> not available (needs the server and an LLM key)

Usage: python scripts/build_static.py [--artifacts DIR] [--real-results FILE] [--out FILE]
  --artifacts     artifacts for the interactive demo. MUST be synthetic: the page embeds daily
                  sales, and the M5 competition rules forbid redistributing them (default: artifacts/)
  --real-results  results.json of a real-M5 run, shown as an extra card with aggregate numbers only
                  (default: docs/results-m5-ca1.json, skipped if missing)
  --out           output file (default: site/index.html, git-ignored)
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

repo = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--artifacts", type=Path, default=repo / "artifacts")
ap.add_argument("--real-results", type=Path, default=repo / "docs" / "results-m5-ca1.json")
ap.add_argument("--out", type=Path, default=repo / "site" / "index.html")
args = ap.parse_args()
art, out = args.artifacts, args.out
results = json.loads((art / "results.json").read_text(encoding="utf-8"))
if results["data_source"] != "synthetic":
    sys.exit(f"{art} holds '{results['data_source']}' results. The demo embeds daily sales, so build it from "
             "synthetic artifacts (M5 rules forbid redistributing the data): pass --artifacts <synthetic dir>.")
f = pd.read_csv(art / "holdout_forecasts.csv").sort_values(["id", "date"])
stats = pd.read_csv(art / "series_stats.csv").set_index("id")

dates = sorted(f["date"].unique().tolist())
series = {}
for sid, g in f.groupby("id"):
    assert g["date"].tolist() == dates, sid
    series[sid] = {
        "item": g["item_id"].iloc[0], "store": g["store_id"].iloc[0],
        "sales": [float(x) for x in g["sales"]],
        "pred": [float(x) for x in g["pred_lightgbm"]],
        "sigma": float(stats.loc[sid, "sigma"]),
    }
data = {"results": results, "dates": dates, "series": series, "horizon": 28}

html = (repo / "static" / "index.html").read_text(encoding="utf-8")

start = html.index("async function api(path, opts) {")
end = html.index("function errorBox(")
shim = r"""// Static build: the same routes as the FastAPI service, answered in the page from embedded data.
// Mirrors replenishai/service.py and replenishai/policy.py (same rounding, limits and errors).
const DATA = __DATA__;
const DATA_NOTES = { synthetic: "合成資料（synthetic）產生的結果，不代表真實零售表現。", m5: "資料來源：M5（Walmart）公開資料集。" };
const src = () => ({ data_source: DATA.results.data_source, data_note: DATA_NOTES[DATA.results.data_source] || "" });
const r4 = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
class HttpError extends Error { constructor(status, detail) { super(`伺服器回應 ${status}：${detail}`); } }

// Inverse standard normal CDF (Acklam), |error| < 1.2e-9: same z as scipy.stats.norm.ppf to 4 decimals.
function normPpf(p) {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  let q, r, x;
  if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  else if (p <= 1 - pl) { q = p - 0.5; r = q*q; x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1); }
  else { q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  // one Newton step with erf for extra accuracy
  const e = 0.5 * (1 + erf(x / Math.SQRT2)) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
  return x - u / (1 + x * u / 2);
}
function erf(x) {  // Abramowitz-Stegun 7.1.26 is too coarse; use a series/continued-fraction pair
  const t = Math.abs(x);
  if (t < 3) { let sum = t, term = t, n = 0; while (Math.abs(term) > 1e-16 * Math.abs(sum)) { n++; term *= -t * t / n; sum += term / (2 * n + 1); } return Math.sign(x) * 2 / Math.sqrt(Math.PI) * sum; }
  let f = 0; for (let k = 60; k >= 1; k--) f = (k / 2) / (t + f);
  return Math.sign(x) * (1 - Math.exp(-t * t) / Math.sqrt(Math.PI) / (t + f));
}

function findSeries(item_id, store_id) {
  const all = Object.entries(DATA.series);
  if (!all.some(([, s]) => s.item === item_id)) throw new HttpError(404, `item_id not found: ${item_id}`);
  if (!all.some(([, s]) => s.store === store_id)) throw new HttpError(404, `store_id not found: ${store_id}`);
  const hit = all.find(([, s]) => s.item === item_id && s.store === store_id);
  if (!hit) throw new HttpError(404, `no series for item_id=${item_id}, store_id=${store_id}`);
  return hit[1];
}

const ROUTES = {
  "/series": () => {
    const by = {};
    for (const s of Object.values(DATA.series)) (by[s.store] = by[s.store] || []).push(s.item);
    for (const k in by) by[k].sort();
    return { ...src(), stores: Object.keys(by).sort(), items_by_store: by };
  },
  "/forecast": (q) => {
    const s = findSeries(q.get("item_id"), q.get("store_id"));
    const forecast = DATA.dates.map((date, i) => ({ date, pred: r4(s.pred[i], 4), actual: s.sales[i] }));
    return { item_id: s.item, store_id: s.store, ...src(), model: "lightgbm",
             forecast_origin: DATA.results.origins.slice(-1)[0], horizon_days: forecast.length, forecast };
  },
  "/replenish": (q, b) => {
    const { item_id, store_id, on_hand, lead_time_days: L, service_level: sl, moq = 0 } = b;
    if (!(on_hand >= 0)) throw new HttpError(422, "on_hand must be >= 0");
    if (!(L >= 1 && L <= DATA.horizon)) throw new HttpError(422, `lead_time_days must be between 1 and ${DATA.horizon}`);
    if (!(sl >= 0.5 && sl <= 0.999)) throw new HttpError(422, "service_level must be between 0.5 and 0.999");
    if (!(moq >= 0)) throw new HttpError(422, "moq must be >= 0");
    const s = findSeries(item_id, store_id);
    const mu = s.pred.slice(0, L).reduce((x, y) => x + y, 0) / L;   // forecast over the next L days
    const z = normPpf(sl);
    const rop = mu * L + z * s.sigma * Math.sqrt(L);
    const gap = rop - on_hand;
    const order_qty = gap <= 0 ? 0 : Math.max(moq, Math.ceil(gap));
    return { item_id, store_id, ...src(), reorder_point: r4(rop, 3), safety_stock: r4(rop - mu * L, 3), order_qty,
             mu_daily: r4(mu, 4), sigma_daily: r4(s.sigma, 4), z: r4(z, 4), inventory_position: on_hand };
  },
  "/compare": () => {
    const r = DATA.results;
    const strategies = Object.entries(r.cost).map(([name, cost]) => ({ name, ...cost, ...(r.accuracy[name] || {}) }));
    return { ...src(), horizon_days: DATA.horizon, origins: r.origins, lead_time_days: r.lead_time,
             service_level: r.service_level, cost_params: r.cost_params, cost_params_note: "假設值（待確認）：M5 沒有真實成本資料。",
             baseline: "moving_avg_28", strategies, sensitivity: r.sensitivity || [], bootstrap_vs_baseline: r.bootstrap_vs_ma28 || {} };
  },
  "/chat": () => { throw new Error("靜態網頁版沒有 LLM 助理：它需要後端伺服器與 Gemini API key。完整版程式碼見 GitHub。"); },
};

async function api(path, opts) {
  const [route, qs] = path.split("?");
  const handler = ROUTES[route];
  if (!handler) throw new HttpError(404, "Not Found");
  const body = opts && opts.body ? JSON.parse(opts.body) : null;
  return handler(new URLSearchParams(qs || ""), body);
}

"""
html = html[:start] + shim.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))) + html[end:]

# Header comment and chat note describe the static build honestly.
html = html.replace(
    "FR-10 dashboard (M4). One static file, served by FastAPI at \"/\". It only CALLS the API:",
    "STATIC BUILD of the FR-10 dashboard: api() is replaced by an in-page version answering from embedded artifacts.\n  Original: one static file, served by FastAPI at \"/\". It only CALLS the API:", 1)
html = html.replace(
    "需要伺服器設定 GEMINI_API_KEY。</p>",
    "需要伺服器設定 GEMINI_API_KEY。<strong>這個靜態網頁版不提供助理。</strong></p>", 1)
footer = ('<footer style="max-width:1040px;margin:0 auto;padding:0 16px 32px;color:var(--muted);font-size:13px">'
          '靜態網頁版：預測、補貨計算與成本比較用的是建置時嵌入的實驗結果，計算方式與 FastAPI 服務相同（ROP = μ·L + z·σ·√L）。'
          f'資料預測原點 {results["origins"][-1]}。原始碼：'
          '<a href="https://github.com/benson122691-source/replenish" target="_blank" rel="noopener">github.com/benson122691-source/replenish</a></footer>\n')
html = html.replace("</main>", "</main>\n" + footer, 1)
html = html.replace(
    "<title>ReplenishAI</title>",
    "<title>ReplenishAI 補貨決策看板</title>\n"
    '<meta name="claude:search" content="需求預測與補貨決策看板的靜態網頁版：選門市和品項，看 28 天銷量預測，輸入庫存、交期、服務水準與最小訂購量，算出再訂購點與建議訂購量。下方用持有加缺貨成本比較季節性 naive、移動平均、TSB、LightGBM 等預測方法，並附 bootstrap 信賴區間。也能上傳自己的每日銷售 CSV，在瀏覽器內回測三種預測方法的成本並算出每個品項的建議訂購量。範例資料為 M5 格式的合成資料。">',
    1)
if args.real_results.exists():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _real_card import real_card
    real = json.loads(args.real_results.read_text(encoding="utf-8"))
    html = html.replace('  <section class="card" id="own-data">',
                        real_card(real) + '  <section class="card" id="own-data">', 1)
assert html.count("async function api(") == 1
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8")
print("wrote", out, len(html) // 1024, "KB")
