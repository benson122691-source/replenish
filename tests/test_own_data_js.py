"""FR-12: the in-browser "用你自己的銷售資料" core must compute what the Python code computes.

The JavaScript between the `own-data core start/end` markers in static/index.html is run under
Node on a CSV made from the M5-format data, and compared with replenishai/baselines.py,
replenishai/simulate.py and replenishai/policy.py on the same series. Skipped without Node or data.
TC-26 in docs/06-test-plan.md.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from replenishai.baselines import moving_average, seasonal_naive, tsb
from replenishai.data import HORIZON, load_m5
from replenishai.policy import order_quantity, reorder_point, z_from_service_level
from replenishai.simulate import CostParams, series_stats, simulate_series

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None or not (RAW / "sales_train_evaluation.csv").exists(),
    reason="needs Node.js and data/raw (run scripts/run_experiment.py once)")

RUNNER = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const a = html.indexOf("// ---- own-data core start"), b = html.indexOf("// ---- own-data core end");
eval(html.slice(a, b));
const csv = fs.readFileSync(process.argv[3], "utf8");
const opts = JSON.parse(process.argv[4]);
const parsed = odParseCsv(csv);
const res = odAnalyze(parsed, opts);
const preds = {};
for (const k of res.usable) {
  const train = parsed.series[k].y.slice(0, -28);
  preds[k] = { seasonal_naive: odSeasonalNaive(train), moving_avg_28: odMovingAvg(train), tsb: odTsb(train),
               sigma: odSigma(train), price: parsed.series[k].price };
}
const sample = odParseCsv(odSampleCsv());
process.stdout.write(JSON.stringify({ res, preds, z99: odZ(0.99), z95: odZ(0.95), z50: odZ(0.5),
  sampleItems: Object.keys(sample.series).length, sampleDays: Object.values(sample.series)[0].y.length }));
"""

OPTS = {"lead": 7, "sl": 0.95, "moq": 0, "stockoutRatio": 0.4, "method": "auto"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    df = load_m5(RAW)
    keep = sorted(df["id"].unique())[:40]
    df = df[df["id"].isin(keep)].sort_values(["id", "date"])
    tmp = tmp_path_factory.mktemp("od")
    csv = tmp / "sales.csv"
    out = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))[["date", "id", "sales", "sell_price"]]
    out.columns = ["date", "item", "sales", "price"]
    out.to_csv(csv, index=False)
    js = tmp / "runner.js"
    js.write_text(RUNNER, encoding="utf-8")
    r = subprocess.run([NODE, str(js), str(ROOT / "static" / "index.html"), str(csv), json.dumps(OPTS)],
                       capture_output=True, text=True, check=True, timeout=120)
    return df, json.loads(r.stdout)


def test_forecasts_sigma_and_costs_match_python(run):
    df, js = run
    origin = df["date"].max() - pd.Timedelta(days=HORIZON)
    train, test = df[df["date"] <= origin], df[df["date"] > origin]
    preds = {"seasonal_naive": seasonal_naive(train, test), "moving_avg_28": moving_average(train, test),
             "tsb": tsb(train, test)}
    sigma = series_stats(train)["sigma"]
    price = df.groupby("id")["sell_price"].last()          # the page uses each item's latest price
    assert sorted(js["res"]["usable"]) == sorted(df["id"].unique())
    for sid in js["res"]["usable"]:
        j = js["preds"][sid]
        assert j["sigma"] == pytest.approx(float(sigma[sid]), rel=1e-9, abs=1e-12)
        demand = test[test["id"] == sid]["sales"].to_numpy()
        for m, p in preds.items():
            py_pred = p[p["id"] == sid].sort_values("date")["pred"].to_numpy()
            np.testing.assert_allclose(j[m], py_pred, rtol=1e-9, atol=1e-12, err_msg=f"{sid} {m}")
            py_cost = simulate_series(demand, py_pred, float(sigma[sid]), float(price[sid]),
                                      lead_time=OPTS["lead"], service_level=OPTS["sl"], cost=CostParams())
            assert js["res"]["perSeries"][sid][m] == pytest.approx(py_cost["total_cost"], rel=1e-9, abs=1e-9), (sid, m)


def test_totals_best_method_and_reorder_points(run):
    df, js = run
    res = js["res"]
    totals = {m: sum(res["perSeries"][s][m] for s in res["usable"]) for m in ("seasonal_naive", "moving_avg_28", "tsb")}
    for m, t in totals.items():
        assert res["backtest"][m]["total_cost"] == pytest.approx(t, rel=1e-9)
    assert res["best"] == min(totals, key=totals.get)
    z = z_from_service_level(OPTS["sl"])
    assert res["z"] == pytest.approx(z, abs=1e-9)
    for rec in res["recs"][:10]:
        mu = float(np.mean(rec["pred"][:OPTS["lead"]]))
        assert rec["mu"] == pytest.approx(mu, rel=1e-12)
        assert rec["rop"] == pytest.approx(reorder_point(mu, rec["sigma"], OPTS["lead"], z), rel=1e-9)
        for on_hand in (0, 5, 50):
            assert order_quantity(on_hand, rec["rop"], 0) == max(0, int(np.ceil(rec["rop"] - on_hand))) * (on_hand <= rec["rop"])


def test_z_and_sample_data(run):
    _, js = run
    for p, key in ((0.99, "z99"), (0.95, "z95"), (0.5, "z50")):
        assert js[key] == pytest.approx(z_from_service_level(p), abs=1e-9)
    assert js["sampleItems"] == 8 and js["sampleDays"] == 400
