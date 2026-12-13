"""Static HTML card with the aggregate results of a real-M5 run (used by build_static.py)."""
import html as htmllib

NAMES = {"seasonal_naive": "季節性 naive（上週同日）", "moving_avg_28": "28 天移動平均（基準）",
         "tsb": "TSB（間歇需求）", "lightgbm": "LightGBM", "lightgbm_q": "LightGBM 分位數（0.80）＊",
         "oracle": "完美預測（成本下界）"}


def real_card(real: dict, label: str = "M5（Walmart）CA_1 門市，3,049 個品項") -> str:
    best = min((k for k in real["cost"] if k != "oracle"), key=lambda k: real["cost"][k]["total_cost"])
    rows = []
    for k, c in real["cost"].items():
        b = real.get("bootstrap_vs_ma28", {}).get(k)
        if k == "moving_avg_28":
            vs = "基準"
        else:
            vs = f"{c['vs_ma28_pct']:+.1f}%" + (f" [{b['lo']:+.1f}, {b['hi']:+.1f}]" if b else "")
        tr = ' class="best"' if k == best else ""
        td = ' class="neg"' if k != "moving_avg_28" and c["vs_ma28_pct"] < 0 else ""
        rows.append(f"<tr{tr}><td>{htmllib.escape(NAMES.get(k, k))}</td><td>{real['accuracy'][k]['rmsse']:.3f}</td>"
                    f"<td>{c['total_cost']:,.0f}</td><td{td}>{vs}</td><td>{c['fill_rate'] * 100:.1f}%</td></tr>")
    origins = "、".join(real["origins"])
    return (
        '  <section class="card">\n'
        f'    <h2>真實資料的結果 <span class="tag">{htmllib.escape(label)}</span></h2>\n'
        '    <p class="note" style="margin-top:0">上面的互動範例是合成資料。這裡是同一套流程在真實 M5 資料上的結果：'
        f'{len(real["origins"])} 個滾動原點（{origins}）各預測 28 天，交期 {real["lead_time"]} 天、服務水準 {real["service_level"]}。'
        '只列彙總數字，不含原始銷售資料。</p>\n'
        '    <div class="table-wrap"><table><thead><tr><th>方法</th><th>RMSSE</th><th>總成本</th>'
        '<th>vs 28 天移動平均（95% CI）</th><th>滿足率</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>\n'
        '    <p class="note">＊每日需求的 0.80 分位數直接當補貨輸入、不加 zσ。重點：LightGBM 的預測誤差和移動平均相同、'
        '成本只低約 4%，還輸給簡單的 TSB；所有點預測方法的實際滿足率只有 90–92%（目標 95%），問題出在假設常態分布的安全庫存公式；'
        '改用分位數補貨成本最低。成本參數是假設值（持有 25%/年、缺貨 0.4× 單價）。</p>\n'
        '  </section>\n\n')
