# ReplenishAI — 需求預測與補貨決策助理

預測每個品項未來 28 天的銷量，把預測轉成「現在該補多少貨」，再用**持有成本＋缺貨成本**比較不同預測方法，用金額而不只是誤差來評估模型。

**線上 Demo（靜態網頁版）**：https://claude.ai/artifact/RRP3YgF4KhXLqhRs6sUK2n
看板的預測、補貨計算與成本比較都能操作（範例為合成資料），並列出真實 M5（CA_1）的成本比較；LLM 助理需要後端，靜態版不提供。
**也可以上傳自己的銷售 CSV**（日期、品項、銷量，選填單價與庫存），在瀏覽器內回測三種預測方法的成本並算出每個品項的建議訂購量；資料不會上傳。完整 API 請用 Docker 在本機執行（見下方）。

> **結果來自真實資料**：Walmart M5 公開資料集的 CA_1 門市、3,049 個品項。成本參數（持有、缺貨）是假設值，M5 沒有成本資料。看板 Demo 的互動範例用 M5 格式的**合成資料**（M5 競賽規則不允許散布原始資料），已在頁面上標示。

## 解決什麼問題

中小型零售店的採購人員每週要決定上百個品項各補多少貨。常見做法是用 Excel 算移動平均，結果旺季缺貨、淡季積壓。而且「預測準不準」和「實際多花多少錢」沒有被放在一起看。

ReplenishAI 提供一頁看板：選擇門市與品項 → 看 28 天預測 → 輸入目前庫存、交期、服務水準、MOQ → 得到再訂購點與建議訂購量；同時列出不同預測方法的成本比較。

## 結果（真實 M5：CA_1 門市 3,049 個品項，3 個滾動原點平均）

每個原點都只用原點以前的資料重新訓練，再預測接下來 28 天（交期 7 天、服務水準 0.95）。完整表格見 [docs/results.md](docs/results.md)，數字檔 [docs/results-m5-ca1.json](docs/results-m5-ca1.json)。

| 方法 | RMSSE ↓ | 總成本 ↓ | vs 28 天移動平均（95% CI） | 滿足率 |
|---|---:|---:|---:|---:|
| 季節性 naive（上週同日） | 0.940 | 19,160 | +13.7% [+9.6, +17.8] | 89.7% |
| 28 天移動平均（基準） | 0.726 | 16,853 | — | 90.9% |
| TSB（間歇需求） | **0.724** | 15,134 | **−10.2%** [−11.8, −8.7] | 91.9% |
| LightGBM | 0.726 | 16,125 | −4.3% [−6.8, −1.5] | 91.4% |
| LightGBM 分位數（0.80）＊ | 0.895 | **11,439** | **−32.1%** [−35.4, −29.1] | **94.5%** |
| 完美預測（成本下界） | 0 | 1,498 | −91.1% | 100% |

＊每日需求的 0.80 分位數直接當補貨輸入、不加 zσ；補貨規則與其他列不同。CI 為以序列為單位的配對 bootstrap。

**發現**

1. **LightGBM 在真實資料上沒有贏多少。** 預測誤差（RMSSE 0.726）和 28 天移動平均一樣，成本只低 4.3%，還輸給簡單的 TSB（−10.2%）。合成資料上的「LightGBM −19.6%」沒有在真實資料重現（合成結果保留在 [docs/results-synthetic.md](docs/results-synthetic.md)）。原因合理：CA_1 大部分品項每天只賣 0–2 件，間歇需求正是 TSB 設計要處理的情況。
2. **瓶頸在安全庫存公式，不在點預測。** 目標服務水準 95%，所有點預測方法的實際滿足率只有 90–92%；在 300 個品項上把服務水準調到 0.99，實際也只有 91%。`ROP = μL + zσ√L` 假設需求是常態分布，但零售日需求有大量 0 和偶發高峰，常態假設會低估缺貨風險。
3. **改用分位數補貨最省（−32.1%），而且不只是「多囤貨」。** 在 300 個品項上把其他方法的服務水準調到 0.99、持有成本拉到和分位數策略相近（184 vs 191）時，分位數策略的總成本仍低約 15%、滿足率較高（93.0% vs 91.1%）。表示它把庫存放在比較對的品項與日子上。缺貨成本比例從 0.2 到 1.6 倍單價，它都最便宜。
4. 只比預測誤差會得到「LightGBM、TSB、移動平均差不多」的結論；**用補貨成本評估才看得出真正的差別**，這正是本專案的出發點。

**還不能下的結論**：只測了 1 家門市（M5 共 10 家）、28 天保留期 × 3；成本參數是假設值；分位數 0.80 沒有調參。

### 對照 project-brief 的成功標準（Q5）

| 標準 | 狀態 |
|---|---|
| 1. 預測誤差優於季節性 naive | 真實 M5（CA_1）達成：LightGBM 0.726 vs 0.940 |
| 2. 總成本優於移動平均基準 | 真實 M5 達成但幅度小：LightGBM −4.3% [−6.8, −1.5]；TSB −10.2%、分位數補貨 −32.1% 更好 |
| 3. API 本機與雲端可操作，p95 < 1 秒 | 本機與 Docker 可操作，本機 p95 ≈ 5 ms；雲端尚未部署 |
| 4. LLM 工具呼叫正確率 ≥ 80% | 助理與 30 題評測集已完成；**尚未用真實模型跑評測**（需 API key），所以還不能宣稱達成 |
| 5. Demo、Repo、測試紀錄 | Repo 與測試紀錄已有；靜態網頁版 Demo 已上線、可上傳自己的資料（API 版尚未部署），影片尚未完成 |

## 怎麼做的

```
data/raw/ (M5 格式 CSV)
   │  replenishai/data.py, features.py       讀檔、轉長表；lag/滾動特徵至少位移 28 天（防資料洩漏）
   ▼
scripts/run_experiment.py                    3 個滾動原點 × 6 種方法：預測 → 誤差 → 庫存模擬 → 成本
   │                                         （baselines.py, models.py, policy.py, simulate.py）
   ▼
artifacts/ (results.json, holdout_forecasts.csv, series_stats.csv)
   │
   ▼
replenishai/api.py (FastAPI)  ──  static/index.html（同一個服務提供，免 CORS）
```

- **模型**：LightGBM，Poisson 目標（銷量是非負計數）。另有 LightGBM 分位數版本（0.80）。基準是季節性 naive、28 天移動平均與 TSB（間歇需求），另外用完美預測當成本下界。
- **補貨**：再訂購點 `ROP = μ·L + z·σ·√L`；庫存 ≤ ROP 時訂 `max(MOQ, ⌈ROP − 庫存⌉)`，否則不訂。
- **評估**：用保留期的真實需求逐日模擬庫存，計算持有與缺貨成本，並做缺貨成本比例的敏感度分析。
- **API 不在請求時訓練**：啟動時讀取 `artifacts/`，缺檔就拒絕啟動，並提示要先跑哪個腳本。

## 用你自己的資料（FR-12）

看板下方「用你自己的銷售資料」區塊，讀取使用者選的 CSV，全部在瀏覽器內計算，不送到伺服器：

1. **整理資料**：每個品項補齊每天（沒出現的日子＝賣 0），同一天多筆相加；至少 56 天。
2. **回測**：最後 28 天當保留期，季節性 naive、28 天移動平均、TSB 各自預測，用和 `simulate.py` 相同的規則模擬補貨，比較持有＋缺貨成本，自動選成本最低的方法（也可手動選）。
3. **補貨建議**：用全部資料預測接下來 28 天，算每個品項的 ROP；輸入目前庫存（或 CSV 的 `on_hand` 欄）就得到建議訂購量，可複製成 CSV。

網頁版沒有 LightGBM（需要後端訓練）。計算邏輯是 `baselines.py`、`simulate.py`、`policy.py` 的逐行移植，`tests/test_own_data_js.py` 用 Node 執行頁面裡的程式並和 Python 比對（TC-26）。

## 快速開始

需要 Python 3.12。

```bash
pip install -r requirements.txt
python scripts/run_experiment.py          # 沒有 M5 檔案時會自動產生合成資料；約 20 秒
uvicorn replenishai.api:app --reload      # 開 http://127.0.0.1:8000（看板）或 /docs（API 文件）
```

### Docker

```bash
docker compose up --build                 # 建置時會跑實驗；開 http://localhost:8000
```

容器會讀取環境變數 `PORT`（預設 8000），可以直接部署到 Railway 等平台，見 [docs/deploy-railway.md](docs/deploy-railway.md)。
映像檔只安裝 `requirements-runtime.txt`（固定版本），以非 root 使用者執行，內建 `/health` 健康檢查。
這版 Dockerfile 只在乾淨 venv 中模擬過建置步驟，部署前請先實際 `docker compose up --build` 一次。

### 靜態網頁版

```bash
python scripts/build_static.py --artifacts <合成資料的 artifacts>   # 輸出 site/index.html
```

把看板和實驗結果打包成一個 HTML 檔，不需要伺服器。頁面會嵌入每日銷量，所以互動範例**只能用合成資料**建置（用真實 M5 的 artifacts 時腳本會拒絕；M5 規則不允許散布原始資料）；`docs/results-m5-ca1.json` 存在時，另加一張只有彙總數字的真實結果卡。頁面內的計算照 `replenishai/service.py`（ROP 公式、四捨五入、輸入範圍、錯誤訊息都相同），驗證方式見 [TC-25](docs/06-test-plan.md)。

### 測試

```bash
pytest -q                                 # 71 項（TC-26 需要 Node.js）；API 測試會用 artifacts 重算並比對 API 回傳的數字
python scripts/check_dashboard.py http://127.0.0.1:8000 docs/evidence   # 瀏覽器實測頁面（需 pip install playwright 與 Edge）
```

![看板截圖（合成資料）](docs/evidence/tc18-desktop.png)

## API

| 方法 | 路徑 | 用途 |
|---|---|---|
| GET | `/health` | 狀態、資料來源、預測原點、序列數 |
| GET | `/series` | 可選的門市與品項（填看板選單） |
| GET | `/forecast?item_id=&store_id=` | 單一品項 28 天 LightGBM 預測與實際值（回測） |
| POST | `/replenish` | 再訂購點、安全庫存、建議訂購量；交期限 1–28 天、服務水準 0.5–0.999，超出範圍回 422，查無品項回 404 |
| GET | `/compare` | 各方法的誤差、成本與敏感度分析 |
| POST | `/chat` | 用自然語言提問，LLM 助理呼叫上面的工具回答；未設定 `GEMINI_API_KEY` 時回 503 |

範例：

```bash
curl -X POST http://127.0.0.1:8000/replenish -H "Content-Type: application/json" \
  -d '{"item_id":"FOODS_1_001","store_id":"CA_1","on_hand":3,"lead_time_days":7,"service_level":0.95,"moq":0}'
```

## LLM 補貨助理

頁面最下方可以直接問，例如「FOODS_1_003 在 CA_1 庫存 15、交期 7 天；交期延長 3 天會多訂多少？」。

- **不讓模型猜數字**：Gemini（預設 `gemini-3.8-flash`，可用環境變數 `GEMINI_MODEL` 換）只能透過 4 個工具取得數字：查門市與品項、查預測、算補貨、比較方法。這些工具和 REST API 共用 `replenishai/service.py`，所以助理說的數字和看板一致。
- **範圍限制**：查無品項、交期超出 1–28 天、沒給庫存時，助理會照實說明或反問，不會換參數硬算；天氣、下單這類請求會拒絕。每次只回答一題，不記得前一題。
- **啟用**：到 [Google AI Studio](https://aistudio.google.com/apikey) 建立 API key，設定環境變數 `GEMINI_API_KEY`（不要寫進 Repo）。免費方案有每分鐘／每日次數上限。沒設定時 `/chat` 回 503，其他功能照常。
- **評測**：`eval/assistant_cases.json` 有 30 題（查詢 10、模擬 14、拒答/澄清 6）。`python scripts/eval_assistant.py` 會實際呼叫模型並評分：
  - 工具呼叫是否正確：工具、參數，以及不該成功的呼叫有沒有被擋下
  - 回答裡的數字能否對應到工具輸出
  
  結果寫入 `docs/assistant-eval.md`。每題 2–4 次模型呼叫，跑完會印出實際 token 數與估算費用。**目前還沒跑過。**
## 用真實 M5 資料重跑

1. 從 Kaggle 的 [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) 下載 `calendar.csv`、`sales_train_evaluation.csv`、`sell_prices.csv`（需登入並同意競賽規則；檔案很大，也不得散布，所以不放進 Repo）。
2. 把 `data/raw/` 裡的合成資料（包括 `SYNTHETIC.txt` 標記檔）移走，放入上述三個檔案。
3. `python scripts/run_experiment.py --stores CA_1`：`data_source` 會變成 `m5`，`docs/results.md` 重新產生。CA_1 的 3,049 條序列在 2 vCPU／8 GB 的機器上約 12 分鐘、記憶體約 4 GB。全部 10 家門市（約 3 萬條序列）需要更多記憶體，尚未跑過。

## 限制

## 限制

- 真實資料只跑了 M5 的 CA_1 一家門市；其他 9 家與其他國家的零售型態未驗證。
- 看板 Demo 的互動範例是合成資料（M5 規則不允許散布原始資料）；成本表下方另列真實 M5 的結果。
- 成本參數是假設值；沒有考慮訂購成本、在途量（MVP 視為 0）與供應商限制。
- σ 取訓練期最後 56 天的日銷量標準差，屬簡化設定。
- `/forecast` 回傳的是最後 28 天的回測預測，不是真正的未來預測。
- 尚未雲端部署；LLM 助理的真實模型評測尚未執行（需要 API key）。部署到公開網址時，任何人使用 `/chat` 都會花費 API 額度。

## 文件

| 文件 | 內容 |
|---|---|
| [project-brief.md](project-brief.md) | 發想與成功標準 |
| [docs/02-prd.md](docs/02-prd.md) ・ [03-srs](docs/03-srs.md) ・ [04-sad](docs/04-sad.md) ・ [05-sds](docs/05-sds.md) | 需求、規格、架構、設計（需求編號可追溯到測試） |
| [docs/06-test-plan.md](docs/06-test-plan.md) | 測試案例與實際證據 |
| [docs/results.md](docs/results.md) | 實驗結果（由腳本自動產生） |
| [docs/dev-notes.md](docs/dev-notes.md) | 開發手記 |

進度：`python scripts/git_monitor.py` 會比對 `schedule.json` 與 git 紀錄。
