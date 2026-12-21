# 半場籃球精華

YOLO 找出固定鏡頭中的籃框，R(2+1)D-18 讀取籃框附近的連續畫面，判斷是否進球。FFmpeg 將預測剪成有編號的精華，人工審片後可以按號碼排除誤報。

| 想做的事 | 從哪裡開始 |
| --- | --- |
| 核對五場人工標註 | 用瀏覽器開啟本機 `reports/review/index.html`，見[逐球審片](#逐球審片) |
| 自動剪片，再刪除誤報 | [剪輯與審片](#剪輯與審片) |
| 準備資料、重現模型 | [訓練導讀](docs/training.md) · [模型架構](docs/r2plus1d.md) · [逐行除錯](docs/trace_batch.md) |
| 不用 Motion Score，測試整段取樣 | [比較 16、48、100 張](docs/training.md#整段均勻取樣實驗) |
| 調整負樣本數量 | [完整審片後的比例比較](docs/training.md#類別不平衡一定要抽成固定比例嗎) · [原始比例實驗](docs/training.md#48-張實驗的正負樣本比例) |
| 比較損失函數 | [Cross Entropy 與 Focal Loss](docs/training.md#cross-entropy-與-focal-loss) |
| 查看保留測試集成績 | [48 張模型的 36 球測試](docs/training.md#48-張模型的保留測試集) |
| 收件、審片、上傳 Google Drive | [雲端操作](docs/drive-inbox.md) · [手動上傳](#手動上傳與通知) |

## 專案配置

依 [Cookiecutter Data Science v2](https://cookiecutter-data-science.drivendata.org/#directory-structure) 整理。所有指令都從專案根目錄執行。共用路徑在 [config.py](basketball/config.py)。

```text
data/raw/                 原片與人工標註
data/interim/G01…G05/     籃框 RGB 快取
data/processed/           資料切分、樣本清單與 G05 匯入結果
models/                   YOLO、分類權重、預訓練權重及各版訓練狀態
reports/review/           G01～G05 審片頁與五支逐球影片
reports/comparison/       原五部版與增加負樣本版的比較
basketball/
  config.py               路徑和影片編號對照
  dataset.py              讀標註、切分、建立樣本
  features.py             動作分數、候選高峰、抽幀
  modeling/               train、predict、evaluate、compare 與模型實作
  review_ranges.py        產生逐球審片頁
  r2_render.py            切片、編號、重剪
  cloud_jobs.py           收件、初版、人工排除、終版
docs/                     訓練與雲端操作說明
tests/                    unittest 測試
```

## 本機安裝

使用 Python 3.12、uv、FFmpeg 和 ffprobe。在 Ubuntu 或 WSL 安裝 FFmpeg 與編號字型，再準備 Python 環境。

```bash
sudo apt install ffmpeg fonts-dejavu-core make
uv sync --locked --extra detection
source .venv/bin/activate
ffmpeg -hide_banner -filters | grep drawtext
make test
```

專案沿用 `pyproject.toml` 與 `uv.lock`。執行 `make` 可列出常用工作。若沒有啟用虛擬環境，可把下文的 `python` 換成 `uv run --locked --extra detection python`。

## 環境與權重

| 本機檔案 | 用途 |
| --- | --- |
| `models/yolo_hoop.pt` 或根目錄的 `best.pt` | [籃球 YOLO](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)，只負責定位籃框 |
| `models/r2plus1d_5.pt` | `--model 5`，實驗基準，本機及雲端預設 |
| `models/r2plus1d_5_extra.pt` | `--model 5-extra`，五場加 163 段負樣本 |
| `models/r2plus1d_18-91a641e6.pth` | Kinetics-400 起始權重，僅訓練需要 |

剪片需要 YOLO 和一份指定版本的分類權重。Git 隨附的 YOLO 權重位於 `models/yolo_hoop.pt`。若缺少該檔，程式仍可讀取舊版放在根目錄的 `best.pt`。原片、RGB 快取、訓練產物與審片影片不進 Git。新環境請取得對應的分類權重或自行訓練。

## 逐球審片

用 Windows 瀏覽器打開 `reports/review/index.html`。在 WSL 可執行 `explorer.exe "$(wslpath -w "$PWD/reports/review/index.html")"`。跨電腦審片請複製整個 `reports/review/`。

| 影片 | 原片，位於 `data/raw/` | 標註球數 |
| --- | --- | ---: |
| G01 | `20261207-1.MP4` | 78 |
| G02 | `20261207-2.MP4` | 21 |
| G03 | `20261207-3.MP4` | 54 |
| G04 | `20261130/20261130-1.MP4` | 56 |
| G05 | `20261130/20261130-2.MP4` | 30 |

每場一支靜音審片影片，合計 239 個人工標註區間。左邊看球路，右邊放大籃框。影片從標註起點開始，綠色 IN RANGE 對應標註時間，灰色 CONTEXT 是標註結束後多搜尋的 1 秒。可按球號跳轉、降速或循環。

1. 先看整球，記下「有進」「沒進」或「看不清楚」。
2. 點「動作高峰」暫停在最接近高峰的審片畫面。訓練進球可以展開 16 張取樣縮圖，分開記下有沒有拍到穿框。選「訓練 · 與 model5 取樣不同」可比較上方新版與下方舊版。選「舊取樣沒拍到」可重看已回報的球。G01 頁首的「穿框對照」會顯示現行取樣與逐幀核對的參考畫面，後者只供審閱。詳見[訓練導讀](docs/training.md#核對動作高峰與取樣)。
3. 關頁前請下載 `shot-review.tsv`，其中包含原片時間、分數、取樣幀與兩種判斷。網頁不會改寫標註。

從原片建立或更新審片用 `make review`，只處理一場可用 `python -m basketball.review_ranges --game 5`。只備有原片和標註時可先審片。執行 `make data` 後再跑 `make review`，網頁會從 RGB 快取和樣本清單核對取樣並內嵌縮圖。若替換了原片而標註相同，請先移走該場舊審片 MP4 再執行。

### 找出訓練集的負樣本候選

在 `reports/review/index.html` 選「訓練｜負樣本候選」。可篩選 G01～G05。只看綠色 **MODEL 4s** 內的動作。沒進可分成彈框、麵包球、傳球或遮擋、其他。若球在灰色 CONTEXT 才穿框，選「只有後 1 秒進」。同一球可能出現在相鄰片段，各自依畫面判斷。按「下一段待確認」繼續，最後按「下載全部候選判斷」匯出五場的 `train48-all-review.tsv`。判斷保存在目前瀏覽器，與驗證集 FP 分開，不會直接改動訓練資料。

重建完整審片頁可執行以下指令。第一次沒有舊清單可省略 `--prior-review train48-review.tsv`。要接續完整清單，可換成最新匯出的 TSV。詳見[候選挑選方式](docs/training.md#怎麼找模型容易誤判的負樣本)。

```bash
uv run --locked --extra detection python -m basketball.review_ranges --mine48-all --prior-review train48-review.tsv
```

要用完整清單[比較負樣本數量](docs/training.md#類別不平衡一定要抽成固定比例嗎)，執行以下指令。它會核對分數與幀號，去除重複片段，把人工確認的進球補入正樣本，並從一般背景中排除進球附近的時段。1:1、1:3、1:5 和保留全部可用背景四組都在記憶體中微調，不會覆寫推論權重。

```bash
uv run --locked --extra detection python -m basketball.modeling.train --partial48-all --review-tsv train48-all-review.tsv
```

若要只比較損失函數，使用同一份完整清單執行以下指令。每個種子都會從相同的分類層與時間卷積開始，分別以交叉熵、Focal Loss（γ = 2）微調。這個指令只跑全量組，不會修改推論權重。

```bash
uv run --locked --extra detection python -m basketball.modeling.train --compare-focal --review-tsv train48-all-review.tsv
```

評估先前選定的全量交叉熵模型，用以下指令重建種子 42、43、44 的第 2 輪權重，再掃描五場切分檔中標為 `test` 的時段。指令會輸出各場命中、誤報、漏球數和三個種子的平均指標。模型只存在記憶體中，不會更新 `predict` 使用的權重。日常調參請繼續使用驗證集。

```bash
uv run --locked --extra detection python -m basketball.modeling.train --test48 --review-tsv train48-all-review.tsv
```

原本的 `--mine48` 會把訓練分頁換回最多 20 段的短清單，匯出 `train48-review.tsv`。以下指令沿用短清單[比較人工複查前後的結果](docs/training.md#人工複查後的訓練實驗)和[微調最後的時間卷積](docs/training.md#只微調最後的時間卷積與分類層)。為了重現先前結果，請保留兩份 TSV。

```bash
uv run --locked --extra detection python -m basketball.modeling.train --compare-ratios --review-tsv train48-review.tsv
uv run --locked --extra detection python -m basketball.modeling.train --partial48 --review-tsv train48-review.tsv
```

### 複查 48 張實驗的 FP

用瀏覽器開啟 `reports/review/index.html`，點「48 張｜FP 複查」。本次 26 段依場次、原片時間排序，FP 編號和原標註球號分開。綠色 MODEL 4s 是判斷視窗，灰色 CONTEXT 是額外一秒。點「預測中心」看評估使用的時間，也能展開 48 張縮圖逐張核對。即使視窗拍到進球，中心時間落在標註外或同一球已配對，仍可能記為 FP。

選擇「4 秒內有進」「只有後 1 秒進」「沒進」或「看不清楚」，按「下一段待確認」繼續。判斷只保留在目前瀏覽器，關頁前請下載 `fp48-review.tsv`。這些是驗證片段，審片結果不會自動加入訓練集。

如需重新產生，備妥[整段取樣實驗](docs/training.md#整段均勻取樣實驗)的資料和原片後執行 `uv run --locked --extra detection python -m basketball.review_ranges --fp48`。這會重跑 48 張分類器和驗證掃描，將各段影片與縮圖嵌入現有審片頁。一般的 `make review` 會保留上次 FP 結果，資料或模型變更後需另跑 `--fp48` 更新。

## 剪輯與審片

### 1. 產生初版

使用有音軌的固定鏡頭影片。原片需可讀取總幀數且 `avg_frame_rate` 為 `60000/1001`。40 分鐘的原片需要約 6.6 GiB 暫存空間，另留成品空間。

```bash
src="data/raw/20261207-1.MP4"
base="reports/highlights/game"
ffprobe -v error -show_entries stream=codec_type,avg_frame_rate,nb_frames "$src"
python highlights.py predict "$src" --model 5 --out "$base.mp4"
```

[推論程式](basketball/modeling/predict.py) 每場定位一次，從 128 × 128 的裁切畫面找動作分數至少 8 的候選，每段取 16 幀。進球分數大於 0.5 才保留。每球剪前 5 秒、後 2 秒，合併重疊畫面並保留原音。輸出使用 `30000/1001` fps 時間軸，兩版都另有 `preview/` MP3 音軌版。

### 2. 依編號人工重剪

播放初版，記下左上角要移除的編號。以下示範刪除第 5、7、9 段，請改成實際編號。

```bash
python highlights.py render --from-json "$base.json" \
  --exclude-highlights 5 7 9 --out "${base}_reviewed.mp4"
```

重剪使用原片和初版 JSON，不重新偵測。輸出從 1 重新編號。請保留原片的位置、初版影片和對應 JSON。再次輸出需換新檔名。R(2+1)D 的編號是預測順序，和逐球審片的人工球號分開使用。

## 準備訓練資料

依上表放置 G01～G05 原片。G01～G04 讀取同名 `_made_ranges.json`，G02 另讀 `_confirmed_misses.json`，G05 讀取同名 TXT。G01～G03 的訓練裁切左上角為 (932, 424)，G04 為 (824, 472)，G05 用 YOLO 定位。實際推論五場都用 YOLO。

```bash
make data
# 等同於
python -m basketball.dataset
```

首次約需 27 GiB RGB 快取。切分放在 `data/processed/G0N_split.json`。G01～G04 優先沿用既有切分，變更標註時先備份並移走對應的切分檔。原片或裁切座標有變時須重建快取。G05 每次匯入 TXT，產生處理後的 JSON。每場樣本清單同時保留新版 `train`、補充的 `extra_negatives`、驗證候選 `val` 和答案 `truth`。

**人工進球的取樣範圍**從原起點到結束後 1 秒。每球仍抽 16 張。G01 #17 已從進球清單與現行訓練集移除，後續球號維持不變。負樣本、驗證與測試切分維持不變。`original_positive_starts` 記錄原 model5 的起始幀，方便重現。

## 訓練模型

**model5 是第一個實驗，也是後續比較的基準。** 各版本都用 G01～G05，從 Kinetics-400 權重開始訓練，共用 [train.py](basketball/modeling/train.py)。

```bash
python -m basketball.modeling.train --train 5
python -m basketball.modeling.train --train 5 --extra-negatives
```

以上兩行分別等同 `make train` 和 `make train-extra`，預設使用延長搜尋的新版取樣。加上 `--original-windows` 可重現對應的舊版。每個版本使用各自的訓練狀態和權重。新版本需要先完成訓練才能指定給 `predict`，預設推論仍使用 model5。

| 訓練參數（接在 `--train 5` 後方） | 推論版本 | 狀態目錄和分類權重，均位於 `models/` |
| --- | --- | --- |
| 不加參數 | `5-tail` | `train5_tail/`、`r2plus1d_5_tail.pt` |
| `--extra-negatives` | `5-extra-tail` | `train5_extra_tail/`、`r2plus1d_5_extra_tail.pt` |
| `--original-windows` | `5` | `train5/`、`r2plus1d_5.pt` |
| `--original-windows --extra-negatives` | `5-extra` | `train5_extra/`、`r2plus1d_5_extra.pt` |

程式優先讀取 `--weights` 指定的 Kinetics 權重，其次使用 `models/` 中的預訓練權重，缺少時由 TorchVision 讀快取或下載。不要把 YOLO 或二分類權重傳給 `--weights`。

### 五部版加負樣本

現行資料有 168 段進球與 755 段負樣本。加上 `--extra-negatives` 時，每場訓練樣本後再接上補充的負樣本，總數從 923 段增加到 1,086 段。原實驗使用 `--original-windows` 重現時才會包含已撤回的 #17，分別有 924 和 1,087 段。這些額外片段先當沒進，尚未逐段確認。模型架構、學習率和驗證資料相同。

看 `metrics.csv` 和 `summary.json` 可確認最佳輪次。若已有完整結果，重跑會驗證第 4 輪。只有續訓狀態時會嘗試接續。從頭訓練時，該版狀態目錄和對應的分類權重需為空或不存在。

### 評估

```bash
python -m basketball.modeling.compare
```

也可執行 `make compare`，比較 model5 與 5-extra，並核對兩版的逐球結果是否與訓練紀錄一致。兩者都用相同的 232 個驗證候選和 35 顆標註進球。另有 36 顆保留測試進球未用於選模型。評估單場可使用 `python -m basketball.modeling.evaluate --help`。

## 手動上傳與通知

先安裝 rclone，設定連線及目標資料夾 ID。下列上傳指令保留資料夾原有權限。只有需要公開檢視連結時才用 `--share`。

```bash
python cloud_highlights.py setup --remote gdrive --folder-id YOUR_FOLDER_ID
python cloud_highlights.py upload reports/highlights/game_reviewed.mp4 --dir 精華 --no-share
```

自動流程為 Google Drive 收件、產生初版、人工上傳 `exclude.txt`、產生終版。完整設定見 [Google Drive 收件、審片與排程](docs/drive-inbox.md)。

保留 [send_chatbot.py](send_chatbot.py) 作為獨立通知入口。先檢查本機 `.chat_settings.json` 的 `test_webhook_url` 及腳本內的 `links_list`，確認群組和影片連結後才執行 `python send_chatbot.py`。執行會立刻發送訊息。請勿提交 Webhook、OAuth 密鑰或帳號設定。
