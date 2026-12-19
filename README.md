# 半場籃球精華

YOLO 找出固定鏡頭中的籃框，R(2+1)D-18 讀取籃框附近的連續畫面，判斷是否進球。FFmpeg 將預測剪成有編號的精華，人工審片後可以按號碼排除誤報。

| 想做的事 | 從哪裡開始 |
| --- | --- |
| 核對五場人工標註 | 用瀏覽器開啟本機 `reports/review/index.html`，見[逐球審片](#逐球審片) |
| 自動剪片，再刪除誤報 | [剪輯與審片](#剪輯與審片) |
| 準備資料、重現模型 | [訓練導讀](docs/training.md) · [模型架構](docs/r2plus1d.md) · [逐行除錯](docs/trace_batch.md) |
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

剪片需要 YOLO 和一份指定版本的分類權重。程式優先讀取 `models/yolo_hoop.pt`，缺少時會使用 Git 隨附的 `best.pt`。原片、RGB 快取、訓練產物與審片影片不進 Git。新環境請取得對應的分類權重或自行訓練。

## 逐球審片

用 Windows 瀏覽器打開 `reports/review/index.html`。在 WSL 可執行 `explorer.exe "$(wslpath -w "$PWD/reports/review/index.html")"`。跨電腦審片請複製整個 `reports/review/`。

| 影片 | 原片，位於 `data/raw/` | 標註球數 |
| --- | --- | ---: |
| G01 | `20261207-1.MP4` | 79 |
| G02 | `20261207-2.MP4` | 21 |
| G03 | `20261207-3.MP4` | 54 |
| G04 | `20261130/20261130-1.MP4` | 56 |
| G05 | `20261130/20261130-2.MP4` | 30 |

每場一支靜音審片影片，合計 240 個人工標註區間。左邊看球路，右邊放大籃框。灰色 CONTEXT 是前後各兩秒，綠色 IN RANGE 是標註時間。可按球號跳轉、降速或循環。可為每球記下「有進」「沒進」或「看不清楚」。關頁前請下載 `shot-review.tsv`，網頁不會改寫標註。從原片建立或更新審片用 `make review`，只處理一場可用 `python -m basketball.review_ranges --game 5`。若替換了原片而標註相同，請先移走該場舊審片 MP4 再執行。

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

首次約需 27 GiB RGB 快取。切分放在 `data/processed/G0N_split.json`。G01～G04 優先沿用既有切分，變更標註時先備份並移走對應的切分檔。原片或裁切座標有變時須重建快取。G05 每次匯入 TXT，產生處理後的 JSON。每場樣本清單同時保留原始 `train`、補充的 `extra_negatives`、驗證候選 `val` 和答案 `truth`。

## 訓練模型

**model5 是第一個實驗，也是後續比較的基準。** 兩版都用 G01～G05，從 Kinetics-400 權重開始訓練，共用 [train.py](basketball/modeling/train.py)。

```bash
python -m basketball.modeling.train --train 5
python -m basketball.modeling.train --train 5 --extra-negatives
```

也可用 `make train` 重現 model5，或用 `make train-extra` 重現增加負樣本版。程式優先讀取 `--weights` 指定的 Kinetics 權重，其次使用 `models/` 中的預訓練權重，缺少時由 TorchVision 讀快取或下載。不要把 YOLO 或二分類權重傳給 `--weights`。

### 五部版加負樣本

同一份資料有 169 段進球與 755 段負樣本。加上 `--extra-negatives` 時，每場訓練樣本後再接上補充的負樣本，總數從 924 段增加到 1,087 段。這些額外片段先當沒進，尚未逐段確認。模型架構、學習率和驗證資料相同。

兩版的訓練狀態分別放在 `models/train5/` 和 `models/train5_extra/`。看 `metrics.csv` 和 `summary.json` 可確認最佳輪次。若已有完整結果，重跑會驗證第 4 輪。只有續訓狀態時會嘗試接續。從頭訓練時，該版狀態目錄和對應的分類權重需為空或不存在。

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
