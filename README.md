# 半場籃球精華剪輯

用固定鏡頭拍下半場比賽，`predict` 會找出疑似進球，輸出有編號的精華影片。看完後用 `render` 排除誤判，保留原音。使用現成模型不需要標註或訓練。

| 我想做什麼 | 從哪裡開始 | 另外要準備什麼 |
|---|---|---|
| 第一次在本機跑起來 | [安裝](#本機安裝) → [試跑](#第一次試跑) | 可直接產生測試畫面，免原片、權重與雲端帳號 |
| 自動剪一場比賽 | [準備權重](#環境與權重) → [剪輯與審片](#剪輯與審片) | 原片、YOLO 和一份分類權重 |
| 依既有編號重剪 | [排除誤判並重剪](#3-排除誤判並重剪) | 原片和初版 JSON，免權重 |
| 開發或重現訓練 | [檔案用途](#檔案用途) · [本機測試](#本機測試) · [準備訓練資料](#準備訓練資料) · [訓練模型](#訓練模型) | 訓練才需要對應場次的原片與標註 |

其他操作見[評估結果](#評估結果)、[上傳與分享](#上傳與分享)和[排錯](#排錯)。

## 本機安裝

### 1. 安裝工具

以下範例使用 Bash 或 Zsh。Windows 請在 WSL 的 Ubuntu 終端機內操作，包含下載專案和執行指令。完整剪輯建議使用 Ubuntu，程式的編號字型路徑指向 Linux 的 DejaVu Sans Bold。

**Ubuntu／WSL**（已安裝 uv 可跳過最後三行）

```bash
sudo apt update
sudo apt install -y git ffmpeg fonts-dejavu-core pipx libgl1
pipx install uv
pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
```

**macOS**（已安裝 [Homebrew](https://brew.sh/)）

```bash
brew install git uv ffmpeg
```

### 2. 下載到自己的電腦

先確認有儲存庫的讀取權限。以下會在家目錄建立 `basketball_highlights/`。已有專案副本就直接進入該資料夾。

```bash
cd ~
git clone https://github.com/eating-chen/basketball_highlight.git basketball_highlights
cd basketball_highlights
```

也可從 [GitHub 專案頁面](https://github.com/eating-chen/basketball_highlight) 選 **Code → Download ZIP**，解壓縮後進入含有 `pyproject.toml` 和 `highlights.py` 的資料夾。若團隊指定分支，下載前先選對分支。GitHub 只會提供已推送的版本。

### 3. 建立 Python 環境

在專案根目錄執行。uv 會依照 `.python-version` 使用 Python 3.12，依 `uv.lock` 建立本機的 `.venv/`。首次安裝會下載 PyTorch 等套件，使用 CPU 即可。

```bash
uv sync --locked --extra detection
source .venv/bin/activate
python --version
python highlights.py -h
ffmpeg -version
ffprobe -version
```

看到 Python 3.12、包含 `predict` 和 `render` 的指令清單，以及兩個影音工具的版本即可繼續。之後每次開新終端機只需執行以下兩行，使用 ZIP 時請換成自己的解壓縮路徑。更新依賴後再跑一次 `uv sync --locked --extra detection`。

```bash
cd ~/basketball_highlights
source .venv/bin/activate
```

## 第一次試跑

以下產生 12 秒的彩條影片，手動在第 6 秒放入一個候選事件，再產生審片網頁。這能驗證影片讀寫、專案 JSON 和審片流程，不會執行模型推論或上傳檔案。

```bash
demo=output/first-run
mkdir -p "$demo"
ffmpeg -v error -n -f lavfi -i "smptebars=size=1920x1080:rate=30:duration=12" \
  -c:v libx264 -pix_fmt yuv420p "$demo/sample.mp4"
python highlights.py --project "$demo/game.json" init "$demo/sample.mp4"
python highlights.py --project "$demo/game.json" add 6
python highlights.py --project "$demo/game.json" check
python highlights.py --project "$demo/game.json" review --out "$demo/review"
```

預期會看到 **1 個事件、0 個確認進球**。用瀏覽器打開 `output/first-run/review/index.html`，應有一張候選卡、兩段影片和一張逐格圖。重跑時請換新的 `demo` 目錄。這支 30 fps 彩條片只適合測試人工流程。

## 環境與權重

**預設的 `predict` 還需要一份 Git 沒有附上的分類權重。** 請向模型維護者取得對應版本，或依[訓練模型](#訓練模型)自行建立。兩種模型都叫 `best.pt`，用途不同，請分開存放。

| 相對於專案根目錄的路徑 | 用途 | 來源 |
|---|---|---|
| `best.pt` | YOLO 定位籃框 | Git 已包含，來自[上游籃球偵測模型](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker) |
| `output/even_training/train5/best.pt` | 預設的五部影片分類模型 | 另行取得 |
| `output/even_training/train4/best.pt` | 四部影片分類模型 | 使用 `--model 4` 時才需要，可省略五部版 |

例如，將收到的五部版權重另存成 `~/Downloads/train5-best.pt`，再執行以下指令。`cp -n` 會保留原有檔案。

```bash
mkdir -p output/even_training/train5
cp -n "$HOME/Downloads/train5-best.pt" output/even_training/train5/best.pt
ls -lh best.pt output/even_training/train5/best.pt
ffmpeg -hide_banner -filters | grep drawtext
```

確認兩份檔案都有內容，且最後一行列出 `drawtext`。macOS 上若找不到這個濾鏡或字型，請看[排錯](#排錯)。根目錄 YOLO 的 SHA-256 為 `72c1e7c64cc6054db3dc5429385630f81c2136f5935fed546e6887bfe158d306`，可用 `shasum -a 256 best.pt` 或 `sha256sum best.pt` 核對。

## 剪輯與審片

### 1. 產生初版

原片可留在本機任何位置。把下方 `src` 換成實際路徑，保留雙引號以支援空格。先檢查有影像、音軌、可讀取的 `nb_frames`，以及影像的 `avg_frame_rate=60000/1001`（約 59.94 fps）。整數 60 fps 也不適用。

```bash
src="$HOME/Movies/game.MP4"
base="output/demo/game_model5"
ffprobe -v error -show_entries stream=codec_type,avg_frame_rate,sample_rate,nb_frames -of compact "$src"
```

確認符合條件後，在同一個終端機執行。40 分鐘原片光是暫存裁切畫面就需要約 6.6 GiB，另需成品空間。若系統暫存區太小，可先執行 `mkdir -p output/tmp && export TMPDIR="$PWD/output/tmp"`。

```bash
python highlights.py predict "$src" --model 5 --out "$base.mp4"
```

YOLO 從幾張參考畫面找到籃框，整場沿用同一個 128 × 128 區域。程式先找動作峰值（門檻 8），再從每個候選點前後約一秒的範圍取 16 幀給 R(2+1)D-18。進球分數大於 0.5 才剪入。每球保留前 5 秒、後 2 秒的全畫面和原音，重疊畫面會合併。

目前 `predict` 及 R(2+1)D 重剪沿用原本的 `30000/1001` fps 輸出時間軸，來源為 `60000/1001` fps。舊版 `auto` 和人工標註流程的片段維持 30 fps。模型取樣和原片事件時間都以來源影格為準。

### 2. 看影片，記下要刪的編號

| 初版輸出 | 怎麼用 |
|---|---|
| `output/demo/game_model5.mp4` | 正式畫質，H.264 影像與 AAC 音軌 |
| `output/demo/preview/game_model5.mp4` | 五部模型額外輸出 MP3 音軌版，適合在 VS Code 審片 |
| `output/demo/game_model5.json` | 記錄原片路徑、時間、分數和編號，重剪時要用 |

同一版的兩支 MP4 編號相同。記下左上角黃色的 `highlight/數字`。若已有 12 月 14 日的比較結果，也可開啟 `output/20261214/index.html`。四部、五部及分歧影片各自編號，請用對應的 JSON。

### 3. 排除誤判並重剪

假設要刪第 5、7、8 球，沿用前面的 `base`。若剛開啟終端機，請先啟用環境，並設定 `base="output/demo/game_model5"`，路徑不含 `.json`。請換成自己實際看到的編號。全部保留時直接用初版即可。

```bash
python highlights.py render --from-json "$base.json" --exclude-highlights 5 7 8
```

預設產生 `${base}_reviewed.mp4` 和同名 JSON，也可以用 `--out` 自訂新檔名。重剪會讀取原片，沿用預測並從 1 重新編號。**第二輪請看 reviewed 影片，改用 reviewed JSON**。相鄰進球若共用畫面，刪掉一個編號後仍可能在另一球的前後看到同一動作。

## 檔案用途

**建議完整下載 repo，依用途準備額外檔案。** 只剪新影片可以略過訓練、評估和雲端設定。下載個別 Python 檔容易遺漏間接匯入的模組。

| 檔案或目錄 | 什麼時候需要 |
|---|---|
| `.python-version`、`pyproject.toml`、`uv.lock` | 建立一致的 Python 環境，三個都保留 |
| `highlights.py` | 本機剪輯入口，包含預測、重剪、人工標記及審片 |
| `basketball/` | 核心程式。剪輯用到 `editing.py`、`video_io.py`、`json_io.py`，偵測與分類還會載入 `highlight_detection.py`、`shot_*.py` 與 `r2_*.py`。建議整個資料夾一起保留 |
| `shot_detector.py`、根目錄 `best.pt` | YOLO 偵測。即使只執行 `highlights.py predict` 也需要 |
| `review.html` | `review` 產生人工審片網頁的範本。直接看 `predict` 輸出的影片可略過 |
| `train_even.py`、`training/`、`data/` | 重現訓練、實驗與標註。只剪新片時原片可放在專案外 |
| `evaluate_highlights.py`、`tools/` | 前者計算評估指標，訓練也會匯入。後者含標註檢查、模型比較工具及 HTML 範本 |
| `cloud_highlights.py`、`basketball/cloud_jobs.py`、`basketball/drive_auth.py`、`send_chatbot.py` | 選用的 Drive 和 Chat 流程。本機剪輯不需登入 Google |
| `tests/`、`docs/`、`AGENTS.md`、`VALIDATION.txt` | 測試、操作文件、開發規範與歷史驗證紀錄，執行剪輯時不會讀取 |
| `.gitignore` | Git 用來排除本機檔案。原片建議放在專案外，避免不小心提交 |

### 換電腦要帶什麼

- **重新建立**　用 Git 取得同一版本，再跑安裝步驟。`.venv/`、`__pycache__/`、`.ruff_cache/` 可在新電腦重建。
- **另外備份**　保留自己的原片、標註、所選版本的分類權重、精華 MP4 和同名 JSON。`output/` 受 Git 忽略，裡面可能有唯一的權重、訓練進度或成品，清理前請逐項確認。
- **搬移後重剪**　JSON 的 `source` 記錄原片路徑。若路徑改變，先複製一份 JSON，將副本中的 `source` 改成同一支原片在新電腦的完整路徑，再交給 `render --from-json`。
- **留在個人電腦**　不要把 `.chat_settings.json`、`.cloud_highlights.json`、OAuth 憑證或 Webhook 放進交接包。雲端功能由使用者自行設定。

## 準備訓練資料

### 人工要記什麼

看原片的播放時間，每顆進球記一段包含球穿過籃框的範圍，一行一球。保留相鄰的兩球，不必精確到小數秒。先確認整部的進球都記到了，漏標的球可能被當成負樣本。

```text
1. 00:04-00:08
2. 00:43-00:46
3. 01:12-01:15
```

這是 G05 的前三筆。現有程式只為 G05 提供這個 TXT 匯入器，要求 30 筆、編號連續、按時間排列且不重疊。其他影片先依此格式記錄也可以，但要轉成下方 JSON 才能評估。

### 目前五部影片的分配

表內是**進球數**。每部影片各自按時間分組，相隔 12 秒以內的進球歸在同組，避免相近畫面同時出現在訓練和評估中。開發集用來選模型，測試集留作最後驗收。

| 編號 | 原片 | Train | Dev／Val | Test | 合計 |
|---|---|---:|---:|---:|---:|
| G01 | `data/20261207-1.MP4` | 55 | 12 | 12 | 79 |
| G02 | `data/20261207-2.MP4` | 15 | 3 | 3 | 21 |
| G03 | `data/20261207-3.MP4` | 38 | 8 | 8 | 54 |
| G04 | `data/20261130/20261130-1.MP4` | 40 | 8 | 8 | 56 |
| G05 | `data/20261130/20261130-2.MP4` | 21 | 4 | 5 | 30 |
| 合計 | | **169** | **35** | **36** | **240** |

- G01～G04 讀取原片旁的 `影片檔名_made_ranges.json`。G02 還需 `data/20261207-2_confirmed_misses.json`。其餘負樣本由程式從遠離標註的訓練片段挑選，不必逐球標記所有沒進的球。
- G05 讀取 `data/20261130/20261130-2.txt`，準備資料時會在 `output/even_training/` 產生對應的 `_made_ranges.json`。要修正 G05，先改 TXT。
- 可用 `python -m tools.review_ranges --game 1` 產生核對影片，再開 `output/range_review/index.html`。支援 G01～G04。每球多留前後各 2 秒，網頁匯出的修正清單需手動更新到標註。

以下為 G01 的單筆格式範例。時間單位為秒，`source` 必須指向與預測相同的原片。

```json
{
  "source": "data/20261207-1.MP4",
  "events": [
    {"id": 1, "start": 29, "end": 31, "range": "00:29–00:31"}
  ]
}
```

## 訓練模型

`train_even.py` 目前用固定的 G01～G05 重現實驗，訓練的是 R(2+1)D-18 進球／未進球分類器，YOLO 權重維持不變。**只想拿現有模型剪影片，直接回到[剪輯與審片](#剪輯與審片)。**

### 1. 準備五部影片的樣本

已有 `output/even_training/G01.json` 到 `G05.json` 和對應的 `frames.rgb`，且原片與標註都沒改過，可以跳到下一步。首次建立時，五部 RGB 快取共需約 27 GiB，另留空間給權重與中間檔。

```bash
for game in 1 2 3 4 5; do
  python train_even.py --prepare "$game" || break
done
```

`--prepare 5` 會將 TXT 轉出的標註存到 `output/even_training/20261130-2_made_ranges.json`，保留 `data/` 下的原有標註。這個指令只處理第 5 部，最後會讀取前四部的結果來匯出 `output/even_training/five_game_splits.csv`。請確認迴圈成功跑到 G05，再檢查 CSV 的 `split` 欄。遇到舊快取錯誤請看[排錯](#排錯)。

| 影片 | 128 × 128 裁切方式 | RGB 快取位置 |
|---|---|---|
| G01～G03 | 固定左上角 (932, 424) | `output/even_crops/G01/` 至 `G03/` |
| G04 | 固定左上角 (824, 472) | `output/G04_scan/` |
| G05 | YOLO 自動定位 | `output/full_game5/` |

每個進球區間挑一段動作明顯的短片，再加入未進球及背景片段。因此五部共有 **924 筆訓練樣本，其中 169 筆為進球**。開發集的 232 個候選點用來比對 35 顆人工標記的進球。

### 2. 選擇訓練版本

```bash
python train_even.py --train 5
```

第一次需要下載 Kinetics-400 預訓練權重。離線環境可在同一條指令加上 `--weights /path/to/r2plus1d_18-91a641e6.pth`，程式會檢查 SHA-256 前綴。不要傳入 YOLO 或已訓練好的二分類權重。

| 指令 | 訓練影片 | 驗證影片 | 用途 |
|---|---|---|---|
| `python train_even.py --train 5` | G01～G05 | G01～G05 | 目前預設剪輯模型 |
| `python train_even.py --train 4` | G01～G04 | G01～G04 | 四部模型，可用 `predict --model 4` |
| `python train_even.py --train 3` | G01～G03 | G01～G04 | 舊實驗，仍要準備 G04 |

每列只使用各影片對應的 train 或 val 時段。請分開執行 `--prepare` 與 `--train`。不帶參數時只會準備前四部並訓練三部、四部版本。

程式使用 CPU，先訓練線性分類層，再微調影片模型。兩輪微調讓每筆樣本各用一次原方向與水平翻轉，並且同一短片的 16 幀共用亮度、對比調整。現有流程記錄為 `linear_2`、`paired_3`、`paired_4`，用開發集事件 F1 選出最佳權重。

### 3. 確認結果與重新訓練

以五部版為例，結果位於 `output/even_training/train5/`。

| 檔案 | 用途 |
|---|---|
| `best.pt` | `predict --model 5` 實際讀取的權重 |
| `metrics.csv`、`summary.json` | 各輪指標、最佳輪次及停止原因 |
| `initial.pt`、`resume.pt` | 初始權重與續訓狀態 |
| `replay_4.json` | 第 4 輪權重重算驗證結果，最佳輪次可能不同 |

**重跑相同指令不一定會重新訓練。** 有 `summary.json` 時會跳過訓練並重算驗證；只有續訓狀態時會嘗試接續。若要從頭再訓練，先把整個 `train5/` 備份到其他位置，確認原路徑空出後再執行。新權重產生前，該版本無法剪片。

### 4. 新增第六部或修正標註

新影片先保存原片和完整進球區間。若只需要測模型，直接用 `predict` 和下方評估流程。要加入訓練，現有程式仍需調整以下位置。

1. [training/prepare_even.py](training/prepare_even.py) 與 [training/prepare_game5.py](training/prepare_game5.py) 定義來源、總幀數、裁切、快取與切分。新機位要重新確認籃框位置。
2. [train_even.py](train_even.py) 限制可選影片數和預期樣本數。加入新片後需同步更新資料載入與檢查。若要用新模型剪片，還要更新 [highlights.py](highlights.py) 的 `--model` 選項。
3. 修改 G01～G04 標註後，要先備份並重建對應的 `G0N_split.json`。G01～G03 在 `output/game3_experiment/`，G04 在 `output/game4_paired/`。既有切分檔會優先沿用，單改標註不會更新裡面的進球時間。若改過原片或裁切座標，也需重建對應 RGB 快取。

## 評估結果

### 比較四部和五部模型

兩版都已訓練完成、五部快取齊全後，執行以下指令，讓兩者使用同一組開發集候選點。

```bash
python -m training.compare_game5
cat output/even_training/five_game_dev/comparison.csv
```

本機既有報表的 `dev=all` 結果如下。直接比較各自的 `summary.json` 會混用不同的驗證影片。

| 模型 | 命中 TP | 誤判 FP | 漏判 FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 四部 | 31 | 3 | 4 | 91.2% | 88.6% | **89.9%** |
| 五部 | 30 | 5 | 5 | 85.7% | 85.7% | **85.7%** |

這次加入第 5 部後，開發集 F1 沒有提高。這 35 球來自既有影片的保留時段，尚未反映 36 球測試集或新場次的表現。訓練時各影片依訓練區間選動作門檻，整片 `predict` 則固定使用 8，兩種結果要分開看。

### 評估一部完整影片

以下示範用五部模型掃描 G02，請換成自己的原片與標註即可。G02 有部分時段用於訓練，這裡只示範指令。評估模型時用**人工排除前**的 JSON。

```bash
python highlights.py predict data/20261207-2.MP4 --out output/demo/g02_model5.mp4
python evaluate_highlights.py \
  --truth data/20261207-2_made_ranges.json \
  --predictions output/demo/g02_model5.json \
  --out output/demo/g02_report.json
```

預測時間落在人工區間內就算命中，每球最多配對一次。預設容許誤差為 0 秒，可加 `--tolerance 0.5` 向兩端各放寬半秒。比較模型時請固定相同標準。開啟同名 CSV 可逐筆查看誤判和漏判。

## 上傳與分享

**2026-12-15 筆記**　rclone 共用登入遇到 Google `403 rate_limit_exceeded`。12 月 14 日的三支影片先採手動上傳。從 `output/20261214/` 選取 `20261214-1_model5_reviewed.mp4`、`20261214-2_model5_reviewed.mp4`、`20261214-3_model5_reviewed.mp4`，放到 Drive 的 `basketball/20261214`。先檢查同名檔，再將影片設為「知道連結的任何人／檢視者」，用無痕視窗驗證。

### 用 Python 上傳

安裝 rclone。首次在新電腦設定時，將 `FOLDER_ID` 換成 Drive 目標資料夾網址中 `/folders/` 後面的 ID。已有 `.cloud_highlights.json` 可省略 `--folder-id FOLDER_ID`。

```bash
sudo apt install rclone
python cloud_highlights.py setup --folder-id FOLDER_ID
```

若共用登入受到限制，依 [rclone OAuth 說明](https://rclone.org/drive/#making-your-own-client-id) 啟用 Google Drive API，加入自己的測試帳號並建立「桌面應用程式」用戶端。下載 JSON 後，改用下列指令設定，換成實際檔案路徑和資料夾 ID。

```bash
python cloud_highlights.py setup --client-json ~/Downloads/basketball.json --folder-id FOLDER_ID
```

自訂 OAuth 設定存放在 `~/.config/basketball_highlights/`。後續 `setup`、`mkdir`、`upload` 自動沿用。測試模式授權通常七天到期。不要分享或提交憑證。

```bash
python cloud_highlights.py mkdir 20261214
python cloud_highlights.py upload output/20261214/*_model5_reviewed.mp4 --dir 20261214 --share
```

`upload --dir` 會自動建立缺少的子目錄，可省略 `mkdir`。同名同內容會沿用，重名或內容不同時會停止。**`--share` 開放知道連結的人檢視影片**。只沿用既有權限請用 `--no-share`，這不會撤銷既有分享。

### Google Chat 與舊版流程

- `python send_chatbot.py` 會直接發送至測試群組。請在專案根目錄的 `.chat_settings.json` 設定 `{"test_webhook_url": "測試群組的 Webhook 網址"}`，限制為本人可讀寫，勿提交。執行前確認群組及三個影片連結，程式沒有預覽模式。
- `cloud_highlights.py --drive` 的收件、審片、Gmail 與 cron 操作見[舊版雲端流程](docs/drive-inbox.md)。它使用 `auto --method yolo`，與本頁的五部模型分開。
- 舊版人工標記可用 `python highlights.py -h` 查看 `init`、`scan`、`review`、`label`、`dataset`。單獨查看 YOLO 軌跡偵測選項可用 `python shot_detector.py -h`。

## 排錯

| 現象 | 處理方式 |
|---|---|
| `python` 找不到套件 | 回到含 `pyproject.toml` 的目錄，執行 `uv sync --locked --extra detection` 和 `source .venv/bin/activate`。 |
| 缺少 `basketball.json_io` 等專案模組 | 確認下載同一版本的完整程式。如果只拿到部分檔案，請從該分支重新取得。 |
| 找不到 `ffprobe` | 確認系統已安裝 FFmpeg，並執行 `ffprobe -version`。Python 套件附的 FFmpeg 執行檔無法代替 `ffprobe`。 |
| `No such filter: drawtext` 或編號字型載入失敗 | 使用有 `drawtext` 的 FFmpeg。程式指定 `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`，macOS 若無法載入，可改在已安裝 `fonts-dejavu-core` 的 Ubuntu 或 WSL 剪輯。 |
| `原片不存在` | 檢查 `src` 或 JSON 的 `source`。換電腦後參考[搬移說明](#換電腦要帶什麼)。 |
| 找不到 `best.pt` | 在專案根目錄執行，確認 YOLO 與指定版本的分類權重都在正確位置。 |
| `No stable hoop` 或籃框靠近邊界 | 檢查原片開頭是否看得到完整籃框。跟拍、移動機位和頻繁切換鏡頭不適合這條流程。 |
| 影格率錯誤 | 用上方 `ffprobe` 檢查。程式嚴格比對 `60000/1001`，整數 60 fps 也會被拒絕。 |
| 輸出已存在 | MP4、同名 JSON 或五部模型的預覽檔任一存在都會停止。改用新的 `--out`，保留原版供對照。 |
| VS Code 沒聲音 | 五部版開 `preview/` 下的 MP4。其他播放器或上傳請用上一層的 AAC 版。 |
| `KeyError: 'frames'` | G05 舊版 `output/full_game5/crop.json` 缺少幀數。若資料已備妥可跳過準備。要重新解碼時，先將整個 `output/full_game5/` 移到備份位置，再跑 `python train_even.py --prepare 5`。 |
| `Invalid decoded frame count` | 檢查是否使用原始五部影片。重新剪過或轉檔的版本可能與固定幀數不同。 |

### 本機測試

```bash
python -m unittest discover -s tests -v
```

Chat 測試會模擬 HTTP 請求，不會送出訊息。單獨檢查影片流程可執行 `python -m unittest discover -s tests -p 'test_r2*.py'`。
