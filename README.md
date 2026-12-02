# 籃球進球精華工具

在本機用 Python + FFmpeg 完成「找候選 → 人工確認 → 剪輯 → 匯出標註素材」。原片不會更動。已附這次 v4 的 10 個進球，以及使用者指出的 2 個未進球標註。

目前沒有訓練好的 AI 模型。`scan` 是籃框區域的畫格差異掃描，分數是動作量，不是進球機率；會漏球，也會抓到籃板、手、背景動作。必須看球從框上進入、穿網落下的連續畫面，不能只看球出現在籃框下方。

## 快速開始

在終端機執行：

```sh
cd /Users/lucas.chen/Desktop/basketball_highlights
uv run highlights.py check
```

使用 uv 管理 Python 3.12 環境及 `imageio-ffmpeg`（內含 FFmpeg）。先安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再執行：

```sh
uv sync
uv run highlights.py check
```

`pyproject.toml` 已固定 `imageio-ffmpeg==0.8.2`。第一次 `uv sync` 會建立 `.venv` 與 `uv.lock`；請保留產生的 `uv.lock`，之後可用 `uv sync --locked` 重建相同環境。uv 已安裝且已建立 `.venv`；本次 `uv sync` 因執行環境無法解析 `pypi.org` 而失敗，依賴安裝與 `uv.lock` 尚未完成。請在本機終端機執行 `uv sync`，成功後再執行下列指令。

`highlights.py` 為 150 行，保留原指令；確認頁樣板另存 `review.html`。若想使用自己的 FFmpeg，可設定 `FFMPEG=/完整路徑/ffmpeg`。原有全域 Python 套件不會被改動。

## 重新輸出這次的 10 球

```sh
uv run highlights.py render --out output/highlights_v4.mp4
```

依原片時間排序，僅輸出標記 `made` 的事件。保留原聲（原片若無聲音則輸出無聲）、30 fps、人物放大裁切；清除來源時間碼並重設時間戳記。逐段編碼，最後合併，避免同時開啟大量解碼器。輸出後自動完整解碼檢查，旁邊的 JSON 紀錄各段來源時間。既有精華檔不覆寫，重跑請換輸出檔名。AAC 合併可能有極小的封裝時間差，以播放器實際時長為準。

## 檢查與標註

```sh
uv run highlights.py review --out output/review
open output/review/index.html
```

每個事件會產生完整回合、4 秒籃框特寫與 20 fps 逐格圖。可使用瀏覽器播放器調慢播放。標記說明：

- `made`：已確認進球，會加入精華。
- `miss`：未進球，保留作為負樣本。
- `uncertain`：看不清楚，不加入精華，也不匯入訓練資料。
- `candidate`：尚未檢查。

頁面更改後按「下載已標註的 project JSON」。**未下載的變更不會儲存**。瀏覽器不能直接覆寫本機專案；以下載的 JSON 繼續操作，例如：

```sh
uv run highlights.py --project ~/Downloads/reviewed_project.json render --out output/reviewed_highlights.mp4
```

也可直接修改 JSON 或使用指令：

```sh
uv run highlights.py label made_01 uncertain
```

`data/seed_v4.json` 是原始標註備份，`data/current_game.json` 是預設工作檔。

## 處理另一場影片

```sh
uv run highlights.py --project data/new_game.json init /完整路徑/影片.MP4
```

先用文字編輯器設定 `data/new_game.json`：

- `rim_crop`：籃框與籃網區域 `[寬, 高, 左上角x, 左上角y]`。
- `highlight_crop`：精華畫面裁切區域，同樣格式。
- `session_id`：每次拍攝／每場比賽的識別碼。

預設座標**只適用於這次固定機位**，不要直接套用不同鏡位。座標使用原片像素，裁切範圍不可超出原片；精華寬高建議偶數。相機移動的影片須分段重新設定。可先手動新增一個時間點，用 `review` 確認裁切。

```sh
uv run highlights.py --project data/new_game.json add 120.5
uv run highlights.py --project data/new_game.json review --out output/new_review
```

候選掃描先試 60 秒，再擴大範圍（`--start` 與 `--seconds` 都以秒為單位）：

```sh
uv run highlights.py --project data/new_game.json scan --start 0 --seconds 60 --threshold 3 --gap 3
uv run highlights.py --project data/new_game.json review --out output/new_review
```

`threshold` 越低候選越多；`gap` 是候選間最短秒數，太大可能漏掉補籃。掃描避開現有事件附近，保留原標籤。全片解碼需要時間，會顯示每分鐘進度。掃描時間點不一定是進球瞬間，確認時可手動修正事件的 `time`、`start`、`end`；時間是原片起點起算秒數，片段需長 10–15 秒並包含事件。不要把未看到結果的最後幾秒標為 made。

## 未來訓練 AI

可以用這些人工標註微調影片分類模型。適合判斷的是「籃框附近一段連續影像是否進球」，單張球在籃框下方的圖片容易造成這次的誤判。

```sh
uv run highlights.py dataset --out output/dataset
```

會匯出 `made/`、`miss/` 的 4 秒籃框片段與 `manifest.json`；紀錄來源、事件與 `session_id`，不匯出 uncertain/candidate。不同專案請使用不同輸出資料夾，避免同名素材覆蓋。此命令準備資料，不會啟動訓練。

建議下一階段：

1. 持續收集多場、不同球員與光線的進球和未進球。尤其保留打框彈出、擦網、籃板、遮擋等易混淆負樣本。這次 10 正例、2 負例只夠建立流程，無法證明模型可靠。
2. 按整場拍攝切分 train/validation/test；相同回合、相鄰片段及其增強版本不能跨組。先保留獨立場次做測試，不要把同片切出的近似畫面隨機分散到訓練及測試集。
3. 使用預訓練影片分類模型微調 made/miss，另外保留看不清楚時交由人工處理的機制。可從 VideoMAE 或 Torchvision 的影片分類模型開始，避免從零訓練。
4. 用驗證集調門檻，優先看 precision（收錄的球有多少真的進），同時記錄 recall（真正進球有多少被找到）。最後在未參與調整的整場影片測試，包含候選掃描漏掉的進球，不能只測已找到的片段。
5. 初期模型只負責排序候選；人工確認後才寫入 made。積累更多跨場測試證據，再決定是否讓高信心結果自動收錄。模型分數需要校準，不能直接宣稱是準確的進球機率。

官方參考：
- [Hugging Face：VideoMAE 影片分類微調](https://huggingface.co/docs/transformers/tasks/video_classification)
- [Torchvision：影片分類模型](https://docs.pytorch.org/vision/stable/models.html)

## 測試

```sh
uv run python -m unittest discover -s tests -v
```

`output/` 放產生的影片、確認頁與資料集，`data/` 放來源路徑和人工標註。來源 MP4 不複製進專案。更換原片位置時請修改 JSON 的 `source`。
