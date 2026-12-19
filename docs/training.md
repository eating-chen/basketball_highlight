# 從一顆進球看懂訓練流程

以 `python -m basketball.modeling.train --train 5` 為例，模型每次看籃框附近約一秒的短片，回答「這段有進球嗎？」。它學的是畫面隨時間的變化，所以同一段會取 **16 幀**，一起交給影片分類器 **R(2+1)D-18**。

這條流程沿用已經學過影片動作的 Kinetics-400 權重，再用五部球賽的標註微調。找籃框用的 YOLO 會讀取 `models/yolo_hoop.pt` 或根目錄的 `best.pt`，訓練過程不更新它。最後給 `predict --model 5` 用的分類器存放在 `models/r2plus1d_5.pt`。

想先了解模型為什麼要看連續畫面，可以讀 [R(2+1)D-18 如何辨識進球](r2plus1d.md)。裡面有逐層的資料尺寸和免下載權重的練習。

想在 VS Code 逐行看模型怎麼學，可以跟著 [實作導讀｜追蹤第一批影片，從讀檔到更新權重](trace_batch.md)。下文介紹原 model5 的 924 段訓練資料，實作導讀使用另加 163 段負樣本後的 1,087 段，並附上除錯時會看到的實際數值。

## 先讀哪些檔案？

先開 [train.py](../basketball/modeling/train.py)，從最下面的 `__main__` 看兩條路。`--prepare` 負責產生樣本清單，`--train` 透過 `run()` 讀清單、訓練、驗證。想先看模型在哪裡學習，可以直接跳到第 4 步。

| 順序 | 檔案與函式 | 閱讀時要找的答案 |
| --- | --- | --- |
| 1 | [dataset.py](../basketball/dataset.py) 的 `prepare()`、[event_split.py](../basketball/event_split.py) 的 `blocks()` 和 `train_windows()` | 哪些時段可以訓練？一顆球怎麼變成一筆樣本？ |
| 2 | [features.py](../basketball/features.py) 的 `sample_window()`、[video_tuning.py](../basketball/modeling/video_tuning.py) 的 `video_inputs()` | 樣本編號怎麼變成模型看到的畫面？ |
| 3 | [train.py](../basketball/modeling/train.py) 的 `pool()`、[video_tuning.py](../basketball/modeling/video_tuning.py) 的 `model_for()` 和 `probe()` | 如何利用預訓練模型，先教它區分兩類？ |
| 4 | [train_augmented.py](../basketball/modeling/train_augmented.py) 的 `main()`、`_train_epoch()` | 每次猜錯時，哪些參數會更新？ |
| 5 | [video_tuning.py](../basketball/modeling/video_tuning.py) 的 `score()`、[evaluate.py](../basketball/modeling/evaluate.py) 的 `evaluate()` | 一段短片的分數怎麼換算成整場抓到幾球？ |

第一個實驗 **model5** 由 `train.dataset(5)` 組合五場資料，再把 `data` 傳給 `train_augmented.main()`。後續的 `5-extra` 只在訓練集補入負樣本。執行 `make compare` 可用 [compare.py](../basketball/modeling/compare.py) 在同一組驗證候選上比較兩版。

## 1. 從人工標註到訓練樣本

打開 [G01 的進球標註](../data/raw/20261207-1_made_ranges.json)，找 `id = 2`。人工只記錄這球在 **01:20～01:23** 進，也就是原片第 80～83 秒。程式還要決定它屬於哪個資料集，以及該看這三秒中的哪一段。

1. **裁切籃框。** G01～G04 使用事先設定的座標。G05 透過 [prepare_game5.py](../basketball/prepare_game5.py) 呼叫 [predict.crop()](../basketball/modeling/predict.py)，建立新快取時用 YOLO 找框。每幀保留 128 × 128 的 RGB 畫面，依序存入 `frames.rgb`。
2. **按時間分組。** 同一部影片中，前一球結束到下一球開始相隔 12 秒以內就放在同一組。程式用固定亂數種子分配整組，降低相似畫面跨集合的機會。五部共 240 顆進球，169 顆用來訓練，35 顆用來選模型（JSON 的 `val`、CSV 的 `dev`），36 顆保留測試。G01 第 2 球分到訓練集。
3. **挑一段代表畫面。** `motion_curve()` 比較籃框附近小區域的前後幀，將像素差平滑成動作強度。配有標註的短片由 `train_windows()` 在區間內找動作最強的位置，盡量以它為中心取連續 61 幀。

在這次的 `data/processed/G01.json`，第一筆 `train` 是 `[1, 4901, 1]`。三個數字依序表示 **G01、從第 4901 幀開始、標籤為進球**。這裡存的是讀取畫面的位置，實際像素在 `data/interim/G01/frames.rgb`。

### 沒進球的例子從哪裡來？

[game2_annotations.py](../basketball/game2_annotations.py) 讀取 G02 的未進球標註，保留距離下一次進球至少 0.25 秒的緩衝。標籤 `0` 包含 G02 [人工確認的未進球](../data/raw/20261207-2_confirmed_misses.json)，也包含自動挑出的背景動作。程式用 `find_peaks()` 找出動作高峰，只有落在訓練時段、整段與該場訓練標註至少相隔 5 秒的候選，才會自動加入負樣本。**漏標一顆進球，就可能把它當成反例教給模型。**

五部版總共得到 **924 段短片，169 段進球、755 段未進球或背景**。如果模型每次都猜沒進，訓練樣本的答對率仍有約 82%，卻抓不到任何精華。這也是為什麼選模型時要看實際抓到幾球和誤報幾次。

### 新增負樣本版走哪條路？

兩個五部版都進入 [train.run()](../basketball/modeling/train.py)，共用相同的 `probe()`、`_train_epoch()` 和驗證流程。[extra_negatives()](../basketball/dataset.py) 在前處理階段算好補充清單，訓練時只有加上 `--extra-negatives` 才會使用。程式沿用 `data/processed/` 中的五份切分檔和原始訓練列，在每場尾端補入負樣本，保留相同的驗證候選與標註。這次合計 1,087 筆，正樣本仍為 169 筆。每輪從 231 批增加到 272 批。

[執行方式](../README.md#五部版加負樣本)涵蓋前處理與訓練。新增負樣本版的最佳權重為 `models/r2plus1d_5_extra.pt`，剪片時使用 `--model 5-extra`。訓練狀態和每輪指標在 `models/train5_extra/`。

## 2. 短片怎麼送進模型？

這五部原片的幀率是 `60000/1001` fps，約 59.94。接著看剛才的第 4901 幀。

```text
61 幀的範圍      4901 ～ 4961
每隔 4 幀取一張   4901, 4905, 4909, …, 4957, 4961  → 16 張
套用預訓練的影像轉換後，一段的形狀為 [1, 3, 16, 112, 112]
                                     批次 RGB 時間 高度 寬度
```

`video_inputs()` 用 `np.memmap` 從快取讀取當批需要的畫面，再用 `WEIGHTS.transforms()` 調整尺寸、裁切並正規化。模型同時看空間特徵和時間變化，例如球在籃框上方、接近籃框、穿過球網的連續畫面。

## 3. 先訓練最後一層，再微調整個模型

**第一階段 `linear_2`**　`pool()` 暫時移除最後的分類層，讓預訓練模型把每段短片轉成 512 個特徵值。接著把新的 `Linear(512, 2)` 接回去，輸出「未進球」和「進球」兩個分數。`probe()` 只用訓練集特徵和標籤，以 L-BFGS 最小化交叉熵加上 L2 正則化。這時影片特徵提取器維持原樣，結果存成 `initial.pt`。名稱中的 `2` 是程式指定的紀錄編號，這裡只呼叫一次 `probe()`。

**第二階段 `paired_3`、`paired_4`**　從 `initial.pt` 開始，將訓練集打亂後完整看兩輪。每段短片在兩輪中各看一次原方向和水平翻轉版，同一段的 16 幀共用亮度與對比調整，避免人為閃爍。

在 `_train_epoch()` 裡，每批最多 4 段，依序做以下動作。

1. `opt.zero_grad()` 清掉上一批梯度，`model(...)` 對每段輸出兩個分數。
2. `cross_entropy(..., labels[idx])` 計算預測和標籤的差距。拿 G01 第 2 球來說，模型越有把握猜「沒進」，這筆損失就越大。
3. `loss.backward()` 算出各參數的梯度，`clip_grad_norm_()` 把總梯度範數限制在 1.0。
4. `opt.step()` 用 AdamW 更新權重。原有影片網路的學習率較小（`2e-6`），新分類層較大（`5e-5`）。`BatchNorm3d` 維持評估模式，固定其運行統計量。

## 4. 怎麼知道模型真的抓到一球？

驗證時，程式會先找動作高峰，交給模型判斷，再和人工答案比對。準備資料時，`_training_proposals()` 只看各片的訓練時段，將動作門檻從 10 逐步降到 1，達到 90% 進球召回率就停。整片 `predict` 固定用門檻 8，結果可能不同。

換看 G01 第 8 球，人工標記 **04:46～04:49**。這次的 `val` 有一筆 `[1, 17213, 17243]`。注意第三欄在驗證集代表**動作高峰的幀號**，訓練集的第三欄才是 0 或 1。

- `score()` 用 softmax 算進球機率，只保留 **大於 0.5** 的候選。第 4 輪保留了這筆，時間為 `17243 ÷ (60000/1001) ≈ 287.67` 秒，落在第 8 球的 286～289 秒內。
- `evaluate()` 讓預測和標註一對一配對。這球算一次命中（TP）。若同一球額外報一次且無法配到其他球，就多一次誤報（FP）。沒配到預測的人工進球算漏報（FN），即使一開始就沒找到候選也算。

這次五部版有 232 個驗證候選，對照 35 顆人工進球。以下取自本機既有的 `models/train5/metrics.csv`，是同五部影片保留時段的開發集成績，尚未衡量新場次的表現。

| 階段 | 訓練 loss | 命中 TP | 誤報 FP | 漏報 FN | 事件 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear_2 | — | 29 | 15 | 6 | 0.734 |
| paired_3 | 0.313 | 30 | 10 | 5 | 0.800 |
| paired_4 | 0.371 | 30 | 5 | 5 | 0.857 |

第 4 輪的訓練 loss 上升了，但抓到的球一樣多，誤報少了 5 次。程式用 `F1 = 2 × TP / (2 × TP + FP + FN)` 選模型，只有嚴格提高才更新 `models/r2plus1d_5.pt`，所以這次選第 4 輪。

## 想自己跟著看或重跑

如果本機已有輸出，在專案根目錄執行以下唯讀指令，就能對照上面的兩顆球。這些輸出由本機產生，Git 沒有收錄。

```bash
head -n 10 data/processed/five_game_splits.csv
uv run python - <<'PY'
import json
from pathlib import Path

root = Path("data/processed")
game = json.loads((root / "G01.json").read_text())
print(game["train"][0])
print([row for row in game["val"] if row[2] == 17243])
report = json.loads((Path("models/train5/paired_4.json")).read_text())
print([row for row in report["details"]["G01"]["rows"] if row["truth_id"] == 8])
PY
cat models/train5/metrics.csv
```

要重現五部版，先依[資料清單](../README.md#準備訓練資料)備齊原片與標註，準備 Python 3.12、uv、FFmpeg、ffprobe、YOLO 權重和約 27 GiB 的 RGB 快取空間，另留空間給模型。首次訓練會下載預訓練權重。從專案根目錄執行，確認五部都準備成功後才會開始 CPU 訓練。

```bash
uv sync --locked --extra detection
(
  set -e
  uv run --extra detection python -m basketball.dataset
  uv run --extra detection python -m basketball.modeling.train --train 5
)
```

**重跑前先看既有輸出。** G01～G04 會沿用已有的切分檔，修改標註後要核對切分內容。G05 會重新讀 TXT 並匯出五部的切分表。`models/train5/` 有 `resume.pt` 且尚無 `summary.json` 時會嘗試續訓。完整跑完後再次執行會用 `pair_1.pt` 重算第 4 輪，檢查 `replay_4.json` 是否與原紀錄一致。最佳輪次請查 `summary.json` 的 `best`。

其他版本、離線權重、從頭重訓與新增影片的限制，見[根目錄訓練說明](../README.md#訓練模型)。
