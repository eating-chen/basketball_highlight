# 在 VS Code 追蹤 R(2+1)D-18 的第一批訓練影片

四段影片都猜對了，模型還能學到什麼？我們用五部影片重訓實驗中，**第一次微調的第一批影片**來看。先找出這批裡唯一一顆進球，再一路跟著它看模型的預測、損失（loss）和梯度。

練習會讀取已經存好的權重，算完梯度就結束。**不用重新訓練，也不會改寫模型。** 想先了解資料來源可以看[訓練導讀](training.md)，想看模型內部的卷積層可以看 [R(2+1)D-18 架構](r2plus1d.md)。

## 先在 WSL 跑一次

在 VS Code 開啟專案，按 `Ctrl+P` 貼上 `basketball/modeling/trace_batch.py`。再開啟 WSL 終端機，從專案根目錄執行以下指令。

```bash
cd /home/eating/basketball_highlight
uv run --no-sync python -m basketball.modeling.trace_batch
```

這份練習使用本機的 Python 3.12 環境、五部影片的 `frames.rgb` 快取、`data/processed/` 下的 `G01.json` 到 `G05.json` 和 `models/train5_extra/initial.pt`。這些快取與訓練產物沒有收進 Git。若手上只有原始碼，可先對照下方的實測值閱讀，正式訓練程式的連結都在下一節。

執行後先找這三行。批次（batch）就是一次送進模型、一起計算損失的幾段影片。

```text
訓練段數、驗證候選、標註進球 1087 232 35
epoch 3, batch 1 [1040, 1063, 2, 448]
輸入、答案、水平翻轉 [4, 3, 16, 112, 112] [0, 0, 1, 0] [False, True, False, False]
```

答案裡唯一的 `1` 在第三個位置。對照上一行，第三個位置的樣本編號是 `2`。等一下就從 `train[2]` 開始追。

## 先定位正式訓練程式

正式入口是 [train.py](../basketball/modeling/train.py)。用 `--train 5 --original-windows` 選和本練習一致的五部原版取樣，加上 `--extra-negatives` 便會從同一份 JSON 讀取補充樣本。兩版都呼叫 `run()`。

| 想追的動作 | 在正式程式裡看哪裡 | 練習檔對應位置 |
| --- | --- | --- |
| 合併五份 JSON | [train.py 的 dataset()](../basketball/modeling/train.py#L35) | 第 17 行 |
| 把樣本編號換成影片 | [video_tuning.py 的 video_inputs()](../basketball/modeling/video_tuning.py#L40) | 第 24 行建立讀取函式，第 45 行取畫面 |
| 先學會分兩類 | [train.py 的 run()](../basketball/modeling/train.py#L220)、[video_tuning.py 的 probe()](../basketball/modeling/video_tuning.py#L99) | 第 28～30 行直接載入這一步的成果 |
| 打亂資料、翻轉畫面、算損失 | [train_augmented.py 的 _train_epoch()](../basketball/modeling/train_augmented.py#L53) | 第 37～60 行 |
| 算梯度、更新參數 | [train_augmented.py 第 65～67 行](../basketball/modeling/train_augmented.py#L65) | 第 61 行算梯度，練習到此為止 |
| 驗證並保留最佳權重 | [train_augmented.py 第 151～162 行](../basketball/modeling/train_augmented.py#L151) | 只在正式訓練執行 |

### 為什麼第一批就寫著 epoch 3？

正式流程先載入 [Kinetics-400 預訓練權重](../basketball/modeling/video_tuning.py#L25)。[run()](../basketball/modeling/train.py#L248) 暫時移除最後的分類層，再由 [pool()](../basketball/modeling/train.py#L70) 取出每段影片的 512 個特徵值。接著裝上 `Linear(512, 2)`，用 L-BFGS 學習如何將這些特徵轉成「沒進」和「進球」兩個分數。這一步固定影片特徵提取器，只將訓練集的特徵與標籤交給 `probe()`。

程式把這次分類層訓練記作 `linear_2`，並存下 `initial.pt`。這個 `2` 是[程式指定的編號](../basketball/modeling/train.py#L255)，`probe()` 只呼叫一次。接下來才開始微調整個模型，兩輪分別叫 `paired_3` 和 `paired_4`。練習從 `initial.pt` 出發，所以第一批顯示 `epoch 3`。

## 第一站　把一筆 JSON 變成 16 張圖片

在 VS Code 的 WSL 終端機啟動 Python 除錯器。以下指令會停在練習檔第 45 行，準備執行 `x = batch(idx.tolist())`。

```bash
uv run --no-sync python -m pdb -c 'b 45' -c continue -m basketball.modeling.trace_batch
```

接下來在 `(Pdb)` 提示符後逐行輸入指令。`p` 會印出變數，`n` 會執行目前這行並停在下一行。想提前離開可輸入 `q`。

```text
p idx.tolist()
p train[2]
p train[108]
```

| 指令 | 本次輸出 | 怎麼讀 |
| --- | --- | --- |
| `p idx.tolist()` | `[1040, 1063, 2, 448]` | 從打亂的清單取前四筆，數字是樣本索引 |
| `p train[2]` | `[1, 9235, 1]` | G01，從第 9235 幀開始，標籤為進球 |
| `p train[108]` | `[1, 85991, 0]` | G01，從第 85991 幀開始，新增的負樣本之一，這批沒抽到它 |

**樣本索引和球號要分開看。** Python 從 0 開始計數，`train[2]` 是清單第三筆，對上 G01 人工標註的第 4 球（02:33～02:36）。[訓練導讀](training.md) 介紹的第 2 球則是 `train[0] = [1, 4901, 1]`。

### 新增的 163 段從哪裡來？

原 model5 有 169 段進球和 755 段負樣本。[dataset.py 的 extra_negatives()](../basketball/dataset.py#L295) 將每場的動作門檻暫時減半，在低於原門檻的候選中優先挑動作較強的片段。每場最多補入該場訓練進球數量的片段。

每個新增視窗都要完整落在訓練區間，距區間邊界、進球標註和 G02 已知未進球至少 5 秒，且不和已有樣本或其他新視窗重疊。合格片段先標成 `0`，可能包含投失或背景動作，若進球漏標也可能混進來。最後得到 **169 段進球、918 段負樣本，共 1,087 段**。驗證候選與標註維持原樣。

### 畫面究竟在哪一行讀進來？

`video_inputs()` 回傳一個叫作 `batch` 的函式。到第 45 行呼叫它時，[batch(ids)](../basketball/modeling/video_tuning.py#L47) 才依照索引去讀對應的 RGB 畫面。以 `train[2]` 為例，G01 對應 `files[0]`，起始幀是 9235。

```python
files[0][sample_window(9235)]
# 等同於
files[0][9235:9296:4]
```

[sample_window()](../basketball/features.py#L25) 選定 61 幀的區間，每隔 4 幀取一張。Python 切片不含右端點 9296，最後一張是 9295。以原片 `60000/1001` fps 計算，首尾相隔約一秒。

```text
9235  9239  9243  9247  9251  9255  9259  9263
9267  9271  9275  9279  9283  9287  9291  9295
```

現在繼續輸入以下四行，觀察影片 `x` 和正確答案 `y`。

```text
n
p x.shape
n
p y.tolist()
```

`x.shape` 是 `[4, 3, 16, 112, 112]`。每段的 16 張 RGB 圖片原本各為 128 × 128，經預訓練模型的影像轉換後，尺寸與排列如下。

| 批次大小 | RGB 通道 | 時間 | 高度 | 寬度 |
| ---: | ---: | ---: | ---: | ---: |
| 4 段 | 3 | 16 幀 | 112 像素 | 112 像素 |

`y.tolist()` 是 `[0, 0, 1, 0]`。每段影片只有一個答案。第 47 行的 [augment()](../basketball/modeling/train_augmented.py#L16) 會做水平翻轉、亮度和對比調整，同一段的 16 幀共用設定。這批只有第二段被翻轉。

## 第二站　看模型怎麼替第三段打分數

在同一個 `(Pdb)` 工作階段輸入以下指令。`b 54` 在第 54 行設中斷點，`c` 讓程式繼續跑到那裡。

```text
b 54
c
p logits[2].tolist()
p probabilities[2].tolist()
p loss.item()
p model.fc.bias.grad
```

剛才跑過了這三行。

```python
logits = model(inputs)
probabilities = logits.detach().softmax(dim=1)
loss = nn.functional.cross_entropy(logits, y)
```

| 變數 | 這次看到的值 | 意義 |
| --- | --- | --- |
| `logits[2]` | `[-1.78567, 1.78572]` | 第三段的兩個原始分數，順序是沒進、進球 |
| `probabilities[2]` | `[0.02735, 0.97265]` | softmax 把分數轉成總和為 1 的兩個值 |
| `loss.item()` | `0.009449` | 四段影片的平均交叉熵損失 |
| `model.fc.bias.grad` | `None` | 還沒執行反向傳播，分類層偏差尚無梯度 |

這裡的 `[2]` 指這批裡的第三段。它碰巧也是 `train[2]`，因為 `idx[2] == 2`。例如第一段就要去找 `train[1040]`。

### 四段都猜對了，為什麼 loss 還有值？

對每一段影片，交叉熵取出模型分給**正確類別**的機率，再算 `-ln(機率)`。程式直接把原始分數 `logits` 交給 `cross_entropy()`。練習另外算出 `probabilities`，方便我們用眼睛核對。

| 影片與起始幀 | 答案 | 模型進球分數 | 單段 loss |
| --- | --- | ---: | ---: |
| G05 · 17842 | 沒進 | 0.2675% | 0.002679 |
| G05 · 64902 | 沒進 | 0.0013% | 0.000013 |
| **G01 · 9235** | **進球** | **97.2652%** | **0.027729** |
| G03 · 39136 | 沒進 | 0.7349% | 0.007376 |

第三段的正確類別是進球，所以算 `-ln(0.972652) ≈ 0.027729`。第一段的正確類別是沒進，要改用 `-ln(1 - 0.002675) ≈ 0.002679`。四段取平均就是剛才的 `0.009449`。即使四段都選對類別，模型給正確類別的機率仍然有高低之分，這個差距就能提供學習訊號。

## 第三站　分清楚算梯度和更新權重

繼續讓程式執行第 61 行的 `loss.backward()`，再檢查一次同一個變數。

```text
b 62
c
p model.fc.bias.grad.tolist()
q
```

這次得到約 `[0.004328, -0.004328]`。兩個數字是損失對分類層兩個偏差參數的梯度，描述參數稍微改變時，損失會往哪個方向變、變化有多大。**此刻權重還沒更新。**

回到正式程式的 [\_train_epoch()](../basketball/modeling/train_augmented.py#L59)，對照每一批會做的事。

```python
opt.zero_grad(set_to_none=True)
flips = paired_mask(idx, epoch)
loss = nn.functional.cross_entropy(
    model(augment(batch(idx.tolist()), gen, flips)), labels[idx]
)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
opt.step()
```

1. `zero_grad()` 清掉上一批的梯度。中間的巢狀呼叫就是練習檔拆開給你看的取樣、資料增強、模型預測和損失計算。
2. `backward()` 算出梯度。接著限制整體梯度的大小，避免單批梯度過大。
3. **`opt.step()` 才真正更新參數。** [AdamW 的設定](../basketball/modeling/train_augmented.py#L123) 給影片特徵提取器的學習率是 `2e-6`，最後分類層則是 `5e-5`。微調時 `BatchNorm3d` 的運行統計量保持固定。

一輪（epoch）會看完全部 1,087 段。每批最多 4 段，所以共有 271 批各 4 段，最後一批 3 段，總計 **272 次更新**。練習只觀察第一批，第一批的平均損失不能代表整輪。

## 最後，哪一輪會留下來？

每輪結束後，[score()](../basketball/modeling/video_tuning.py#L67) 對 232 段驗證候選算進球分數，保留大於 0.5 的預測。[evaluate()](../basketball/modeling/evaluate.py#L36) 再把預測時間和 35 顆人工標註進球一對一配對。訓練資料的第三欄是標籤，驗證候選的第三欄則是動作高峰幀號，要用它換算原片時間。

| 重訓階段 | 整輪訓練 loss | 命中 | 誤報 | 漏報 | 驗證 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只訓練分類層 `linear_2` | — | 30 | 12 | 5 | 77.92% |
| 第一輪微調 `paired_3` | 0.2672 | 30 | 3 | 5 | **88.24%** |
| 第二輪微調 `paired_4` | 0.2803 | 32 | 15 | 3 | 78.05% |

第 4 輪多抓到 2 球，也多了 12 次誤報。[選模型的條件](../basketball/modeling/train_augmented.py#L160) 是驗證 F1 必須比之前更高，所以這次的 `models/r2plus1d_5_extra.pt` 保留第 3 輪。36 顆保留測試進球沒有參與選擇。

想自己核對，可用 VS Code 的 `Ctrl+P` 開啟下表前兩份紀錄。後兩份 `.pt` 是供 PyTorch 載入的權重，列出路徑方便分辨版本。

| 路徑 | 可以確認什麼 |
| --- | --- |
| `models/train5_extra/metrics.csv` | 各階段的訓練損失和驗證成績 |
| `models/train5_extra/summary.json` | 最佳輪次 `best.epoch` 與最後輪次 `last_epoch` |
| `models/r2plus1d_5_extra.pt` | 這次重訓的分類器權重，供程式載入 |
| `models/r2plus1d_5.pt` | `predict --model 5` 仍然使用的原版分類器權重 |

若想把分數對回實際球賽時間，用瀏覽器開啟 `reports/comparison/scores.html`，選「全部 35 顆標註進球」。這裡比較的是兩版模型在驗證集的結果，和剛才用 `initial.pt` 觀察的訓練批次屬於不同階段。
