# R(2+1)D-18 如何辨識進球？

想像你把影片暫停在球剛碰到籃框的那一刻。光看這張圖，能確定球進了嗎？

| 同一個瞬間，兩種可能 | 前一刻 | 暫停畫面 | 下一刻 | 再過幾幀 |
| --- | --- | --- | --- | --- |
| 進球 | 球從上方落下 | 球碰到籃框 | 球往網內落 | 球從網下出現 |
| 沒進 | 球從上方落下 | 球碰到籃框 | 球向外彈起 | 球落在籃框旁 |

**R(2+1)D-18 是一種影片分類模型。** 它能把畫面中的形狀、位置，以及這些特徵隨時間的變化一起納入判斷。在這個專案裡，它每次看籃框附近約一秒的短片，輸出「沒進」和「進球」兩個分數。

## 從整場比賽到一段短片

用 `predict` 掃描新影片時，[predict.py](../basketball/modeling/predict.py) 把工作分成三步。

| 步驟 | 要回答的問題 | 做法 |
| --- | --- | --- |
| 定位 | 看畫面的哪裡？ | YOLO 找籃框，裁出附近 128 × 128 的區域。 |
| 找候選 | 哪些時刻值得看？ | [features.py](../basketball/features.py) 比較前後幀的像素差，找出動作高峰。 |
| 分類 | 這段動作像進球嗎？ | R(2+1)D-18 讀取一段短片，計算進球分數。 |

這也提供了排查漏球的方法。先看那一球有沒有產生候選。若候選階段漏掉了這球，後面的分類器就沒有機會判斷。若有候選，再看裁切範圍和分類分數。

## 名字裡的「2+1」是什麼？

一段影片有兩個空間方向（高度、寬度）和一個時間方向（先後順序）。卷積可以想成用一個小視窗掃過資料，從局部範圍找出有用的特徵。以下視窗尺寸都按 **時間 × 高度 × 寬度** 排列。

一般的 3D 卷積可以用 `3 × 3 × 3` 的視窗，一次看三個時間點，每個時間點各看 3 × 3 的區域。R(2+1)D 把工作拆開。以 TorchVision 的 `Conv2Plus1D` 為例：

```text
輸入一段影片的特徵
        ↓
空間卷積  1 × 3 × 3    在同一個時間點，觀察相鄰位置
        ↓
BatchNorm + ReLU      調整特徵的尺度，加入非線性變換
        ↓
時間卷積  3 × 1 × 1    在同一個位置，觀察相鄰時間點
        ↓
輸出結合空間與時間的特徵
```

回到開頭那顆球。空間卷積可能對球的輪廓、籃框邊緣產生反應。時間卷積則能辨認這些反應出現和消失的順序。疊加多層後，模型能結合更大範圍、更長時間的線索。這些線索由訓練資料學得，程式沒有逐幀提供球的座標。

**那為什麼原始碼兩次都寫 `nn.Conv3d`？** 因為兩次處理的資料都保留時間、高度、寬度。看 `kernel_size` 就知道它沿哪些方向觀察相鄰資訊。第一個視窗的時間長度是 1，第二個視窗的高度和寬度都是 1。

### R 和 18 又代表什麼？

- **R 是殘差網路（Residual Network）。** 在一個殘差區塊裡，輸入會沿捷徑傳到區塊末端，與卷積算出的結果相加。尺寸相同時可以寫成 `x + F(x)`，其中 `F(x)` 是這個區塊學到的調整量。
- **18 沿用 ResNet-18 的深度命名。** 四個階段各有兩個殘差區塊，每個區塊有兩個主要卷積位置，加上開頭和最後的分類層，合計 `1 + 4 × 2 × 2 + 1 = 18`。空間與時間卷積拆開實作後，直接數程式裡的 `Conv3d` 會得到更多層。每段取幾幀由專案另外設定。

架構原理可對照 [Tran 等人的原始論文](https://arxiv.org/abs/1711.11248)，實作可看 [TorchVision 的 VideoResNet 原始碼](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/video/resnet.html) 中的 `Conv2Plus1D`、`BasicBlock` 和 `VideoResNet.forward()`。

## 跟著一顆球走過網路

沿用[訓練導讀](training.md)裡 G01 的第 2 球。這段從第 4901 幀開始。原片幀率為 `60000/1001` fps，從第 4901 幀到第 4961 幀約一秒，含頭尾共 61 幀。每隔 4 幀取一張，就得到 16 張。

```text
4901, 4905, 4909, 4913, …, 4953, 4957, 4961
```

[video_inputs()](../basketball/modeling/video_tuning.py) 套用預訓練權重搭配的影像轉換，將每張 128 × 128 的裁切畫面縮放、中心裁切並正規化。送入網路的張量（Tensor）是一組有固定排列順序的數字。以一段短片為例，`[1, 3, 16, 112, 112]` 依序表示 **批次大小、RGB 通道數、時間點數、高度、寬度**。

| 經過的層 | 輸出形狀 | 這一步做什麼 |
| --- | --- | --- |
| 輸入 | `[1, 3, 16, 112, 112]` | 一段短片的 RGB 數值 |
| stem | `[1, 64, 16, 56, 56]` | 由三個顏色通道提取 64 個特徵通道 |
| layer1 | `[1, 64, 16, 56, 56]` | 保持尺寸，透過殘差區塊組合特徵 |
| layer2 | `[1, 128, 8, 28, 28]` | 合併相鄰時間與位置的資訊 |
| layer3 | `[1, 256, 4, 14, 14]` | 用更多通道表示更大範圍的特徵 |
| layer4 | `[1, 512, 2, 7, 7]` | 每個通道仍保留時間和空間資訊 |
| avgpool + flatten | `[1, 512]` | 每個通道沿時間和空間取平均，得到 512 個數值 |
| fc | `[1, 2]` | 把 512 個數值組合成「沒進」和「進球」兩個分數 |

最後的兩個分數叫作 **logits**，可以是任意實數。驗證時，[score()](../basketball/modeling/video_tuning.py) 用 softmax 轉成兩個總和為 1 的機率。假設 logits 是 `[0, 2]`，換算後約為 `[0.119, 0.881]`。第二個值大於專案門檻 `0.5`，就保留這個候選。這組數字只用來示範換算。

## 模型怎麼從辨識動作學會判斷進球？

[TorchVision 的預訓練權重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html) 已經在 Kinetics-400 的 400 種動作上學過影片特徵。這個專案沿用那些特徵，把最後的分類層換成兩類，這種做法稱為**遷移學習**。

```python
# 摘自 basketball/modeling/video_tuning.py 的預設載入流程
WEIGHTS = R2Plus1D_18_Weights.KINETICS400_V1
model = r2plus1d_18(weights=WEIGHTS)
model.fc = nn.Linear(512, 2)
```

五部影片版接著分兩階段訓練。

1. **先練分類層（linear probing）。** [pool()](../basketball/modeling/train.py) 先取出每段的 512 個特徵值。[probe()](../basketball/modeling/video_tuning.py) 固定這些特徵，只學怎麼把它們組合成兩類分數。
2. **再微調整個網路（fine-tuning）。** [train_augmented.py](../basketball/modeling/train_augmented.py) 讓影片特徵也能跟著籃球資料調整。AdamW 給原網路的學習率是 `2e-6`，新分類層是 `5e-5`，兩者相差 25 倍。兩輪內每段各看一次原方向與水平翻轉版。

想看標籤如何產生、參數如何更新，以及為什麼最後用事件 F1 選權重，請接著讀[從一顆進球看懂訓練流程](training.md)。

## 動手驗證每層的尺寸

在已安裝 `detection` 相依套件的專案根目錄執行。PyTorch 的 `meta` 裝置只推算形狀，不需要影片、GPU 或下載權重，也不會產生預測結果。

```bash
uv run --no-sync python - <<'PY'
import torch
from torchvision.models.video import r2plus1d_18

with torch.device("meta"):
    model = r2plus1d_18(weights=None, num_classes=2).eval()
    x = torch.empty(1, 3, 16, 112, 112)
    for name in ("stem", "layer1", "layer2", "layer3", "layer4", "avgpool"):
        x = getattr(model, name)(x)
        print(name, list(x.shape))
    x = x.flatten(1)
    print("flatten", list(x.shape))
    print("fc", list(model.fc(x).shape))
PY
```

試著把輸入的 `16` 改成 `8`，觀察哪些欄位跟著變動。最後仍會得到兩個分數，因為輸入幀數決定模型看多少畫面，分類層決定模型回答幾種類別。
