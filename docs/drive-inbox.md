# 舊版 Google Drive 收件與審片

這條流程用 `auto --method yolo` 剪初版，與 [README](../README.md) 的 `predict --model 5` 分開。請從專案根目錄執行。

先完成步驟 1–4，用一支有進球的短片手動跑一輪。確認終版剪得對後，再設定寄信和排程。

### 步驟 1：準備 Ubuntu／WSL 和 Google Drive

在 Ubuntu 終端機執行：

```sh
cd ~/basketball_highlight
uv sync --extra detection
sudo apt install rclone
rclone config
```

`rclone config` 選 `n` 建立新連線，名稱填 `gdrive`，儲存類型選 **Google Drive**（`drive`）。使用能讀取手動上傳檔案、也能寫入剪輯成果的 `drive` 權限，依提示用瀏覽器登入並授權。若需要建立自己的 Google OAuth Client ID，請照 [rclone 的 Google Drive 設定文件](https://rclone.org/drive/#making-your-own-client-id) 操作。儲存連線後，用 `rclone lsf gdrive:` 確認能讀取 Drive。

### 步驟 2：建立收件資料夾並剪初版

在 repo 內執行：

```sh
.venv/bin/python cloud_highlights.py --drive 'gdrive:籃球精華'
```

第一次會在 Google Drive 建立 `籃球精華/incoming`。進入該資料夾，上傳一支**至少 10 秒、籃框清楚且含進球**的短片，每支影片使用不同檔名。等 Drive 上傳完成後，再執行上面同一行。程式會下載原片，用 `--max-gap 0.3` 剪出有編號的 `draft.mp4`，並在終端機印出審片資料夾連結。

### 步驟 3：看初版並回傳要刪的編號

1. 打開終端機印出的 Drive 連結，播放資料夾內的 `draft.mp4`。
2. 記下要排除的片段。假設要刪畫面上的 `highlight/5`、`highlight/7`、`highlight/9`，用記事本建立純文字檔 `exclude.txt`，只寫 `5 7 9`。全部保留時寫 `keep`。
3. 把 `exclude.txt` 上傳到 **`draft.mp4` 所在的同一個 Drive 資料夾**，例如 `籃球精華/review/<影片 ID>/`。

### 步驟 4：確認終版

再跑一次步驟 2 的指令。程式會讀取 `exclude.txt`，把終版上傳到 `籃球精華/final/<影片 ID>/highlights.mp4`，並在終端機印出影片連結。刪除指定片段後，終版從 `highlight/1` 重新編號。整個審片流程完成前，請保留 `incoming` 的原片和本機 `output/cloud_jobs/` 裡的工作資料。

### 步驟 5（選用）：開啟 Gmail 通知

先取得 [Gmail 應用程式密碼](https://support.google.com/accounts/answer/185833)，並安裝 msmtp：

```sh
sudo apt install msmtp
mkdir -p ~/.config
(umask 077; touch ~/.config/basketball-gmail-password ~/.msmtprc)
chmod 600 ~/.msmtprc ~/.config/basketball-gmail-password
nano ~/.config/basketball-gmail-password
```

把應用程式密碼存成一行。接著用 `nano ~/.msmtprc` 加入以下設定，把兩處 `your-email@gmail.com` 換成你的 Gmail。如果原來已有 `account default`，請將它改成指向這個帳號。更多選項見 [msmtp 設定範例](https://marlam.de/msmtp/msmtp.html#A-user-configuration-file)。

```text
account basketball
host smtp.gmail.com
port 587
tls on
tls_starttls on
auth on
from your-email@gmail.com
user your-email@gmail.com
passwordeval cat ~/.config/basketball-gmail-password
account default : basketball
```

上傳一支新的測試片，再用下列指令執行。初版、終版完成後各寄一次連結給自己。先前已印出連結的任務會保留通知紀錄，所以用新檔測寄信較容易確認。

```sh
.venv/bin/python cloud_highlights.py --drive 'gdrive:籃球精華' --email your-email@gmail.com
```

### 步驟 6：每 5 分鐘自動執行

手動試跑成功後，在 Ubuntu／WSL 啟動 cron：

```sh
sudo apt install cron
sudo service cron start
mkdir -p output
crontab -e
```

在 crontab 加入下面這一行。替換實際 repo 路徑與信箱。先用終端紀錄收連結時，把 `--email your-email@gmail.com` 整段省略即可。

```cron
*/5 * * * * cd /home/eating/basketball_highlight && .venv/bin/python cloud_highlights.py --drive 'gdrive:籃球精華' --email your-email@gmail.com >> output/cloud_highlights.log 2>&1
```

用 `crontab -l` 確認設定有存下來，等第一輪執行後可用 `tail -f output/cloud_highlights.log` 看進度。Ubuntu／WSL 和 cron 服務要保持運行。上一次仍在剪片時，新一輪排程會跳過，避免重複剪片。

如果初版掃描失敗，先看終端或 log。處理問題後，刪除相應工作資料夾的 `scan_failed`，下次執行會重試。如果刪除清單填錯，請在 Drive 更新原來的 `exclude.txt`，使該資料夾只保有一份清單。
