"""上傳剪好的精華，或輪詢 Google Drive 收件資料夾。"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from basketball.cloud_jobs import ROOT, VIDEO_TYPES, poll, rclone
from basketball.drive_auth import drive_config


def upload_video(video, remote, folder_id, share):
    """Upload one file and verify the stored content before requesting a public link."""
    video = video.expanduser().resolve(strict=True)
    if (
        not video.is_file()
        or video.suffix.lower() not in VIDEO_TYPES
        or not video.stat().st_size
    ):
        raise ValueError("請指定一支非空的影片")
    if not re.fullmatch(r"[\w][\w.-]*", remote) or not re.fullmatch(
        r"[\w-]+", folder_id
    ):
        raise ValueError("請確認 rclone 連線名稱和 Google Drive 資料夾 ID")
    folder = remote + ":"
    target = folder + video.name
    flags = ["--drive-root-folder-id", folder_id]
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()

    def matching_files():
        files = json.loads(
            drive_listing(
                remote, "lsjson", folder, "--hash-type", "md5", "--files-only", *flags
            )
        )
        matches = [f for f in files if f["Name"] == video.name]
        if len(matches) > 1:
            raise ValueError("雲端有多個同名檔，無法確定分享對象")
        return matches

    matches = matching_files()
    if not matches:
        rclone("copyto", video, target, "--immutable", "--checksum", *flags)
        matches = matching_files()
    hashes = (
        {k.lower(): v for k, v in matches[0].get("Hashes", {}).items()}
        if matches
        else {}
    )
    if (
        not matches
        or matches[0].get("Size") != video.stat().st_size
        or hashes.get("md5") != digest
    ):
        raise ValueError("雲端檔案與本機內容不符，未設定分享連結")
    if share:
        link = rclone("link", target, *flags, capture=True).strip()
        if not link.startswith("https://"):
            raise ValueError("沒有取得分享網址")
        return link
    return f"已核對影片 {video.name}，沿用雲端權限"


def ensure_directory(remote, folder_id, path):
    parts = path.rstrip("/").split("/")
    if any(
        not part.strip()
        or part.strip() in {".", ".."}
        or "\\" in part
        or ":" in part
        or not part.isprintable()
        for part in parts
    ):
        raise ValueError("請使用相對目錄，例如 20261214/精華")
    for name in parts:
        flags = ["--drive-root-folder-id", folder_id]
        for attempt in range(2):
            items = json.loads(drive_listing(remote, "lsjson", remote + ":", *flags))
            matches = [item for item in items if item["Name"] == name]
            if matches or attempt:
                break
            rclone("mkdir", remote + ":" + name, *flags)
        if len(matches) != 1 or not matches[0].get("IsDir") or not matches[0].get("ID"):
            raise ValueError(f"無法確認唯一資料夾「{name}」，請檢查同名檔案或目錄")
        folder_id = matches[0]["ID"]
    return folder_id


SETTINGS = ROOT / ".cloud_highlights.json"


def drive_listing(remote, *args):
    try:
        return rclone(*args, capture=True, capture_errors=True)
    except subprocess.CalledProcessError as error:
        if "empty token found" not in (error.stderr or ""):
            raise ValueError(error.stderr or str(error)) from error
    print("尚未完成登入，請開啟下方新網址完成 Google 授權。", flush=True)
    rclone("config", "reconnect", remote + ":", "--auto-confirm", capture=True)
    return rclone(*args, capture=True)


def drive_command(command, argv):
    parser = argparse.ArgumentParser(prog=f"cloud_highlights.py {command}")
    parser.add_argument("--remote", help="rclone 連線名稱，預設 gdrive")
    parser.add_argument("--folder-id", help="Google Drive 資料夾 ID")
    if command == "setup":
        parser.add_argument(
            "--client-json", type=Path, help="Google OAuth 桌面應用程式 JSON"
        )
    if command == "mkdir":
        parser.add_argument("directory", help="建立或沿用子目錄，例如 20261214/精華")
    if command == "upload":
        parser.add_argument(
            "--dir", dest="directory", help="上傳到子目錄，缺少時自動建立"
        )
        parser.add_argument("videos", nargs="+", type=Path)
        parser.add_argument(
            "--share",
            action=argparse.BooleanOptionalAction,
            help="建立公開檢視連結，--no-share 只繼承資料夾既有權限",
        )
    args = parser.parse_args(argv)
    try:
        config = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
        remote = args.remote or config.get("remote", "gdrive")
        folder = args.folder_id or config.get("folder_id", "")
        if not re.fullmatch(r"[\w][\w.-]*", remote) or not re.fullmatch(
            r"[\w-]+", folder
        ):
            parser.error("請指定有效的 --remote 和 --folder-id")
        with drive_config(remote, getattr(args, "client_json", None)):
            connected = remote + ":" in rclone("listremotes", capture=True).splitlines()
            if command == "setup":
                if not connected:
                    print(
                        "請在瀏覽器完成 Google 登入。如未自動開啟，請使用終端機顯示的本機網址。",
                        flush=True,
                    )
                    # The config summary contains tokens. Only display rclone's stderr login prompts.
                    rclone(
                        "config",
                        "create",
                        remote,
                        "drive",
                        "scope",
                        "drive",
                        capture=True,
                    )
                drive_listing(
                    remote,
                    "lsf",
                    remote + ":",
                    "--drive-root-folder-id",
                    folder,
                    "--max-depth",
                    "1",
                )
                default_share = (
                    config.get("share", False)
                    if folder == config.get("folder_id")
                    and remote == config.get("remote")
                    else False
                )
                SETTINGS.write_text(
                    json.dumps(
                        dict(remote=remote, folder_id=folder, share=default_share),
                        indent=2,
                    )
                    + "\n"
                )
                print("已連線並確認可讀取目標資料夾。")
                return 0
            if not connected:
                parser.error("尚未連線，請先執行 python cloud_highlights.py setup")
            if command == "mkdir":
                dest = ensure_directory(remote, folder, args.directory)
                print(f"目錄已就緒 https://drive.google.com/drive/folders/{dest}")
                return 0
            share = args.share
            if share is None:
                share = (
                    config.get("share") is True
                    and folder == config.get("folder_id")
                    and remote == config.get("remote")
                )
            if args.directory is not None:
                folder = ensure_directory(remote, folder, args.directory)
                print(f"上傳目錄 https://drive.google.com/drive/folders/{folder}")
            for video in args.videos:
                print(
                    f"{video.name} → {remote}  {'開放連結檢視' if share else '沿用資料夾權限'}",
                    flush=True,
                )
                print(upload_video(video, remote, folder, share), flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


def main():
    if sys.argv[1:2] in (["setup"], ["mkdir"], ["upload"]):
        return drive_command(sys.argv[1], sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="首次登入用 setup，建立目錄用 mkdir 目錄名稱，上傳用 upload 影片路徑 --dir 目錄名稱。--drive 用於自動剪輯排程。",
    )
    parser.add_argument("--drive", required=True, help="例如 gdrive:籃球精華")
    parser.add_argument("--email", help="自己的收件 Gmail。省略時將審片連結印在終端機")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "reports/cloud_jobs")
    args = parser.parse_args()
    if ":" not in args.drive or args.drive.rstrip("/").endswith(":"):
        parser.error("--drive 請指定 Drive 目錄，例如 gdrive:籃球精華")
    return poll(args)


if __name__ == "__main__":
    raise SystemExit(main())
