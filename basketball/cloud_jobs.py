"""Poll the Google Drive inbox and process approved jobs."""

import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from email.message import EmailMessage
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".mkv"}


def rclone(*args, capture=False, capture_errors=False):
    local = ROOT / ".venv/bin/rclone"
    binary = local if local.is_file() else shutil.which("rclone")
    if not binary:
        raise ValueError("找不到 rclone，請執行 sudo apt install rclone")
    return subprocess.run(
        [str(binary), *map(str, args)],
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture_errors else None,
    ).stdout


def remote_files(folder: str) -> list[dict]:
    return json.loads(rclone("lsjson", "--files-only", folder, capture=True))


def drive_link(path: str, folder: bool = False) -> str:
    entry = json.loads(rclone("lsjson", "--stat", path, capture=True))
    link_type = "drive/folders" if folder else "file/d"
    return f"https://drive.google.com/{link_type}/{entry['ID']}"


def notify(email: str | None, subject: str, body: str) -> None:
    print(f"{subject}\n{body}", flush=True)
    if email:
        message = EmailMessage()
        message["From"] = message["To"] = email
        message["Subject"] = subject
        message.set_content(body)
        subprocess.run(["msmtp", "-t"], input=message.as_bytes(), check=True)


def render_to(output, *args):
    manifest = output.with_suffix(".json")
    if output.is_file() and manifest.is_file():
        return
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / output.name
        subprocess.run(
            [
                sys.executable,
                ROOT / "highlights.py",
                *map(str, args),
                "--out",
                temporary,
            ],
            cwd=ROOT,
            check=True,
        )
        temporary.with_suffix(".json").replace(manifest)
        temporary.replace(output)


def review_numbers(folder: str) -> list[int] | None:
    approvals = [
        entry for entry in remote_files(folder) if entry["Name"] == "exclude.txt"
    ]
    if not approvals:
        return None
    if len(approvals) != 1 or not 0 < approvals[0]["Size"] <= 4096:
        raise ValueError("請提交一個非空、4 KB 以內的 exclude.txt")
    text = rclone("cat", f"{folder}/exclude.txt", capture=True).strip()
    if text.lower() == "keep":
        return []
    numbers = re.split(r"[\s,，]+", text)
    if not all(re.fullmatch(r"[1-9][0-9]*", number) for number in numbers):
        raise ValueError("exclude.txt 請填要排除的編號，例如 5 7 9，或填 keep 保留全部")
    return sorted(set(map(int, numbers)))


def process_video(args, entry):
    job_id, name = entry["ID"], entry["Name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        raise ValueError("Google Drive 檔案 ID 格式不符")
    job = args.work_dir / job_id
    if (job / "finished").exists():
        return
    if (job / "scan_failed").exists():
        print(f"{name} 上次掃描失敗，請檢查 {job / 'scan_failed'}", flush=True)
        return
    job.mkdir(parents=True, exist_ok=True)
    source = job / ("source" + Path(name).suffix.lower())
    review = f"{args.drive}/review/{job_id}"
    draft = job / "draft.mp4"
    review_sent = job / "review_sent"
    # Exclusions refer to the exact numbering of the draft already sent.
    if review_sent.exists() and not (
        draft.is_file() and draft.with_suffix(".json").is_file()
    ):
        raise ValueError(
            f"請還原 {job} 中送審時的 draft.mp4 和 draft.json，避免編號錯置"
        )
    if not source.exists():
        temporary = source.with_suffix(source.suffix + ".download")
        rclone("copyto", f"{args.drive}/incoming/{name}", temporary)
        temporary.replace(source)
    if not review_sent.exists():
        try:
            render_to(draft, "predict", source, "--model", "5")
        except subprocess.CalledProcessError as error:
            (job / "scan_failed").write_text(
                f"初版剪輯結束碼 {error.returncode}，請檢查執行紀錄。\n"
            )
            raise
        rclone("copyto", draft, f"{review}/draft.mp4")
        notify(
            args.email,
            f"籃球精華待確認：{name}",
            f"審片資料夾：{drive_link(review, folder=True)}\n"
            "看完 draft.mp4 後，上傳 exclude.txt。寫下要刪除的編號，例如 5 7 9。全部保留請寫 keep。",
        )
        review_sent.touch()
    numbers = review_numbers(review)
    if numbers is None:
        return
    final = draft
    if numbers:
        key = hashlib.sha256(str(numbers).encode()).hexdigest()[:16]
        final = job / f"reviewed-{key}.mp4"
        render_to(
            final,
            "render",
            "--from-json",
            draft.with_suffix(".json"),
            "--exclude-highlights",
            *numbers,
        )
    destination = f"{args.drive}/final/{job_id}/highlights.mp4"
    rclone("copyto", final, destination)
    notify(args.email, f"籃球精華終版完成：{name}", drive_link(destination))
    (job / "finished").touch()


def poll(args):
    args.drive = args.drive.rstrip("/")
    args.work_dir = args.work_dir.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    with (args.work_dir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("已有排程在處理影片")
            return 0
        incoming = f"{args.drive}/incoming"
        rclone("mkdir", incoming)
        videos = [
            entry
            for entry in remote_files(incoming)
            if Path(entry["Name"]).suffix.lower() in VIDEO_TYPES
        ]
        names = Counter(entry["Name"] for entry in videos)
        for entry in videos:
            try:
                if names[entry["Name"]] > 1:
                    raise ValueError("incoming 有同名影片，請將兩支影片取不同檔名")
                process_video(args, entry)
            except (
                KeyError,
                OSError,
                ValueError,
                subprocess.CalledProcessError,
            ) as error:
                print(f"{entry['Name']}：{error}", file=sys.stderr)
                failed = True
    return int(failed)
