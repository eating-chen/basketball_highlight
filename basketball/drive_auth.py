"""Keep the basketball CLI's custom Google OAuth credentials outside the project."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def install_client(source, target, remote):
    data = json.loads(source.read_text(encoding="utf-8"))
    client = data.get("installed") if isinstance(data, dict) else None
    if not isinstance(client, dict):
        raise ValueError("請使用 Google OAuth 桌面應用程式的 JSON")
    client_id, secret = client.get("client_id"), client.get("client_secret")
    if not (
        isinstance(client_id, str)
        and re.fullmatch(r"[\w.-]+\.apps\.googleusercontent\.com", client_id)
        and isinstance(secret, str)
        and re.fullmatch(r"[A-Za-z0-9_.-]+", secret)
    ):
        raise ValueError("Google OAuth 用戶端 ID 或密鑰格式錯誤")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Only copy these fields. Never accept custom authorization endpoints from JSON.
    with NamedTemporaryFile("w", dir=target.parent, delete=False) as output:
        output.write(
            f"[{remote}]\ntype = drive\nscope = drive\nclient_id = {client_id}\nclient_secret = {secret}\n"
        )
    Path(output.name).replace(target)


@contextmanager
def drive_config(remote, source=None):
    if not re.fullmatch(r"[\w][\w.-]*", remote):
        raise ValueError("無效的 rclone 連線名稱")
    target = Path.home() / ".config" / "basketball_highlights" / f"{remote}.conf"
    if source:
        install_client(source.expanduser(), target, remote)
    if not target.is_file():
        yield
        return
    previous = os.environ.get("RCLONE_CONFIG")
    os.environ["RCLONE_CONFIG"] = str(target)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("RCLONE_CONFIG", None)
        else:
            os.environ["RCLONE_CONFIG"] = previous
