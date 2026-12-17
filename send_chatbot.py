"""Send weekly highlight links to the configured test group."""

import json
from pathlib import Path

import requests

CHAT_CONFIG = Path(__file__).with_name(".chat_settings.json")


def send_google_chat(text: str) -> None:
    config = json.loads(CHAT_CONFIG.read_text(encoding="utf-8"))
    webhook = config.get("test_webhook_url")
    if not webhook:
        raise ValueError("Missing test_webhook_url in .chat_settings.json")
    response = requests.post(
        webhook,
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()


links_list = [
    "https://drive.google.com/file/d/1T9ucwOxp9N9EkDsDhmzjCI-X79AdcM2z/view?usp=drive_link",
    "https://drive.google.com/file/d/1AdyGHoS_b6t-rQk1X8WJ_YjQTCmle31D/view?usp=drive_link",
    "https://drive.google.com/file/d/15zFY_FmGs6SHIYzD5xuegsp7GrXWt16S/view?usp=drive_link",
]
if __name__ == "__main__":
    send_google_chat(
        "週一的 Highlight 來囉！🏀💕\n"
        f"連結: {links_list[0]}\n{links_list[1]}\n{links_list[2]}"
    )
