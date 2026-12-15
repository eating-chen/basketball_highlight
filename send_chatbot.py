# send_chat.py
import os

import requests

test_webhook_url = "https://chat.googleapis.com/v1/spaces/AAQALlN0PhI/messages?key=AIzaSyDdI0hCZtE6vySjMm-WEfRq3CPzqKqqsHI&token=bWLKN5gJq-P8nD4U__0OD2pkD8-l2_qu8dS8o4aU4Oc"
prod_webhook_url = "https://chat.googleapis.com/v1/spaces/AAQA1UBCtNQ/messages?key=AIzaSyDdI0hCZtE6vySjMm-WEfRq3CPzqKqqsHI&token=mw4TwlnN8uaCqevyQmFDm2HOU372Ky2G-BbeuXLpcfc"

def send_google_chat(text: str) -> None:
    response = requests.post(
        prod_webhook_url,
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()

links_list = [
    "https://drive.google.com/file/d/1T9ucwOxp9N9EkDsDhmzjCI-X79AdcM2z/view?usp=drive_link",
    "https://drive.google.com/file/d/1AdyGHoS_b6t-rQk1X8WJ_YjQTCmle31D/view?usp=drive_link",
    "https://drive.google.com/file/d/15zFY_FmGs6SHIYzD5xuegsp7GrXWt16S/view?usp=drive_link"
]
if __name__ == "__main__":
    send_google_chat("週一的 Highlight 來囉！🏀💕\n"
                     f"連結: {links_list[0]}\n{links_list[1]}\n{links_list[2]}")