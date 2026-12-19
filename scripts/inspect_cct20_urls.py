"""Inspect official LILA Science Caltech Camera Traps metadata URLs."""

import re
import requests

URL = "https://lila.science/datasets/caltech-camera-traps"
r = requests.get(URL, timeout=30)
print("HTTP status:", r.status_code)
hits = sorted(set(re.findall(r"https://[^\s\"'<>]+", r.text)))
for u in hits:
    if any(k in u.lower() for k in ["lilawildlife", "caltech", "eccv", "cct", "json", "zip"]):
        print(" ", u)
