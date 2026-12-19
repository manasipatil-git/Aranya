"""Inspect exact Hugging Face file sizes and revisions for BioCLIP 2 (and BioCLIP v1)."""

import requests

for repo in ["imageomics/bioclip-2", "imageomics/bioclip"]:
    r = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=20)
    print(f"=== {repo} (HTTP {r.status_code}) ===")
    if r.status_code == 200:
        j = r.json()
        print("  revision sha:", j.get("sha"))
    rt = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=20)
    if rt.status_code == 200:
        for f in rt.json():
            sz = f.get("size")
            if isinstance(sz, int):
                print(f"  {f['path']:40s} {sz/1e6:9.2f} MB  ({sz:,} B)")
            else:
                print(f"  {f['path']:40s} {sz}")
    print()
