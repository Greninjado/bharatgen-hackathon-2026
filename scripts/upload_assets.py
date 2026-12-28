#!/usr/bin/env python3
"""
Upload the two required submission assets to a public HuggingFace dataset repo
so they are reachable at stable public URLs with no viewer auth.

Run: .venv311/bin/python scripts/upload_assets.py
Prints the final public URLs for the HackerEarth form's "Video URL" and
"Presentation" fields.
"""
from pathlib import Path

ROOT = Path(__file__).parent.parent

from huggingface_hub import HfApi

REPO = "Greninjado/bharatgen-patram-demo"
ASSETS = [
    ("artifacts/patram_demo.mp4", "patram_demo.mp4"),
    ("artifacts/bharatgen_presentation.pptx", "bharatgen_presentation.pptx"),
]


def main():
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", private=False, exist_ok="ignore")
    for local_rel, remote in ASSETS:
        api.upload_file(
            path_or_fileobj=str(ROOT / local_rel),
            path_in_repo=remote,
            repo_id=REPO,
            repo_type="dataset",
            commit_message="submission assets",
        )
        print(f"uploaded {remote}")

    base = f"https://huggingface.co/datasets/{REPO}/resolve/main"
    print("\n=== PUBLIC URLs for the HackerEarth form ===")
    print(f"Video URL:       {base}/patram_demo.mp4")
    print(f"Presentation:    {base}/bharatgen_presentation.pptx")


if __name__ == "__main__":
    main()
