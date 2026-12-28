#!/usr/bin/env python3
"""
Create the Hugging Face Space that serves as the submission's public
"Demo Link".

- Free CPU basic tier (no auth needed by judges).
- Boots in the LABELED simulated mode (instant + reproducible).
  The "Load Patram" button is still present — on GPU hardware it runs the
  real Patram 1.5-7B; on the free CPU Space the 7B download doesn't fit,
  so we point that out in the app UI instead of failing silently.
Run: .venv311/bin/python scripts/create_space.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
WORK = ROOT / ".space_build"

from huggingface_hub import HfApi

REPO = "Greninjado/bharatgen-patram-demo-space"
# Files the Space needs (demo + its imports). Kept small for fast deploys.
FILES = [
    "src/__init__.py",
    "src/demo/__init__.py",
    "src/demo/app.py",
    "src/patram/__init__.py",
    "src/patram/engine.py",
    "src/patram/simulated.py",
    "src/rag/__init__.py",
    "src/rag/rag_pipeline.py",
    "src/synthetic/__init__.py",
    "src/trust/__init__.py",
    "src/trust/gstin.py",
    "src/eval/__init__.py",
    "requirements.txt",
    "README.md",
]

SPACE_DOCKERFILE = """\
# Hugging Face Spaces — Docker SDK Streamlit Space
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
ENTRYPOINT ["streamlit", "run", "main.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
"""


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir()

    for rel in FILES:
        src = ROOT / rel
        if not src.exists():
            print(f"MISSING {rel} — skipping")
            continue
        (WORK / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, WORK / rel)

    # root entrypoint that HF's Streamlit auto-detection expects.
    # (app.py is module-level Streamlit; importing it runs the whole app.
    #  set_page_config fires as the first command, so it's safe.)
    (WORK / "main.py").write_text(
        "# Hugging Face Spaces auto-detects Streamlit via main.py + streamlit in requirements\n"
        "import src.demo.app  # runs the app at import (module-level Streamlit)\n"
    )

    # NOTE: app.py imports src.patram.engine at module level, which imports
    # torch — so the FULL requirements (torch etc.) must stay, no trimming.
    # The 7B model won't load on the free CPU Space (disk); "Load Patram"
    # then fails gracefully and the app runs in LABELED simulated mode,
    # which is the intended demo path on this Space.
    shutil.copy(ROOT / "requirements.txt", WORK / "requirements.txt")
    (WORK / "Dockerfile").write_text(SPACE_DOCKERFILE)

    api = HfApi()
    api.create_repo(
        REPO,
        repo_type="space",
        private=False,
        exist_ok="ignore",
        space_sdk="docker",
        space_hardware="cpu-basic",
    )
    api.upload_folder(
        repo_id=REPO,
        repo_type="space",
        folder_path=str(WORK),
        commit_message="demo Space (labeled simulated mode on free CPU)",
    )
    url = f"https://huggingface.co/spaces/{REPO}"
    print("\nSPACE CREATED:", url)
    print("It takes ~2-5 min to build; the URL is valid immediately.")
    print("Demo Link for the form:", url)


if __name__ == "__main__":
    main()
