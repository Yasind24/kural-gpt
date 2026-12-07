"""Small conveniences for running the notebooks on Colab, Kaggle or a laptop."""

from __future__ import annotations

import os
import shutil
import sys

SMOKE = os.environ.get("KURALGPT_SMOKE") == "1"   # set by scripts/smoke_test.sh only


def in_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def setup_storage(use_drive: bool = True, drive_dir: str = "/content/drive/MyDrive/kural-gpt") -> None:
    """Keep data/ and checkpoints/ in Google Drive on Colab.

    Colab wipes the machine when the session ends. Storing the tokenizer, the
    tokenised corpus and the checkpoints in Drive means notebook 03 can pick up
    what notebook 02 trained yesterday.
    """
    os.makedirs("data", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    if not (use_drive and in_colab()):
        print("storage: local folders data/ and checkpoints/")
        return
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive")
    for d in ("data", "checkpoints", "results"):
        target = os.path.join(drive_dir, d)
        os.makedirs(target, exist_ok=True)
        if os.path.islink(d):
            continue
        if os.path.isdir(d):
            for name in os.listdir(d):                       # keep anything already there
                src = os.path.join(d, name)
                if not os.path.exists(os.path.join(target, name)):
                    shutil.move(src, target)
            shutil.rmtree(d)
        os.symlink(target, d)
    print(f"storage: data/, checkpoints/ and results/ live in {drive_dir}")
