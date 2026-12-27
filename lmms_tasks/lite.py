"""Convert PhD v1.1 pairs to the input schema of lmms-eval's PhD scorer."""
import os
from collections import Counter
from pathlib import Path

from datasets import Dataset
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "AIMClab-RUC/PhD"
REVISION = "37b3ff2102740b825a6adf4a27178530d9a1c2d7"
VAL_IDS = frozenset(Path(__file__).with_name("val2014_ids.txt").read_text().split())
INSTRUCTION = " In case there is an inconsistency between the context and the image content, you should follow the image. "


def expand(rows):
    """Each COCO pair yields six prompts. Each CCS pair yields two."""
    docs = []
    counts = Counter()
    for i, row in enumerate(rows):
        ccs = row.get("ccs_description") is not None
        image_id = row["image_id"]
        if ccs:
            path = f"images/CCS_images/{image_id}.png"
        else:
            image_id = image_id.zfill(12)
            split = "val2014" if image_id in VAL_IDS else "train2014"
            path = f"images/{split}/COCO_{split}_{image_id}.jpg"
        for mode in (("ccs",) if ccs else ("base", "sec", "icc")):
            prefix = row["context"][mode] + INSTRUCTION if mode in ("sec", "icc") else ""
            for answer in ("yes", "no"):
                meta = {
                    "question_id": f"lite_{mode}_{i}_{answer}",
                    "question": prefix + row[f"{answer}_question"],
                    "answer": answer,
                    "task": row["task"],
                    "mode": "phd-" + mode,
                }
                docs.append({"json": meta, "image_path": path})
                counts[mode] += 1
    expected = {"base": 1704, "sec": 1704, "icc": 1704, "ccs": 1506}
    if counts != expected:
        raise ValueError(f"Expected the complete PhD v1.1 split, got {dict(counts)}")
    return Dataset.from_list(docs)


def visual(doc):
    """Use an existing local data directory or the shared Hugging Face cache."""
    root = os.environ.get("PHD_DATA_ROOT")
    rel = doc["image_path"]
    if root:
        path = Path(root) / rel
    else:
        path = hf_hub_download(REPO, rel, repo_type="dataset", revision=REVISION)
    with Image.open(path) as im:
        return [im.convert("RGB")]
