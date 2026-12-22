"""Local paths, experiment settings and handoff between scripts."""
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.getenv("OUTFIT_ROOT", BASE / "artifacts")).expanduser().resolve()
LOCAL_ROOT = PROJECT_ROOT / "work"
CACHE_DIR = PROJECT_ROOT / "cache"
VICTOR_REPO_DIR = LOCAL_ROOT / "VICTOR_official"
VICTOR_COMMIT = "5a8a765c5e304c13b20b2992dd52a6aa9a26e59b"
CLIP_COMMIT = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
FLIP_EPOCHS, FLIP_BATCH_SIZE, FLIP_LR = 20, 32, 1e-4
M0_EPOCHS, M0_LR = 20, 1e-4
E2E_EPOCHS, E2E_LR, E2E_STEP_SIZE, E2E_GAMMA = 20, 1e-4, 10, 0.1
E2E_MARGIN, E2E_LAMBDA, MID_ALPHA = 0.1, 0.1, 0.2
REPAIR_BATCH_SIZE, REPAIR_QUERY_CHUNK = 128, 32
REPAIR_WEIGHTS = dict(compatibility=1.0, mid=1.0, relation=1.0)
HPO_EPOCHS, HPO_N_TRIALS = 12, 10
SEED = 0

for key, folder in {"HF_HOME":"huggingface", "TORCH_HOME":"torch", "NLTK_DATA":"nltk"}.items():
    os.environ.setdefault(key, str(CACHE_DIR / folder))


def write_run(stage, **values):
    PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    path = PROJECT_ROOT / f"{stage}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_run(stage):
    path = PROJECT_ROOT / f"{stage}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run {stage} first.")
    return json.loads(path.read_text(encoding="utf-8"))


def read_evaluation():
    run = read_run("02_repair_and_test")
    if run["training"] != read_run("01_training"):
        raise ValueError("Training changed. Run 02_repair_and_test.py again.")
    return run


def local_images(directory):
    paths = sorted(p for p in Path(directory).expanduser().iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not 2 <= len(paths) <= 19:
        raise ValueError("Provide 2–19 product images in the selected directory.")
    return {p.name: p.read_bytes() for p in paths}

M0_BATCH_SIZE = 512
E2E_BATCH_SIZE = 512
