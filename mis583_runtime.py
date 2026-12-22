"""MIS583 Group 08 | Shared local setup, dependencies and VICTOR imports. """
import importlib.metadata as metadata
import inspect
import json
import os
import platform
import random
import subprocess
import sys
from config import PROJECT_ROOT, LOCAL_ROOT, VICTOR_COMMIT, CLIP_COMMIT, VICTOR_REPO_DIR
from pathlib import Path

from datetime import datetime, timezone

DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MANIFEST_DIR = DATA_DIR / 'manifests'
CANDIDATE_DIR = DATA_DIR / 'candidates'
FEATURE_DIR = PROJECT_ROOT / 'features'
FLIP_FEATURE_DIR = FEATURE_DIR / 'flip'
CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'
FLIP_CKPT_DIR = CHECKPOINT_DIR / 'flip'
PHASE_A_CKPT_DIR = CHECKPOINT_DIR / 'phase_a'
PHASE_B_CKPT_DIR = CHECKPOINT_DIR / 'phase_b'
PHASE_C_CKPT_DIR = CHECKPOINT_DIR / 'phase_c'
VLM_DIR = PROJECT_ROOT / 'vlm'
RESULT_DIR = PROJECT_ROOT / 'results'
LOG_DIR = PROJECT_ROOT / 'logs'
CONFIG_DIR = PROJECT_ROOT / 'configs'
CACHE_DIR = PROJECT_ROOT / 'cache'
SRC_DIR = PROJECT_ROOT / 'src'
LOCAL_DATA_DIR = LOCAL_ROOT / 'data'
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MANIFEST_DIR,
    CANDIDATE_DIR,
    FLIP_FEATURE_DIR,
    FLIP_CKPT_DIR,
    PHASE_A_CKPT_DIR,
    PHASE_B_CKPT_DIR,
    PHASE_C_CKPT_DIR,
    VLM_DIR,
    RESULT_DIR,
    LOG_DIR,
    CONFIG_DIR,
    CACHE_DIR,
    SRC_DIR,
    LOCAL_DATA_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

os.environ['HF_HOME'] = str(CACHE_DIR / 'huggingface')
os.environ['TORCH_HOME'] = str(CACHE_DIR / 'torch')
os.environ['NLTK_DATA'] = str(CACHE_DIR / 'nltk')
print('Project root:', PROJECT_ROOT)
print('Local root:', LOCAL_ROOT)

VICTOR_REPO_URL = 'https://github.com/stevejpapad/Visual-InCompatibility-Transformer.git'
if not VICTOR_REPO_DIR.exists():
    subprocess.run(['git', 'clone', VICTOR_REPO_URL, str(VICTOR_REPO_DIR)], check=True)

    subprocess.run(['git', 'checkout', '--detach', VICTOR_COMMIT], cwd=VICTOR_REPO_DIR, check=True)
revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=VICTOR_REPO_DIR, text=True).strip()
if revision != VICTOR_COMMIT:
    raise RuntimeError(f"Unexpected VICTOR revision in {VICTOR_REPO_DIR}: {revision}")

import clip
import nltk
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import transformers
from PIL import Image
from tqdm.auto import tqdm

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NLTK_DIR = CACHE_DIR / 'nltk'
NLTK_DIR.mkdir(parents=True, exist_ok=True)
if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', download_dir=str(NLTK_DIR), raise_on_error=True)

if str(VICTOR_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(VICTOR_REPO_DIR))
from prepare_polyvore import fetch_features, fetch_polyvore
from data_loaders import DatasetIterator_FLIP, DatasetIterator_VICTOR
from models import FLIP, VICTOR
from FLIP import extract_visual_features, train_flip
from VICTOR import run_experiment

for obj in [
    fetch_polyvore,
    fetch_features,
    DatasetIterator_FLIP,
    DatasetIterator_VICTOR,
    FLIP,
    VICTOR,
    train_flip,
    extract_visual_features,
    run_experiment
]:
    source = Path(inspect.getfile(obj)).resolve()
    assert source.is_relative_to(VICTOR_REPO_DIR.resolve()), f'Unexpected source: {source}'

environment_config = {
    'experiment_version': 'v2_20261214',
    'seed': SEED,
    'python': platform.python_version(),
    'device': str(DEVICE),
    'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'victor_commit': VICTOR_COMMIT,
    'clip_commit': CLIP_COMMIT,
    'packages': {name: metadata.version(name) for name in [
        'torch',
        'torchvision',
        'numpy',
        'pandas',
        'scikit-learn',
        'timm',
        'transformers',
        'sentence-transformers',
        'nltk',
        'clip',
        'Pillow',
        'tqdm'
    ]}
}
timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
with open(CONFIG_DIR / f'environment_{timestamp}.json', 'w', encoding='utf-8') as f:
    json.dump(environment_config, f, indent=4)

print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
print('Device:', DEVICE)
print('GPU:', environment_config['gpu'])
print('VICTOR official modules imported successfully.')
