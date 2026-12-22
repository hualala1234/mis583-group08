"""初始化展示環境。"""


def run(state):
    import config as cfg

    import hashlib
    import importlib.metadata as metadata
    import inspect
    import json
    import os
    import platform
    import random
    import sys
    from pathlib import Path

    BASE = cfg.BASE

    uploaded = cfg.local_images(state.images) if state.images else None
    evaluation = cfg.read_evaluation()
    training = evaluation["training"]
    PL_MODEL = training["selected"]
    DEMO_ROOT = cfg.PROJECT_ROOT
    DEMO_LOCAL_ROOT = cfg.LOCAL_ROOT
    DEMO_VICTOR_REPO = DEMO_LOCAL_ROOT / 'VICTOR_official'
    DEMO_SRC_DIR = DEMO_ROOT / 'src'
    DEMO_CACHE_DIR = DEMO_ROOT / 'cache'
    DEMO_ENV_CACHE = DEMO_CACHE_DIR / 'application_environment'
    DEMO_OUTPUT_DIR = DEMO_ROOT / 'results' / 'application_demo'
    for directory in [DEMO_LOCAL_ROOT, DEMO_ENV_CACHE, DEMO_OUTPUT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    os.environ['HF_HOME'] = str(DEMO_CACHE_DIR / 'huggingface')
    os.environ['TORCH_HOME'] = str(DEMO_CACHE_DIR / 'torch')
    os.environ['NLTK_DATA'] = str(DEMO_CACHE_DIR / 'nltk')
    print('Project root:', DEMO_ROOT)
    DEMO_FLIP_RUN_ID = training["FLIP_RUN_ID"]
    DEMO_FEATURE_CACHE_KEY = training["FEATURE_CACHE_KEY"]
    DEMO_MISFIT_CACHE_KEY = training["MISFIT_CACHE_KEY"]
    DEMO_E2E_RUN_ID = training["E2E_RUN_ID"]
    DEMO_EXT_RUN_ID = training["EXT_RUN_ID"]
    DEMO_TEST_RUN_ID = evaluation['test']

    def demo_read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    DEMO_FEATURE_CONFIG_PATH = DEMO_ROOT / 'features' / 'flip' / DEMO_FEATURE_CACHE_KEY / 'config.json'
    DEMO_FLIP_CHECKPOINT = DEMO_ROOT / 'checkpoints' / 'flip' / DEMO_FLIP_RUN_ID / 'best.pt'
    DEMO_EXT_RESULT_DIR = DEMO_ROOT / 'results' / 'single_stage' / DEMO_E2E_RUN_ID / 'optimized' / DEMO_EXT_RUN_ID
    DEMO_TEST_DIR = DEMO_ROOT / 'results' / 'final_test' / DEMO_TEST_RUN_ID
    required_paths = [
        DEMO_FEATURE_CONFIG_PATH,
        DEMO_FLIP_CHECKPOINT,
        DEMO_EXT_RESULT_DIR / 'config.json',
        DEMO_SRC_DIR / 'phase_b_model_v1.py',
        DEMO_SRC_DIR / 'phase_b_model_v2.py',
        DEMO_SRC_DIR / 'phase_b_pairwise_v1.py',
        DEMO_SRC_DIR / 'phase_b_pairwise_v2.py',
        DEMO_SRC_DIR / 'phase_b_fusion_v1.py',
        DEMO_TEST_DIR / 'final_summary'
    ]
    for path in required_paths:
        assert path.exists(), f'Missing: {path}'

    demo_feature_config = demo_read_json(DEMO_FEATURE_CONFIG_PATH)
    assert demo_feature_config['flip_run_id'] == DEMO_FLIP_RUN_ID
    assert demo_feature_config['emb_dim'] == 512
    DEMO_TIMM_VERSION = demo_feature_config['timm']
    DEMO_VICTOR_COMMIT = cfg.VICTOR_COMMIT
    DEMO_CLIP_COMMIT = cfg.CLIP_COMMIT
    demo_installed_version = metadata.version
    DEMO_EXPLANATION_ID = hashlib.sha256((BASE / 'prompts/explanation.txt').read_bytes()).hexdigest()[:16]

    import matplotlib
    matplotlib.use('Agg')
    import nltk
    import numpy as np
    import pandas as pd
    import timm
    import torch
    import transformers
    from PIL import Image
    def display(value):
        if isinstance(value, Image.Image):
            print(f'Image: {value.width} x {value.height}')
        else:
            print(value)

    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    assert torch.cuda.is_available(), '請切換到 GPU Runtime。'
    DEMO_DEVICE = torch.device('cuda')
    DEMO_SEED = 42
    random.seed(DEMO_SEED)
    np.random.seed(DEMO_SEED)
    torch.manual_seed(DEMO_SEED)
    torch.cuda.manual_seed_all(DEMO_SEED)
    assert timm.__version__ == DEMO_TIMM_VERSION
    assert transformers.__version__ == '4.57.6'
    DEMO_NLTK_DIR = DEMO_CACHE_DIR / 'nltk'
    DEMO_NLTK_DIR.mkdir(parents=True, exist_ok=True)
    if str(DEMO_NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(DEMO_NLTK_DIR))

    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', download_dir=str(DEMO_NLTK_DIR), raise_on_error=True)

    for path in [DEMO_VICTOR_REPO, DEMO_SRC_DIR]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from models import FLIP, VICTOR
    from data_loaders import DatasetIterator_FLIP, DatasetIterator_VICTOR

    from phase_b_model_v2 import PhaseBModelV2
    for obj in [FLIP, VICTOR, DatasetIterator_FLIP, DatasetIterator_VICTOR]:
        source = Path(inspect.getfile(obj)).resolve()
        assert source.is_relative_to(DEMO_VICTOR_REPO.resolve()), f'Unexpected source: {source}'

    assert Path(inspect.getfile(PhaseBModelV2)).resolve().is_relative_to(DEMO_SRC_DIR.resolve())

    DEMO_VLM_MODEL = 'Qwen/Qwen3-VL-4B-Instruct'
    DEMO_VLM_REVISION = cfg.QWEN_REVISION
    DEMO_HF_CACHE = DEMO_CACHE_DIR / 'huggingface' / 'hub'
    DEMO_HF_CACHE.mkdir(parents=True, exist_ok=True)
    DEMO_ALLOW_VLM_DOWNLOAD = True

    def demo_validate_vlm_snapshot(path):
        path = Path(path)
        assert path.name == DEMO_VLM_REVISION
        assert (path / 'config.json').is_file()
        index_path = path / 'model.safetensors.index.json'
        if index_path.is_file():
            index = demo_read_json(index_path)
            required_weights = set(index['weight_map'].values())
        else:
            required_weights = {'model.safetensors'}
        for filename in required_weights:
            weight_path = path / filename
            assert weight_path.is_file()
            assert weight_path.stat().st_size > 0
        AutoProcessor.from_pretrained(str(path), local_files_only=True)
        return len(required_weights)

    try:
        DEMO_VLM_SNAPSHOT = Path(snapshot_download(
            repo_id=DEMO_VLM_MODEL,
            revision=DEMO_VLM_REVISION,
            cache_dir=str(DEMO_HF_CACHE),
            local_files_only=True
        ))
        demo_vlm_weight_files = demo_validate_vlm_snapshot(DEMO_VLM_SNAPSHOT)
    except Exception as cache_error:
        print('[CACHE ISSUE]', str(cache_error))
        if not DEMO_ALLOW_VLM_DOWNLOAD:
            raise RuntimeError('Qwen3-VL 快取不完整，請先允許下載固定版本。') from cache_error
        print('[DOWNLOAD] Restoring frozen Qwen3-VL.')
        DEMO_VLM_SNAPSHOT = Path(snapshot_download(
            repo_id=DEMO_VLM_MODEL,
            revision=DEMO_VLM_REVISION,
            cache_dir=str(DEMO_HF_CACHE)
        ))
        demo_vlm_weight_files = demo_validate_vlm_snapshot(DEMO_VLM_SNAPSHOT)

    demo_environment_config = {
        'python': platform.python_version(),
        'gpu': torch.cuda.get_device_name(0),
        'cuda': torch.version.cuda,
        'victor_commit': DEMO_VICTOR_COMMIT,
        'clip_commit': DEMO_CLIP_COMMIT,
        'flip_run_id': DEMO_FLIP_RUN_ID,
        'feature_cache_key': DEMO_FEATURE_CACHE_KEY,
        'vlm_model': DEMO_VLM_MODEL,
        'vlm_revision': DEMO_VLM_REVISION,
        'vlm_snapshot': str(DEMO_VLM_SNAPSHOT),
        'packages': {name: demo_installed_version(name) for name in [
            'torch',
            'torchvision',
            'numpy',
            'pandas',
            'timm',
            'transformers',
            'accelerate',
            'sentence-transformers',
            'clip',
            'nltk',
        ]}
    }
    environment_path = DEMO_ENV_CACHE / 'runtime_environment.json'
    environment_path.write_text(json.dumps(demo_environment_config, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n========== Demo Environment ==========')
    print('Python:', platform.python_version())
    print('GPU:', torch.cuda.get_device_name(0))
    print('CUDA:', torch.version.cuda)
    print('VICTOR commit:', DEMO_VICTOR_COMMIT)
    print('CLIP commit:', DEMO_CLIP_COMMIT)
    print('Qwen revision:', DEMO_VLM_REVISION)
    print('Qwen weight files:', demo_vlm_weight_files)
    print('\n========== Package Versions ==========')
    display(pd.DataFrame([
        {'package': name, 'version': version} for name,
        version in demo_environment_config['packages'].items()
    ]))
    print('\n========== Persistent Cache ==========')
    print('Qwen snapshot:', DEMO_VLM_SNAPSHOT)
    print('Environment:', environment_path)

    assert torch.cuda.is_available()

    state.BASE = BASE
    state.DEMO_E2E_RUN_ID = DEMO_E2E_RUN_ID
    state.DEMO_ENV_CACHE = DEMO_ENV_CACHE
    state.DEMO_EXPLANATION_ID = DEMO_EXPLANATION_ID
    state.DEMO_EXT_RESULT_DIR = DEMO_EXT_RESULT_DIR
    state.DEMO_EXT_RUN_ID = DEMO_EXT_RUN_ID
    state.DEMO_FEATURE_CACHE_KEY = DEMO_FEATURE_CACHE_KEY
    state.DEMO_FLIP_CHECKPOINT = DEMO_FLIP_CHECKPOINT
    state.DEMO_FLIP_RUN_ID = DEMO_FLIP_RUN_ID
    state.DEMO_LOCAL_ROOT = DEMO_LOCAL_ROOT
    state.DEMO_MISFIT_CACHE_KEY = DEMO_MISFIT_CACHE_KEY
    state.DEMO_OUTPUT_DIR = DEMO_OUTPUT_DIR
    state.DEMO_ROOT = DEMO_ROOT
    state.DEMO_TEST_RUN_ID = DEMO_TEST_RUN_ID
    state.DatasetIterator_FLIP = DatasetIterator_FLIP
    state.FLIP = FLIP
    state.PL_MODEL = PL_MODEL
    state.PhaseBModelV2 = PhaseBModelV2
    state.demo_read_json = demo_read_json
    state.display = display
    state.training = training
    state.uploaded = uploaded
