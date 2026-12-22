"""載入權重與商品目錄。"""


def run(state):
    from PIL import Image
    import config as cfg
    import clip
    import gc
    import hashlib
    from FLIP import img_models_params
    import json
    import numpy as np
    from functools import partial
    from unittest.mock import patch
    import pandas as pd
    import shutil
    import tarfile
    import torch
    from torchvision import transforms
    from FLIP import txt_models_params

    DEMO_E2E_RUN_ID = state.DEMO_E2E_RUN_ID
    DEMO_ENV_CACHE = state.DEMO_ENV_CACHE
    DEMO_EXPLANATION_ID = state.DEMO_EXPLANATION_ID
    DEMO_EXT_RESULT_DIR = state.DEMO_EXT_RESULT_DIR
    DEMO_EXT_RUN_ID = state.DEMO_EXT_RUN_ID
    DEMO_FEATURE_CACHE_KEY = state.DEMO_FEATURE_CACHE_KEY
    DEMO_FLIP_CHECKPOINT = state.DEMO_FLIP_CHECKPOINT
    DEMO_FLIP_RUN_ID = state.DEMO_FLIP_RUN_ID
    DEMO_LOCAL_ROOT = state.DEMO_LOCAL_ROOT
    DEMO_MISFIT_CACHE_KEY = state.DEMO_MISFIT_CACHE_KEY
    DEMO_OUTPUT_DIR = state.DEMO_OUTPUT_DIR
    DEMO_ROOT = state.DEMO_ROOT
    DEMO_TEST_RUN_ID = state.DEMO_TEST_RUN_ID
    FLIP = state.FLIP
    PL_MODEL = state.PL_MODEL
    PhaseBModelV2 = state.PhaseBModelV2
    demo_read_json = state.demo_read_json
    display = state.display
    training = state.training

    DEMO_DEVICE = torch.device('cuda')
    DEMO_LOCAL_DIR = DEMO_LOCAL_ROOT / 'application_demo'
    DEMO_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_LOCAL_DIR / 'images').mkdir(exist_ok=True)
    DEMO_IMAGE_CACHE_KEY = training["IMAGE_CACHE_KEY"]
    DEMO_CATALOG_SPLIT = 'test'
    assert DEMO_CATALOG_SPLIT in {'valid', 'test'}
    DEMO_EMB_DIM = 512

    def demo_sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    print('Device:', torch.cuda.get_device_name(0))
    print('Selected catalog:', DEMO_CATALOG_SPLIT)
    DEMO_E2E_RESULT_DIR = DEMO_ROOT / 'results' / 'single_stage' / DEMO_E2E_RUN_ID
    DEMO_FEATURE_ROOT = DEMO_ROOT / 'features' / 'flip' / DEMO_FEATURE_CACHE_KEY
    demo_e2e_config = demo_read_json(DEMO_E2E_RESULT_DIR / 'config.json')
    demo_ext_config = demo_read_json(DEMO_EXT_RESULT_DIR / 'config.json')
    demo_feature_config = demo_read_json(DEMO_FEATURE_ROOT / 'config.json')
    assert demo_ext_config['parent_run_id'] == DEMO_E2E_RUN_ID
    assert demo_feature_config['flip_run_id'] == DEMO_FLIP_RUN_ID
    assert demo_feature_config['emb_dim'] == 512
    assert demo_feature_config['normalized'] is False
    DEMO_MODEL_CONFIG = demo_e2e_config['model_config']
    DEMO_MAX_ITEMS = int(DEMO_MODEL_CONFIG['limit_items'])
    assert DEMO_MODEL_CONFIG['emb_dim'] == 1024
    demo_pl_params = demo_ext_config['selected_parameters'][str(training['trial'])]
    DEMO_PL_PARAMETER_ID = hashlib.sha256(json.dumps(demo_pl_params, sort_keys=True).encode()).hexdigest()[:16]
    DEMO_PL_CHECKPOINT = DEMO_ROOT / 'checkpoints' / 'single_stage' / DEMO_E2E_RUN_ID / 'optimized' / DEMO_EXT_RUN_ID / DEMO_PL_PARAMETER_ID / 'best.pt'
    assert DEMO_PL_CHECKPOINT.is_file()
    demo_threshold_config = demo_read_json(DEMO_EXT_RESULT_DIR / 'evaluation' / 'validation_thresholds.json')
    assert demo_threshold_config['selection_split'] == 'valid'
    demo_threshold_record = demo_threshold_config['thresholds'][f'{PL_MODEL}_best']
    assert int(demo_threshold_record['epoch']) == training['epochs'][PL_MODEL]
    DEMO_MID_THRESHOLD = float(demo_threshold_record['threshold'])
    assert 0 <= DEMO_MID_THRESHOLD <= 1
    DEMO_RANKING_WEIGHTS = cfg.REPAIR_WEIGHTS
    print('MID threshold:', DEMO_MID_THRESHOLD)


    gc.collect()
    torch.cuda.empty_cache()

    def load_demo_pl_model():
        checkpoint = torch.load(DEMO_PL_CHECKPOINT, map_location='cpu', weights_only=False)
        config = checkpoint['config']
        assert config['hpo_run_id'] == DEMO_EXT_RUN_ID
        assert config['parent_run_id'] == DEMO_E2E_RUN_ID
        assert config['params'] == demo_pl_params
        assert config['parameter_id'] == DEMO_PL_PARAMETER_ID
        assert int(checkpoint['epoch_number']) == training['epochs'][PL_MODEL]
        model = PhaseBModelV2(model_config=DEMO_MODEL_CONFIG, device=DEMO_DEVICE, use_relation=True)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model = model.to(DEMO_DEVICE)
        model.eval()
        model.requires_grad_(False)
        return model

    demo_pl_model = load_demo_pl_model()
    assert DEMO_FLIP_CHECKPOINT.is_file()
    assert demo_sha256(DEMO_FLIP_CHECKPOINT) == demo_feature_config['checkpoint_sha256']
    DEMO_IMAGE_MODEL = demo_feature_config['image_model']
    DEMO_TEXT_MODEL = demo_feature_config['text_model']
    DEMO_CLIP_CACHE = DEMO_ROOT / 'cache' / 'clip'
    DEMO_CLIP_CACHE.mkdir(parents=True, exist_ok=True)
    demo_image_transform = transforms.Compose([
        transforms.Resize(img_models_params[DEMO_IMAGE_MODEL]['img_shape']),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    def load_demo_flip_model():
        cached_clip_load = partial(clip.load, download_root=str(DEMO_CLIP_CACHE))
        with patch.object(clip, 'load', cached_clip_load):
            model = FLIP(
                img_models_params=img_models_params,
                txt_models_params=txt_models_params,
                emb_dim=DEMO_EMB_DIM,
                device=DEMO_DEVICE,
                choose_image_encoder=DEMO_IMAGE_MODEL,
                choose_text_encoder=DEMO_TEXT_MODEL,
                extract_features=True
            )
        checkpoint = torch.load(DEMO_FLIP_CHECKPOINT, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model = model.to(DEMO_DEVICE)
        model.eval()
        model.requires_grad_(False)
        model.text_encoder.__self__.eval()
        model.text_encoder.__self__.requires_grad_(False)
        return model

    demo_flip_model = load_demo_flip_model()
    DEMO_CATALOG_PATH = DEMO_ROOT / 'data' / 'processed' / 'flip' / DEMO_MISFIT_CACHE_KEY / 'official_text_v1' / f'FLIP_disjoint_{DEMO_CATALOG_SPLIT}.pkl'
    assert DEMO_CATALOG_PATH.is_file(), f'Catalog not found: {DEMO_CATALOG_PATH}'
    assert demo_sha256(DEMO_CATALOG_PATH) == demo_feature_config['data_sha256'][DEMO_CATALOG_SPLIT]
    demo_catalog = pd.read_pickle(DEMO_CATALOG_PATH).copy()
    demo_catalog['item_id'] = demo_catalog['item_id'].astype(str)
    assert demo_catalog['item_id'].is_unique
    assert {'item_id', 'category_id', 'category_name', 'text'}.issubset(demo_catalog.columns)
    demo_split_ids = demo_read_json(DEMO_ROOT / 'data' / 'manifests' / 'clean_split_item_ids.json')
    demo_valid_ids = set(map(str, demo_split_ids['valid']))
    demo_test_ids = set(map(str, demo_split_ids['test']))
    demo_selected_split_ids = set(map(str, demo_split_ids[DEMO_CATALOG_SPLIT]))
    assert set(demo_catalog['item_id']) == demo_selected_split_ids, f'Catalog item IDs do not match the {DEMO_CATALOG_SPLIT} manifest.'
    for other_split, item_ids in demo_split_ids.items():
        if other_split == DEMO_CATALOG_SPLIT:
            continue
        if other_split not in {'train', 'valid', 'test'}:
            continue
        other_ids = set(map(str, item_ids))
        assert not demo_selected_split_ids & other_ids, f'Cross-split item leakage: {DEMO_CATALOG_SPLIT} vs {other_split}'

    assert not demo_valid_ids & demo_test_ids
    demo_catalog = demo_catalog.sort_values('item_id').reset_index(drop=True)
    demo_catalog_lookup = demo_catalog.set_index('item_id').to_dict(orient='index')
    demo_categories = sorted(demo_catalog['category_name'].dropna().astype(str).unique().tolist())
    print('Catalog items:', len(demo_catalog))
    print('Catalog categories:', len(demo_categories))
    DEMO_MERGED_DIR = DEMO_FEATURE_ROOT / 'merged'
    DEMO_FEATURE_PREFIX = f'{DEMO_IMAGE_MODEL}_FLIP'
    demo_feature_manifest = demo_read_json(DEMO_MERGED_DIR / 'complete.json')
    assert demo_feature_manifest['feature_cache_key'] == DEMO_FEATURE_CACHE_KEY
    demo_feature_names = [
        f'{DEMO_FEATURE_PREFIX}_vf.npy',
        f'{DEMO_FEATURE_PREFIX}_tf.npy',
        f'{DEMO_FEATURE_PREFIX}_item_ids'
    ]
    for filename in demo_feature_names:
        path = DEMO_MERGED_DIR / filename
        record = demo_feature_manifest['files'][filename]
        assert path.is_file()
        assert path.stat().st_size == record['size']
        if filename.endswith('_item_ids'):
            assert demo_sha256(path) == record['sha256']

    demo_all_feature_ids = list(map(str, demo_read_json(DEMO_MERGED_DIR / f'{DEMO_FEATURE_PREFIX}_item_ids')))
    assert len(demo_all_feature_ids) == len(set(demo_all_feature_ids))
    demo_feature_index = {item_id: i for i, item_id in enumerate(demo_all_feature_ids)}
    demo_vf_memmap = np.load(DEMO_MERGED_DIR / f'{DEMO_FEATURE_PREFIX}_vf.npy', mmap_mode='r')
    demo_tf_memmap = np.load(DEMO_MERGED_DIR / f'{DEMO_FEATURE_PREFIX}_tf.npy', mmap_mode='r')
    assert demo_vf_memmap.shape == demo_tf_memmap.shape == (len(demo_all_feature_ids), 512)
    assert set(demo_catalog['item_id']).issubset(demo_feature_index)
    demo_catalog_rows = np.asarray([demo_feature_index[item_id] for item_id in demo_catalog['item_id']])
    demo_catalog_vf = np.asarray(demo_vf_memmap[demo_catalog_rows], dtype=np.float32)
    demo_catalog_tf = np.asarray(demo_tf_memmap[demo_catalog_rows], dtype=np.float32)
    demo_catalog_features = np.concatenate([demo_catalog_vf, demo_catalog_tf], axis=1)
    assert demo_catalog_features.shape == (len(demo_catalog), 1024)
    assert np.isfinite(demo_catalog_features).all()
    demo_catalog_feature_lookup = {
        item_id: demo_catalog_features[i] for i,
        item_id in enumerate(demo_catalog['item_id'])
    }

    def demo_l2_normalize(features):
        features = np.asarray(features, dtype=np.float32)
        norms = np.linalg.norm(features, axis=-1, keepdims=True)
        return features / np.maximum(norms, 1e-12)

    demo_catalog_vf_normalized = demo_l2_normalize(demo_catalog_vf)
    demo_catalog_tf_normalized = demo_l2_normalize(demo_catalog_tf)
    demo_category_indices = {category: np.flatnonzero(demo_catalog['category_name'].astype(str).eq(category).to_numpy()) for category in demo_categories}
    DEMO_IMAGE_SHARD_DIR = DEMO_ROOT / 'cache' / 'image_shards' / DEMO_IMAGE_CACHE_KEY / DEMO_CATALOG_SPLIT
    assert DEMO_IMAGE_SHARD_DIR.is_dir(), f'Image shard directory not found: {DEMO_IMAGE_SHARD_DIR}'
    demo_image_shards = demo_read_json(DEMO_IMAGE_SHARD_DIR / 'complete.json')
    for record in demo_image_shards:
        shard = DEMO_IMAGE_SHARD_DIR / record['name']
        assert shard.is_file()
        assert shard.stat().st_size == record['size']

    DEMO_ORIGINAL_IMAGE_DIR = (cfg.LOCAL_ROOT / f'data/polyvore_clean_{DEMO_IMAGE_CACHE_KEY}/images')
    DEMO_PERSISTENT_IMAGE_DIR = DEMO_ENV_CACHE / 'catalog_images'
    DEMO_PERSISTENT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    demo_image_shard_lookup = {}

    def get_demo_catalog_image(item_id):
        item_id = str(item_id)
        assert item_id in demo_catalog_lookup
        filename = f'{item_id}.jpg'
        output_path = DEMO_LOCAL_DIR / 'images' / filename
        persistent_path = DEMO_PERSISTENT_IMAGE_DIR / filename
        original_path = DEMO_ORIGINAL_IMAGE_DIR / filename
        if output_path.is_file():
            return output_path
        if persistent_path.is_file():
            shutil.copy2(persistent_path, output_path)
            return output_path
        if original_path.is_file():
            shutil.copy2(original_path, output_path)
            shutil.copy2(output_path, persistent_path)
            return output_path
        if item_id in demo_image_shard_lookup:
            candidate_shards = [demo_image_shard_lookup[item_id]]
        else:
            candidate_shards = [DEMO_IMAGE_SHARD_DIR / record['name'] for record in demo_image_shards]
        for tar_path in candidate_shards:
            with tarfile.open(tar_path, 'r') as tar:
                try:
                    member = tar.getmember(filename)
                except KeyError:
                    continue
                with tar.extractfile(member) as source:
                    output_path.write_bytes(source.read())
                with Image.open(output_path) as image:
                    image.verify()
                demo_image_shard_lookup[item_id] = tar_path
                shutil.copy2(output_path, persistent_path)
                return output_path
        raise FileNotFoundError(f'Missing catalog image: {item_id}')

    print('Image source split:', DEMO_CATALOG_SPLIT)

    def demo_cosine_similarity(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


    demo_config = {
        'version': 'application_demo_v1',
        'flip_run_id': DEMO_FLIP_RUN_ID,
        'feature_cache_key': DEMO_FEATURE_CACHE_KEY,
        'misfit_cache_key': DEMO_MISFIT_CACHE_KEY,
        'image_cache_key': DEMO_IMAGE_CACHE_KEY,
        'parent_run_id': DEMO_E2E_RUN_ID,
        'extension_run_id': DEMO_EXT_RUN_ID,
        'model': PL_MODEL,
        'repair_method': 'PL-CMR',
        'checkpoint_epoch': training['epochs'][PL_MODEL],
        'checkpoint_sha256': demo_sha256(DEMO_PL_CHECKPOINT),
        'mid_threshold': DEMO_MID_THRESHOLD,
        'ranking_weights': DEMO_RANKING_WEIGHTS,
        'max_items': DEMO_MAX_ITEMS,
        'feature_dim': 1024,
        'catalog_split': DEMO_CATALOG_SPLIT,
        'catalog_items': len(demo_catalog),
        'catalog_sha256': demo_sha256(DEMO_CATALOG_PATH),
        'explanation_run_id': DEMO_EXPLANATION_ID,
        'reference_test_run_id': DEMO_TEST_RUN_ID,
        'uses_test_catalog': DEMO_CATALOG_SPLIT == 'test',
        'training_performed': False
    }
    DEMO_RUN_ID = hashlib.sha256(json.dumps(demo_config, sort_keys=True).encode()).hexdigest()[:16]
    figure_numbers = iter(range(1, 100))
    DEMO_RUN_DIR = DEMO_OUTPUT_DIR / DEMO_RUN_ID
    DEMO_RUN_DIR.mkdir(parents=True, exist_ok=True)
    demo_config_path = DEMO_RUN_DIR / 'config.json'
    if demo_config_path.exists():
        assert demo_read_json(demo_config_path) == demo_config
    else:
        demo_config_path.write_text(json.dumps(demo_config, indent=2, ensure_ascii=False), encoding='utf-8')
        print('[SAVED] Application config.')

    print('\n========== Frozen Models ==========')
    display(pd.DataFrame([
        {'component': 'Feature Extraction', 'model': 'FLIP', 'status': 'loaded'},
        {'component': 'Outfit Diagnosis', 'model': PL_MODEL, 'status': 'loaded'},
        {'component': 'Repair Ranking', 'model': 'PL-CMR', 'status': 'configured'},
        {'component': 'Explanation', 'model': 'V8.3 / Qwen3-VL', 'status': 'cached'}
    ]))
    print('\n========== Candidate Catalog ==========')
    display(pd.DataFrame([{
        'catalog_split': DEMO_CATALOG_SPLIT,
        'catalog_items': len(demo_catalog),
        'categories': len(demo_categories),
        'feature_dimension': 1024,
        'max_outfit_items': DEMO_MAX_ITEMS
    }]))

    print('\n========== Application Runtime Summary ==========')
    print('Demo Run ID:', DEMO_RUN_ID)
    print(f'Diagnosis model: {PL_MODEL}')
    print('Repair method: PL-CMR')
    print('Explanation version: V8.3')
    print('MID threshold:', DEMO_MID_THRESHOLD)
    print('Catalog split:', DEMO_CATALOG_SPLIT)
    print('Catalog items:', len(demo_catalog))
    print('Catalog categories:', len(demo_categories))
    print('Catalog feature shape:', demo_catalog_features.shape)
    print('GPU allocated memory (GB):', round(torch.cuda.memory_allocated() / 1024 ** 3, 3))
    print('\nOutput:', DEMO_RUN_DIR)

    state.DEMO_DEVICE = DEMO_DEVICE
    state.DEMO_LOCAL_DIR = DEMO_LOCAL_DIR
    state.DEMO_MAX_ITEMS = DEMO_MAX_ITEMS
    state.DEMO_MID_THRESHOLD = DEMO_MID_THRESHOLD
    state.DEMO_RANKING_WEIGHTS = DEMO_RANKING_WEIGHTS
    state.DEMO_RUN_DIR = DEMO_RUN_DIR
    state.DEMO_RUN_ID = DEMO_RUN_ID
    state.DEMO_TEXT_MODEL = DEMO_TEXT_MODEL
    state.demo_catalog = demo_catalog
    state.demo_catalog_feature_lookup = demo_catalog_feature_lookup
    state.demo_catalog_features = demo_catalog_features
    state.demo_catalog_lookup = demo_catalog_lookup
    state.demo_catalog_tf_normalized = demo_catalog_tf_normalized
    state.demo_catalog_vf_normalized = demo_catalog_vf_normalized
    state.demo_categories = demo_categories
    state.demo_category_indices = demo_category_indices
    state.demo_cosine_similarity = demo_cosine_similarity
    state.demo_feature_index = demo_feature_index
    state.demo_flip_model = demo_flip_model
    state.demo_image_transform = demo_image_transform
    state.demo_l2_normalize = demo_l2_normalize
    state.demo_pl_model = demo_pl_model
    state.figure_numbers = figure_numbers
    state.get_demo_catalog_image = get_demo_catalog_image
