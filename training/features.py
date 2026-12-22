"""擷取與合併特徵。"""


def run(state):
    import config as cfg
    import gc
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import shutil
    import torch
    from mis583_runtime import (
        DatasetIterator_FLIP,
        FLIP,
        FLIP_FEATURE_DIR,
        PROJECT_ROOT,
        clip,
        timm,
        torchvision,
    )
    from FLIP import img_models_params, txt_models_params
    from IPython.display import display
    from functools import partial
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from unittest.mock import patch

    CLIP_CACHE_DIR = state.CLIP_CACHE_DIR
    DEVICE = state.DEVICE

    EMB_DIM = state.EMB_DIM
    EXTRACT_BATCH_SIZE = state.EXTRACT_BATCH_SIZE
    EXTRACT_WORKERS = state.EXTRACT_WORKERS

    FLIP_BEST_PATH = state.FLIP_BEST_PATH
    FLIP_DATA_DIR = state.FLIP_DATA_DIR

    FLIP_RUN_ID = state.FLIP_RUN_ID
    IMAGE_CACHE_KEY = state.IMAGE_CACHE_KEY
    IMAGE_MODEL = state.IMAGE_MODEL

    SHARD_SIZE = state.SHARD_SIZE
    SPLITS = state.SPLITS
    TEXT_MODEL = state.TEXT_MODEL
    VICTOR_DATA_PATH = state.VICTOR_DATA_PATH
    atomic_write = state.atomic_write

    flip_dfs = state.flip_dfs
    flip_transform = state.flip_transform

    # FLIP 特徵擷取
    def file_sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    feature_config = {
        'flip_run_id': FLIP_RUN_ID,
        'checkpoint_sha256': file_sha256(FLIP_BEST_PATH),
        'image_model': IMAGE_MODEL,
        'text_model': TEXT_MODEL,
        'emb_dim': EMB_DIM,
        'shard_size': SHARD_SIZE,
        'batch_size': EXTRACT_BATCH_SIZE,
        'normalized': False,
        'torch': str(torch.__version__),
        'timm': timm.__version__,
        'torchvision': torchvision.__version__,
        'data_sha256': {split: file_sha256(FLIP_DATA_DIR / f'FLIP_disjoint_{split}.pkl') for split in SPLITS}
    }
    FEATURE_CACHE_KEY = hashlib.sha256(json.dumps(feature_config, sort_keys=True).encode()).hexdigest()[:16]
    FEATURE_SHARD_DIR = FLIP_FEATURE_DIR / FEATURE_CACHE_KEY / 'shards'
    FEATURE_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(FEATURE_SHARD_DIR.parent / 'config.json', json.dumps(feature_config, indent=4))
    print('Feature Cache Key:', FEATURE_CACHE_KEY)
    print('Feature directory:', FEATURE_SHARD_DIR)

    def load_flip_for_extraction():
        cached_clip_load = partial(clip.load, download_root=str(CLIP_CACHE_DIR))
        with patch.object(clip, 'load', cached_clip_load):
            model = FLIP(
                img_models_params=img_models_params,
                txt_models_params=txt_models_params,
                emb_dim=EMB_DIM,
                device=DEVICE,
                choose_image_encoder=IMAGE_MODEL,
                choose_text_encoder=TEXT_MODEL,
                extract_features=True
            )
        checkpoint = torch.load(FLIP_BEST_PATH, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model = model.to(DEVICE)
        model.eval()
        model.requires_grad_(False)
        model.text_encoder.__self__.eval()
        print('Loaded best epoch:', checkpoint['epoch'] + 1)
        print('Validation Loss:', checkpoint['val_loss'])
        del checkpoint
        return model

    def valid_feature_shard(path, expected_ids):
        if not path.is_file():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                ids = data['item_ids']
                vf = data['vf']
                tf = data['tf']
                expected_shape = (len(expected_ids), EMB_DIM)
                return np.array_equal(ids, expected_ids) and vf.shape == expected_shape and (tf.shape == expected_shape) and (vf.dtype == np.float32) and (tf.dtype == np.float32) and np.isfinite(vf).all() and np.isfinite(tf).all()
        except Exception:
            return False

    model = None
    feature_statistics = []
    for split in SPLITS:
        print(f'\n========== {split.upper()} ==========')
        df = flip_dfs[split].reset_index(drop=True)
        split_dir = FEATURE_SHARD_DIR / split
        split_dir.mkdir(exist_ok=True)
        saved_shards = 0
        skipped_shards = 0
        for start in tqdm(range(0, len(df), SHARD_SIZE), desc=f'Extract {split}'):
            end = min(start + SHARD_SIZE, len(df))
            shard_idx = start // SHARD_SIZE
            shard_path = split_dir / f'shard_{shard_idx:05d}.npz'
            shard_df = df.iloc[start:end].reset_index(drop=True)
            expected_ids = shard_df['item_id'].astype(str).to_numpy(dtype=str)
            if valid_feature_shard(shard_path, expected_ids):
                skipped_shards += 1
                continue
            if model is None:
                model = load_flip_for_extraction()
            dataset = DatasetIterator_FLIP(
                input_data=shard_df,
                data_path=VICTOR_DATA_PATH,
                transform=flip_transform,
                tokenizer=clip.tokenize,
                choose_text_model=TEXT_MODEL,
                return_ids=True
            )
            loader = DataLoader(
                dataset,
                batch_size=EXTRACT_BATCH_SIZE,
                shuffle=False,
                num_workers=EXTRACT_WORKERS,
                pin_memory=True
            )
            all_vf = []
            all_tf = []
            all_ids = []
            with torch.no_grad():
                for images, texts, item_ids in loader:
                    images = images.to(DEVICE, non_blocking=True)
                    texts = texts.to(DEVICE, non_blocking=True)
                    vf, tf = model(images, texts)
                    all_vf.append(vf.cpu().numpy().astype(np.float32))
                    all_tf.append(tf.cpu().numpy().astype(np.float32))
                    all_ids.extend(item_ids)
            vf = np.concatenate(all_vf, axis=0)
            tf = np.concatenate(all_tf, axis=0)
            ids = np.asarray(all_ids, dtype=str)
            assert np.array_equal(ids, expected_ids)
            assert vf.shape == (len(ids), EMB_DIM)
            assert tf.shape == (len(ids), EMB_DIM)
            assert np.isfinite(vf).all()
            assert np.isfinite(tf).all()
            temp_path = shard_path.with_suffix('.npz.tmp')
            with open(temp_path, 'wb') as f:
                np.savez(f, item_ids=ids, vf=vf, tf=tf)
            temp_path.replace(shard_path)
            saved_shards += 1
        feature_statistics.append({
            'split': split,
            'items': len(df),
            'visual_dim': EMB_DIM,
            'text_dim': EMB_DIM,
            'saved_shards': saved_shards,
            'skipped_shards': skipped_shards,
            'total_shards': saved_shards + skipped_shards
        })

    del model
    gc.collect()
    torch.cuda.empty_cache()
    feature_statistics_df = pd.DataFrame(feature_statistics)
    display(feature_statistics_df)
    feature_statistics_df.to_csv(FEATURE_SHARD_DIR.parent / 'feature_statistics.csv', index=False)
    print('Feature Cache Key:', FEATURE_CACHE_KEY)
    print('Feature directory:', FEATURE_SHARD_DIR)

    SPLITS = ['train', 'valid', 'test']
    IMAGE_MODEL = 'vit_base_patch32_224'
    EMB_DIM = 512
    PREFIX = f'{IMAGE_MODEL}_FLIP'
    FEATURE_ROOT = PROJECT_ROOT / 'features' / 'flip' / FEATURE_CACHE_KEY
    FEATURE_SHARD_DIR = FEATURE_ROOT / 'shards'
    MERGED_FEATURE_DIR = FEATURE_ROOT / 'merged'
    LOCAL_POLYVORE_DIR = (cfg.LOCAL_ROOT / f'data/polyvore_clean_{IMAGE_CACHE_KEY}')

    # 整合 FLIP Features
    LOCAL_FEATURE_DIR = LOCAL_POLYVORE_DIR / 'features'
    VICTOR_DATA_PATH = str(LOCAL_POLYVORE_DIR) + '/'
    for directory in [MERGED_FEATURE_DIR, LOCAL_FEATURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    flip_config = json.loads((PROJECT_ROOT / 'checkpoints' / 'flip' / FLIP_RUN_ID / 'config.json').read_text())
    feature_config = json.loads((FEATURE_ROOT / 'config.json').read_text())
    MISFIT_CACHE_KEY = flip_config['data_version']
    SHARD_SIZE = feature_config['shard_size']
    assert feature_config['flip_run_id'] == FLIP_RUN_ID
    assert feature_config['emb_dim'] == EMB_DIM
    assert feature_config['normalized'] is False
    FLIP_DATA_DIR = PROJECT_ROOT / 'data' / 'processed' / 'flip' / MISFIT_CACHE_KEY / 'official_text_v1'
    expected_ids = {split: pd.read_pickle(FLIP_DATA_DIR / f'FLIP_disjoint_{split}.pkl')['item_id'].astype(str).tolist() for split in SPLITS}
    all_ids = [item_id for split in SPLITS for item_id in expected_ids[split]]
    TOTAL_ITEMS = len(all_ids)
    assert len(set(all_ids)) == TOTAL_ITEMS
    filenames = [f'{PREFIX}_vf.npy', f'{PREFIX}_tf.npy', f'{PREFIX}_item_ids']
    complete_path = MERGED_FEATURE_DIR / 'complete.json'

    def atomic_copy(source, destination):
        temp = destination.with_suffix(destination.suffix + '.tmp')
        shutil.copyfile(source, temp)
        temp.replace(destination)

    def valid_file(path, record):
        return path.is_file() and path.stat().st_size == record['size'] and (file_sha256(path) == record['sha256'])

    completed = False
    if complete_path.exists():
        manifest = json.loads(complete_path.read_text())
        completed = manifest['feature_cache_key'] == FEATURE_CACHE_KEY and manifest['total_items'] == TOTAL_ITEMS and all((valid_file(
            MERGED_FEATURE_DIR / name,
            manifest['files'][name]
        ) for name in filenames))

    if not completed:
        print('[START] Merging feature shards.')
        vf = np.lib.format.open_memmap(
            LOCAL_FEATURE_DIR / filenames[0],
            mode='w+',
            dtype=np.float32,
            shape=(TOTAL_ITEMS, EMB_DIM)
        )
        tf = np.lib.format.open_memmap(
            LOCAL_FEATURE_DIR / filenames[1],
            mode='w+',
            dtype=np.float32,
            shape=(TOTAL_ITEMS, EMB_DIM)
        )
        offset = 0
        for split in SPLITS:
            ids = expected_ids[split]
            for start in tqdm(range(0, len(ids), SHARD_SIZE), desc=f'Merge {split}'):
                shard_idx = start // SHARD_SIZE
                shard_path = FEATURE_SHARD_DIR / split / f'shard_{shard_idx:05d}.npz'
                expected = ids[start:start + SHARD_SIZE]
                with np.load(shard_path, allow_pickle=False) as data:
                    shard_ids = data['item_ids'].astype(str).tolist()
                    shard_vf = data['vf']
                    shard_tf = data['tf']
                    assert shard_ids == expected
                    assert shard_vf.shape == (len(expected), EMB_DIM)
                    assert shard_tf.shape == (len(expected), EMB_DIM)
                    assert np.isfinite(shard_vf).all()
                    assert np.isfinite(shard_tf).all()
                    end = offset + len(shard_ids)
                    vf[offset:end] = shard_vf
                    tf[offset:end] = shard_tf
                    offset = end
        assert offset == TOTAL_ITEMS
        vf.flush()
        tf.flush()
        del vf, tf
        with open(LOCAL_FEATURE_DIR / filenames[2], 'w') as f:
            json.dump(all_ids, f)
        manifest = {
            'feature_cache_key': FEATURE_CACHE_KEY,
            'flip_run_id': FLIP_RUN_ID,
            'total_items': TOTAL_ITEMS,
            'embedding_dim': EMB_DIM,
            'files': {}
        }
        for name in filenames:
            source = LOCAL_FEATURE_DIR / name
            destination = MERGED_FEATURE_DIR / name
            atomic_copy(source, destination)
            manifest['files'][name] = {'size': destination.stat().st_size, 'sha256': file_sha256(destination)}
        temp = complete_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(manifest, indent=4))
        temp.replace(complete_path)
        print('[SAVED] Merged features saved to disk.')
    else:
        print('[SKIP] Merged features already exist.')

    for name in filenames:
        source = MERGED_FEATURE_DIR / name
        destination = LOCAL_FEATURE_DIR / name
        if not valid_file(destination, manifest['files'][name]):
            atomic_copy(source, destination)
            print('[RESTORE]', name)

    vf = np.load(LOCAL_FEATURE_DIR / filenames[0], mmap_mode='r')
    tf = np.load(LOCAL_FEATURE_DIR / filenames[1], mmap_mode='r')
    saved_ids = json.loads((LOCAL_FEATURE_DIR / filenames[2]).read_text())
    assert vf.shape == (TOTAL_ITEMS, EMB_DIM)
    assert tf.shape == (TOTAL_ITEMS, EMB_DIM)
    assert saved_ids == all_ids
    print('\n========== FLIP Feature Bank ==========')
    print('Total items     :', len(saved_ids))
    print('Visual features :', vf.shape)
    print('Text features   :', tf.shape)
    print('Multimodal dim  :', EMB_DIM * 2)
    print('Visual dtype    :', vf.dtype)
    print('Text dtype      :', tf.dtype)
    print('\nPermanent path:', MERGED_FEATURE_DIR)
    print('VICTOR data path:', VICTOR_DATA_PATH)
    del vf, tf

    state.FEATURE_CACHE_KEY = FEATURE_CACHE_KEY
    state.file_sha256 = file_sha256
