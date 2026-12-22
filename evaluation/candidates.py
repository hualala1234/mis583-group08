"""建立驗證集候選。"""


def run(state):
    import config as cfg
    training = cfg.read_run("01_training")

    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import shutil
    from mis583_runtime import (
        DATA_DIR,
        FEATURE_DIR,
        PROJECT_ROOT,
        VICTOR_COMMIT,
        VICTOR_REPO_DIR,
    )
    from pathlib import Path
    from prepare_polyvore import fetch_features
    from data_loaders import DatasetIterator_VICTOR
    from collections import defaultdict
    from IPython.display import display
    from tqdm.auto import tqdm
    from models import VICTOR

    PL_MODEL = training["selected"]
    epochs = training['epochs']
    FLIP_RUN_ID = training["FLIP_RUN_ID"]
    FEATURE_CACHE_KEY = training["FEATURE_CACHE_KEY"]
    IMAGE_CACHE_KEY = training["IMAGE_CACHE_KEY"]
    SPLITS = ['train', 'valid', 'test']
    IMAGE_MODEL = 'vit_base_patch32_224'
    PRETRAINING_METHOD = 'FLIP'
    MAX_ITEMS = 19
    M = 2
    VF_DIM = 512
    TF_DIM = 512
    EMB_DIM = VF_DIM + TF_DIM
    flip_config = json.loads((PROJECT_ROOT / 'checkpoints' / 'flip' / FLIP_RUN_ID / 'config.json').read_text())
    MISFIT_CACHE_KEY = flip_config['data_version']
    MISFIT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'misfits' / MISFIT_CACHE_KEY
    MERGED_FEATURE_DIR = PROJECT_ROOT / 'features' / 'flip' / FEATURE_CACHE_KEY / 'merged'
    LOCAL_POLYVORE_DIR = (cfg.LOCAL_ROOT / f'data/polyvore_clean_{IMAGE_CACHE_KEY}')
    LOCAL_FEATURE_DIR = LOCAL_POLYVORE_DIR / 'features'
    LOCAL_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    VICTOR_DATA_PATH = str(LOCAL_POLYVORE_DIR) + '/'
    misfit_dfs = {split: pd.read_pickle(MISFIT_DIR / f'disjoint_gen{M}_{MAX_ITEMS}_{split}.pkl') for split in SPLITS}
    train_df = misfit_dfs['train']
    valid_df = misfit_dfs['valid']
    test_df = misfit_dfs['test']

    def file_sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    manifest = json.loads((MERGED_FEATURE_DIR / 'complete.json').read_text())
    assert manifest['feature_cache_key'] == FEATURE_CACHE_KEY
    assert manifest['flip_run_id'] == FLIP_RUN_ID
    for filename, record in manifest['files'].items():
        source = MERGED_FEATURE_DIR / filename
        destination = LOCAL_FEATURE_DIR / filename
        valid_local = destination.is_file() and destination.stat().st_size == record['size'] and (file_sha256(destination) == record['sha256'])
        if not valid_local:
            temp = destination.with_suffix(destination.suffix + '.tmp')
            shutil.copyfile(source, temp)
            assert file_sha256(temp) == record['sha256']
            temp.replace(destination)
            print('[RESTORE]', filename)
        else:
            print('[SKIP]', filename)

    vf_df, tf_df = fetch_features(
        data_path=VICTOR_DATA_PATH,
        choose_image_model=IMAGE_MODEL,
        pretraining_method=PRETRAINING_METHOD
    )
    assert vf_df.shape == (VF_DIM, 135299)
    assert tf_df.shape == (TF_DIM, 135299)
    assert vf_df.columns.equals(tf_df.columns)
    assert vf_df.columns.is_unique

    def build_victor_dataset(df):
        return DatasetIterator_VICTOR(
            input_data=df,
            data_path=VICTOR_DATA_PATH,
            vf_df=vf_df,
            tf_df=tf_df,
            vf_shape=VF_DIM,
            tf_shape=TF_DIM,
            limit_items=MAX_ITEMS,
            use_misfits=True,
            use_features=['images', 'texts'],
            fine_tune_vf=False
        )

    train_dataset = build_victor_dataset(train_df)
    valid_dataset = build_victor_dataset(valid_df)
    test_dataset = build_victor_dataset(test_df)
    x, (y_reg, y_mid), pad = train_dataset[0]
    assert x.shape == (MAX_ITEMS, EMB_DIM)
    assert y_mid.shape == (MAX_ITEMS,)
    assert np.all(x[:int(pad)] == 0)
    print('\n========== VICTOR Dataset ==========')
    print('Train samples:', len(train_dataset))
    print('Valid samples:', len(valid_dataset))
    print('Test samples :', len(test_dataset))
    print('\n========== Sample Shapes ==========')
    print('Input features:', x.shape)
    print('Compatibility target:', y_reg)
    print('MID targets:', y_mid.shape)
    print('Padding count:', pad)
    print('Valid items:', MAX_ITEMS - int(pad))

    # 資料與實驗設定
    REPAIR_OUTPUT_ROOT = Path(PROJECT_ROOT)
    MISFIT_KEY = training["MISFIT_CACHE_KEY"]
    FEATURE_KEY = training["FEATURE_CACHE_KEY"]
    REPAIR_SPLIT = 'valid'
    MAX_ITEMS_REPAIR = 19
    N_CANDIDATES = 20
    REPAIR_SEED = 0
    DATA_DIR = PROJECT_ROOT / 'data'
    PROCESSED_DIR = DATA_DIR / 'processed'
    MISFIT_PATH = PROCESSED_DIR / 'misfits' / MISFIT_KEY / 'disjoint_gen2_19_valid.pkl'
    PAIR_DIR = PROCESSED_DIR / 'phase_b' / MISFIT_KEY / 'pair_index_v1'
    PAIR_PATH = PAIR_DIR / 'valid_pairs.pkl'
    CATEGORY_PATH = PROCESSED_DIR / 'flip' / MISFIT_KEY / 'official_text_v1' / 'FLIP_disjoint_valid.pkl'
    SPLIT_IDS_PATH = DATA_DIR / 'manifests' / 'clean_split_item_ids.json'
    FEATURE_DIR = PROJECT_ROOT / 'features' / 'flip' / FEATURE_KEY / 'merged'
    FEATURE_IDS_PATH = FEATURE_DIR / 'vit_base_patch32_224_FLIP_item_ids'

    def repair_sha(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    pair_manifest_path = PAIR_DIR / 'manifest.json'
    feature_manifest_path = FEATURE_DIR / 'complete.json'
    source_paths = {
        'misfits': MISFIT_PATH,
        'pairs': PAIR_PATH,
        'pair_manifest': pair_manifest_path,
        'category': CATEGORY_PATH,
        'split_ids': SPLIT_IDS_PATH,
        'feature_ids': FEATURE_IDS_PATH,
        'feature_manifest': feature_manifest_path
    }
    for name, path in source_paths.items():
        assert path.is_file(), f'Missing {name}: {path}'

    source_hashes = {name: repair_sha(path) for name, path in source_paths.items()}
    pair_manifest = json.loads(pair_manifest_path.read_text())
    assert pair_manifest['misfit_cache_key'] == MISFIT_KEY
    assert pair_manifest['feature_cache_key'] == FEATURE_KEY
    assert pair_manifest['data_sha256']['valid'] == source_hashes['misfits']
    assert pair_manifest['pair_index_sha256']['valid'] == source_hashes['pairs']
    feature_manifest = json.loads(feature_manifest_path.read_text())
    assert feature_manifest['feature_cache_key'] == FEATURE_KEY
    assert feature_manifest['files'][FEATURE_IDS_PATH.name]['sha256'] == source_hashes['feature_ids']
    for suffix in ['vf.npy', 'tf.npy']:
        filename = f'vit_base_patch32_224_FLIP_{suffix}'
        path = FEATURE_DIR / filename
        assert path.is_file()
        assert path.stat().st_size == feature_manifest['files'][filename]['size']

    repair_df = pd.read_pickle(MISFIT_PATH).reset_index(drop=True)
    repair_pairs = pd.read_pickle(PAIR_PATH).sort_values('swapped_idx').reset_index(drop=True)
    category_df = pd.read_pickle(CATEGORY_PATH)
    split_id_map = json.loads(SPLIT_IDS_PATH.read_text())
    split_sets = {split: set(map(str, split_id_map[split])) for split in ['train', 'valid', 'test']}
    valid_ids = split_sets['valid']
    feature_ids_list = list(map(str, json.loads(FEATURE_IDS_PATH.read_text())))
    feature_ids_set = set(feature_ids_list)
    assert len(repair_df) == 11537
    assert len(repair_pairs) == 2366
    assert repair_pairs['swapped_idx'].is_unique
    assert repair_df['sample_id'].is_unique
    assert set(repair_pairs['swapped_idx']) == set(repair_df.index[repair_df['altered'].astype(bool) & repair_df['num_swaps'].eq(1)])
    assert len(feature_ids_list) == len(feature_ids_set) == feature_manifest['total_items']
    assert not valid_ids & (split_sets['train'] | split_sets['test'])
    assert valid_ids <= feature_ids_set
    assert category_df['item_id'].astype(str).is_unique
    assert set(category_df['item_id'].astype(str)) == valid_ids
    assert category_df['category_id'].notna().all()
    item_category = dict(zip(category_df['item_id'].astype(str), category_df['category_id'].astype(str)))
    category_name = dict(zip(category_df['category_id'].astype(str), category_df['category_name'].astype(str)))
    category_pools = defaultdict(list)
    for item_id in sorted(valid_ids):
        category = item_category[item_id]
        category_pools[category].append(item_id)

    repair_config = {
        'version': 'repair_candidates_v1',
        'split': REPAIR_SPLIT,
        'misfit_key': MISFIT_KEY,
        'feature_key': FEATURE_KEY,
        'max_items': MAX_ITEMS_REPAIR,
        'seed': REPAIR_SEED,
        'n_candidates': N_CANDIDATES,
        'sampling': 'true_original_plus_uniform_same_category_decoys_without_replacement',
        'exclude': 'all_items_in_swapped_outfit',
        'small_pool': 'use_all_available_and_report',
        'source_sha256': source_hashes,
        'numpy_version': np.__version__
    }
    REPAIR_CANDIDATE_RUN_ID = hashlib.sha256(json.dumps(repair_config, sort_keys=True).encode()).hexdigest()[:16]
    REPAIR_CANDIDATE_DIR = REPAIR_OUTPUT_ROOT / 'data' / 'candidates' / MISFIT_KEY / REPAIR_CANDIDATE_RUN_ID
    REPAIR_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    print('========== Candidate Configuration ==========')
    print('Validation items:', len(valid_ids))
    print('Categories:', len(category_pools))
    print('Single-swap pairs:', len(repair_pairs))
    print('Candidate size:', N_CANDIDATES)
    print('Run ID:', REPAIR_CANDIDATE_RUN_ID)
    print('Output:', REPAIR_CANDIDATE_DIR)

    def build_repair_candidates(swapped_items, padded_pos, query_id, target_id=None, *, split="valid", catalog=None):
        categories, pools, ids = catalog or (item_category, category_pools, valid_ids)
        current_item = swapped_items[padded_pos]
        category = categories[current_item]
        blocked = set(swapped_items)
        pool = [item_id for item_id in pools[category] if item_id not in blocked]
        if target_id is not None:
            assert target_id in pool, f'Original item not eligible: {query_id}'
            pool = [item_id for item_id in pool if item_id != target_id]
        seed = int.from_bytes(
            hashlib.sha256(f'{REPAIR_SEED}|{split}|{query_id}|{padded_pos}'.encode()).digest()[:8],
            'big'
        )
        rng = np.random.default_rng(seed)
        n = min(len(pool), N_CANDIDATES - int(target_id is not None))
        candidates = rng.choice(pool, size=n, replace=False).tolist() if n > 0 else []
        if target_id is not None:
            candidates.append(target_id)
        rng.shuffle(candidates)
        assert len(candidates) == len(set(candidates))
        assert not set(candidates) & blocked
        assert set(candidates) <= ids
        assert set(candidates) <= feature_ids_set
        assert all((categories[item] == category for item in candidates))
        return (candidates, len(pool))

    # 建立與驗證共同候選集合
    def atomic_text(path, text):
        temp_path = path.with_suffix(path.suffix + '.tmp')
        temp_path.write_text(text, encoding='utf-8')
        temp_path.replace(path)

    candidate_path = REPAIR_CANDIDATE_DIR / 'valid_candidates.pkl'
    manifest_path = REPAIR_CANDIDATE_DIR / 'manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        assert saved['config'] == repair_config
        assert candidate_path.is_file()
        assert repair_sha(candidate_path) == saved['candidate_sha256']
        repair_candidates = pd.read_pickle(candidate_path)
        print('[SKIP] Existing candidates loaded.')
    else:
        rows = []
        for pair in tqdm(
            repair_pairs.itertuples(index=False),
            total=len(repair_pairs),
            desc='Building Repair Candidates'
        ):
            parent = repair_df.iloc[int(pair.parent_idx)]
            swapped = repair_df.iloc[int(pair.swapped_idx)]
            assert str(parent['sample_id']) == str(pair.parent_sample_id)
            assert str(swapped['sample_id']) == str(pair.swapped_sample_id)
            assert str(swapped['parent_sample_id']) == str(pair.parent_sample_id)
            original_items = list(map(str, parent['outfit_items']))
            swapped_items = list(map(str, swapped['outfit_items']))
            pos = int(pair.padded_swap_idx)
            pad = int(swapped['PAD0_N'])
            original_item = str(pair.original_item_id)
            current_item = str(pair.replacement_item_id)
            assert len(original_items) == len(swapped_items) == MAX_ITEMS_REPAIR
            assert 0 <= pad <= pos < MAX_ITEMS_REPAIR
            assert int(parent['PAD0_N']) == pad == int(pair.pad)
            assert int(pair.swap_idx) == pos - pad
            assert all((x == '0' for x in swapped_items[:pad]))
            assert all((x in valid_ids for x in original_items[pad:] + swapped_items[pad:]))
            changed = [i for i in range(MAX_ITEMS_REPAIR) if original_items[i] != swapped_items[i]]
            assert changed == [pos]
            assert original_items[pos] == original_item
            assert swapped_items[pos] == current_item
            assert item_category[original_item] == item_category[current_item]
            assert np.flatnonzero(swapped['MID_target']).tolist() == [pos]
            candidates, available_decoys = build_repair_candidates(
                swapped_items=swapped_items,
                padded_pos=pos,
                query_id=str(pair.swapped_sample_id),
                target_id=original_item
            )
            category = item_category[current_item]
            rows.append({
                'split': REPAIR_SPLIT,
                'query_id': str(pair.swapped_sample_id),
                'parent_idx': int(pair.parent_idx),
                'swapped_idx': int(pair.swapped_idx),
                'parent_sample_id': str(pair.parent_sample_id),
                'swapped_sample_id': str(pair.swapped_sample_id),
                'n_items': int(pair.n_items),
                'pad': pad,
                'swap_idx': int(pair.swap_idx),
                'padded_swap_idx': pos,
                'original_item_id': original_item,
                'replacement_item_id': current_item,
                'category_id': category,
                'category_name': category_name[category],
                'query_items': swapped_items,
                'candidate_item_ids': candidates,
                'target_candidate_idx': candidates.index(original_item),
                'n_candidates': len(candidates),
                'available_decoys': available_decoys,
                'rank_evaluable': len(candidates) >= 2
            })
        repair_candidates = pd.DataFrame(rows)

    assert len(repair_candidates) == 2366
    assert repair_candidates['query_id'].is_unique
    for row in repair_candidates.itertuples(index=False):
        candidates = row.candidate_item_ids
        assert 1 <= row.n_candidates <= N_CANDIDATES
        assert len(candidates) == row.n_candidates
        assert row.n_candidates == min(N_CANDIDATES, row.available_decoys + 1)
        assert len(candidates) == len(set(candidates))
        assert candidates.count(row.original_item_id) == 1
        assert candidates[row.target_candidate_idx] == row.original_item_id
        assert not set(candidates) & set(row.query_items)
        assert all((item_category[item] == row.category_id for item in candidates))

    if not manifest_path.exists():
        temp_path = candidate_path.with_suffix('.pkl.tmp')
        repair_candidates.to_pickle(temp_path)
        temp_path.replace(candidate_path)
        atomic_text(REPAIR_CANDIDATE_DIR / 'valid_candidates.csv', repair_candidates.to_csv(index=False))
        atomic_text(
            manifest_path,
            json.dumps(
                {
                    'config': repair_config,
                    'run_id': REPAIR_CANDIDATE_RUN_ID,
                    'candidate_sha256': repair_sha(candidate_path),
                    'n_queries': len(repair_candidates)
                },
                indent=2,
                ensure_ascii=False
            )
        )

    summary = {
        'queries': len(repair_candidates),
        'total_candidates': int(repair_candidates['n_candidates'].sum()),
        'full_pool_queries': int(repair_candidates['n_candidates'].eq(N_CANDIDATES).sum()),
        'short_pool_queries': int(repair_candidates['n_candidates'].lt(N_CANDIDATES).sum()),
        'singleton_queries': int(repair_candidates['n_candidates'].eq(1).sum()),
        'mean_candidates': float(repair_candidates['n_candidates'].mean()),
        'unique_categories': int(repair_candidates['category_id'].nunique())
    }
    print('\n========== Candidate Statistics ==========')
    display(pd.Series(summary).to_frame('value'))
    print('\n========== Candidate Size Distribution ==========')
    display(repair_candidates['n_candidates'].value_counts().sort_index().to_frame('queries'))
    rankable = repair_candidates[repair_candidates['rank_evaluable']]
    sizes = rankable['n_candidates'].to_numpy(dtype=int)
    random_stats = {'n_evaluated': len(sizes)}
    for k in [1, 5, 10]:
        random_stats[f'random_R@{k}'] = float(np.mean(np.minimum(k, sizes) / sizes)) if len(sizes) > 0 else None

    random_stats['random_MRR'] = float(np.mean([np.sum(1 / np.arange(1, n + 1)) / n for n in sizes])) if len(sizes) > 0 else None
    print('\n========== Random Ranking Baseline ==========')
    display(pd.Series(random_stats).to_frame('value').round(6))
    print('\n========== Candidate Examples ==========')
    display(repair_candidates[[
        'query_id',
        'category_name',
        'replacement_item_id',
        'original_item_id',
        'n_candidates',
        'target_candidate_idx',
        'candidate_item_ids'
    ]].head(5))
    atomic_text(REPAIR_CANDIDATE_DIR / 'statistics.json', json.dumps({**summary, **random_stats}, indent=2))
    print('\nCandidate directory:', REPAIR_CANDIDATE_DIR)

    state.CATEGORY_PATH = CATEGORY_PATH
    state.MAX_ITEMS_REPAIR = MAX_ITEMS_REPAIR
    state.N_CANDIDATES = N_CANDIDATES
    state.PL_MODEL = PL_MODEL
    state.PROJECT_ROOT = PROJECT_ROOT
    state.REPAIR_CANDIDATE_DIR = REPAIR_CANDIDATE_DIR
    state.REPAIR_CANDIDATE_RUN_ID = REPAIR_CANDIDATE_RUN_ID
    state.REPAIR_OUTPUT_ROOT = REPAIR_OUTPUT_ROOT
    state.REPAIR_SEED = REPAIR_SEED
    state.VICTOR = VICTOR
    state.VICTOR_COMMIT = VICTOR_COMMIT
    state.VICTOR_REPO_DIR = VICTOR_REPO_DIR
    state.atomic_text = atomic_text
    state.build_repair_candidates = build_repair_candidates
    state.epochs = epochs
    state.repair_candidates = repair_candidates
    state.repair_sha = repair_sha
    state.split_sets = split_sets
    state.tf_df = tf_df
    state.training = training
    state.valid_dataset = valid_dataset
    state.vf_df = vf_df
