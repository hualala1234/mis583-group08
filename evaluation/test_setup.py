"""固定測試設定。"""


def run(state):
    from pathlib import Path
    from IPython.display import display
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import torch

    EXPLAIN_RUN_ID = state.EXPLAIN_RUN_ID
    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    RANKING_RUN_ID = state.RANKING_RUN_ID
    epochs = state.epochs
    training = state.training

    TEST_PROJECT_ROOT = PROJECT_ROOT

    # Frozen Test Configuration

    assert TEST_PROJECT_ROOT.is_dir()
    print('Project root:', TEST_PROJECT_ROOT)
    TEST_E2E_RUN_ID = training["E2E_RUN_ID"]
    TEST_EXT_RUN_ID = training["EXT_RUN_ID"]
    TEST_MISFIT_KEY = training["MISFIT_CACHE_KEY"]
    TEST_FEATURE_KEY = training["FEATURE_CACHE_KEY"]
    TEST_MODELS = ['M0-E2E', PL_MODEL]
    TEST_MAX_ITEMS = 19
    TEST_EMBEDDING_DIM = 1024
    TEST_PARENT_RESULT = TEST_PROJECT_ROOT / 'results' / 'single_stage' / TEST_E2E_RUN_ID
    TEST_EXT_RESULT = TEST_PARENT_RESULT / 'optimized' / TEST_EXT_RUN_ID
    TEST_PARENT_CKPT = TEST_PROJECT_ROOT / 'checkpoints' / 'single_stage' / TEST_E2E_RUN_ID
    TEST_EXT_CKPT = TEST_PARENT_CKPT / 'optimized' / TEST_EXT_RUN_ID
    TEST_EVAL_SOURCE = TEST_EXT_RESULT / 'evaluation'

    def test_read_json(path):
        path = Path(path)
        assert path.is_file(), f'Missing file: {path}'
        return json.loads(path.read_text(encoding='utf-8'))

    def test_sha256(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()

    def test_save_json(path, obj):
        path = Path(path)
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(path)

    test_parent_config = test_read_json(TEST_PARENT_RESULT / 'config.json')
    test_ext_config = test_read_json(TEST_EXT_RESULT / 'config.json')
    test_selected_config = test_read_json(TEST_EVAL_SOURCE / 'selected_model_config.json')
    assert test_ext_config['parent_run_id'] == TEST_E2E_RUN_ID
    assert test_selected_config['selected_model'] == PL_MODEL
    assert test_selected_config['selected_trial'] == training['trial']
    assert test_selected_config['selected_epoch'] == epochs[PL_MODEL]
    assert test_selected_config['selection_split'] == 'valid'
    assert test_selected_config['threshold']['selection_split'] == 'valid'
    assert test_parent_config['feature_cache_key'] == TEST_FEATURE_KEY
    assert test_parent_config['misfit_cache_key'] == TEST_MISFIT_KEY
    TEST_MODEL_CONFIG = test_parent_config['model_config']
    assert TEST_MODEL_CONFIG == test_selected_config['model_config']
    TEST_PL_PARAMS = test_ext_config['selected_parameters'][str(training['trial'])]
    TEST_PL_PARAMETER_ID = hashlib.sha256(json.dumps(TEST_PL_PARAMS, sort_keys=True).encode()).hexdigest()[:16]
    TEST_MODEL_PATHS = {
        'M0-E2E': TEST_PARENT_CKPT / 'M0-E2E' / 'best.pt',
        PL_MODEL: TEST_EXT_CKPT / TEST_PL_PARAMETER_ID / 'best.pt'
    }
    TEST_EXPLAIN_SOURCE = TEST_PROJECT_ROOT / 'results' / 'explanations' / RANKING_RUN_ID / EXPLAIN_RUN_ID
    test_explanation_manifest = test_read_json(TEST_EXPLAIN_SOURCE / 'case_manifest.json')
    expected_checkpoint_hashes = test_explanation_manifest['config']['model_checkpoint_sha256']
    TEST_CHECKPOINT_HASHES = {}
    for name, path in TEST_MODEL_PATHS.items():
        assert path.is_file(), f'Missing checkpoint: {path}'
        actual_sha = test_sha256(path)
        assert actual_sha == expected_checkpoint_hashes[name], f'Checkpoint changed: {name}'
        TEST_CHECKPOINT_HASHES[name] = actual_sha

    test_threshold_table = pd.read_csv(TEST_EVAL_SOURCE / 'threshold_summary.csv')
    TEST_THRESHOLDS = {}
    for name in TEST_MODELS:
        row = test_threshold_table[(test_threshold_table['model'] == name) & (test_threshold_table['checkpoint'] == 'best')]
        assert len(row) == 1
        row = row.iloc[0]
        assert int(row['epoch']) == epochs[name]
        threshold = float(row['optimal_threshold'])
        assert 0 <= threshold <= 1
        TEST_THRESHOLDS[name] = threshold

    assert np.isclose(
        TEST_THRESHOLDS[PL_MODEL],
        test_selected_config['threshold']['validation_optimal'],
        rtol=0,
        atol=1e-12
    )
    TEST_MISFIT_PATH = TEST_PROJECT_ROOT / 'data' / 'processed' / 'misfits' / TEST_MISFIT_KEY / 'disjoint_gen2_19_test.pkl'
    assert TEST_MISFIT_PATH.is_file()
    final_test_df = pd.read_pickle(TEST_MISFIT_PATH).reset_index(drop=True)
    assert len(final_test_df) == 59070
    assert final_test_df['sample_id'].is_unique
    test_altered = final_test_df['altered'].astype(bool).to_numpy()
    test_targets = final_test_df['target'].to_numpy(dtype=float)
    test_num_swaps = final_test_df['num_swaps'].fillna(0).to_numpy(dtype=int)
    test_original_positive = ~test_altered & (test_targets == 1)
    test_original_negative = ~test_altered & (test_targets == 0)
    test_single_swap = test_altered & (test_num_swaps == 1)
    test_multi_swap = test_altered & (test_num_swaps > 1)
    assert test_original_positive.sum() == 15145
    assert test_original_negative.sum() == 15145
    assert test_single_swap.sum() == 12735
    assert test_multi_swap.sum() == 16045
    test_items = np.asarray([list(map(str, items)) for items in final_test_df['outfit_items']], dtype=object)
    test_mid_targets = np.stack(final_test_df['MID_target'].to_list())
    test_pads = final_test_df['PAD0_N'].to_numpy(dtype=int)
    assert test_items.shape == (59070, TEST_MAX_ITEMS)
    assert test_mid_targets.shape == (59070, TEST_MAX_ITEMS)
    assert np.isin(test_mid_targets, [0, 1]).all()
    assert ((test_pads >= 0) & (test_pads < TEST_MAX_ITEMS)).all()
    test_valid_mask = np.arange(TEST_MAX_ITEMS)[None, :] >= test_pads[:, None]
    assert (test_items[~test_valid_mask] == '0').all()
    assert (test_items[test_valid_mask] != '0').all()
    test_split_ids = test_read_json(TEST_PROJECT_ROOT / 'data' / 'manifests' / 'clean_split_item_ids.json')
    test_split_sets = {split: set(map(str, ids)) for split, ids in test_split_ids.items()}
    test_used_ids = set(test_items[test_valid_mask].tolist())
    assert test_used_ids <= test_split_sets['test']
    assert not test_used_ids & (test_split_sets['train'] | test_split_sets['valid'])
    test_sample_lookup = {str(sample_id): index for index, sample_id in enumerate(final_test_df['sample_id'])}
    test_swap_indices = np.flatnonzero(test_altered)
    test_parent_indices = np.asarray(
        [test_sample_lookup[str(parent_id)] for parent_id in final_test_df.loc[test_altered, 'parent_sample_id']],
        dtype=int
    )
    assert test_original_positive[test_parent_indices].all()
    assert np.array_equal(test_pads[test_parent_indices], test_pads[test_swap_indices])
    test_changed_positions = test_items[test_parent_indices] != test_items[test_swap_indices]
    assert np.array_equal(test_changed_positions, test_mid_targets[test_swap_indices].astype(bool))
    assert np.array_equal(test_changed_positions.sum(axis=1), test_num_swaps[test_swap_indices])
    test_pair_single_mask = test_num_swaps[test_swap_indices] == 1
    final_test_pairs = pd.DataFrame({
        'parent_idx': test_parent_indices[test_pair_single_mask],
        'swapped_idx': test_swap_indices[test_pair_single_mask],
        'padded_swap_idx': test_changed_positions[test_pair_single_mask].argmax(axis=1)
    })
    assert len(final_test_pairs) == 12735
    assert final_test_pairs['swapped_idx'].is_unique
    TEST_FEATURE_DIR = TEST_PROJECT_ROOT / 'features' / 'flip' / TEST_FEATURE_KEY / 'merged'
    test_feature_manifest = test_read_json(TEST_FEATURE_DIR / 'complete.json')
    assert test_feature_manifest['feature_cache_key'] == TEST_FEATURE_KEY
    TEST_FEATURE_PREFIX = 'vit_base_patch32_224_FLIP'
    TEST_FEATURE_IDS_PATH = TEST_FEATURE_DIR / f'{TEST_FEATURE_PREFIX}_item_ids'
    test_feature_ids = list(map(str, test_read_json(TEST_FEATURE_IDS_PATH)))
    assert len(test_feature_ids) == len(set(test_feature_ids))
    assert test_used_ids <= set(test_feature_ids)
    assert test_sha256(TEST_FEATURE_IDS_PATH) == test_feature_manifest['files'][TEST_FEATURE_IDS_PATH.name]['sha256']
    TEST_FEATURE_PATHS = {
        'visual': TEST_FEATURE_DIR / f'{TEST_FEATURE_PREFIX}_vf.npy',
        'text': TEST_FEATURE_DIR / f'{TEST_FEATURE_PREFIX}_tf.npy'
    }
    for name, path in TEST_FEATURE_PATHS.items():
        assert path.is_file()
        assert path.stat().st_size == test_feature_manifest['files'][path.name]['size']
        features = np.load(path, mmap_mode='r')
        assert features.shape == (len(test_feature_ids), 512)
        assert features.dtype == np.float32
        del features

    final_test_config = {
        'version': 'final_test_evaluation_v1',
        'split': 'test',
        'parent_run_id': TEST_E2E_RUN_ID,
        'extension_run_id': TEST_EXT_RUN_ID,
        'misfit_cache_key': TEST_MISFIT_KEY,
        'feature_cache_key': TEST_FEATURE_KEY,
        'test_data_sha256': test_sha256(TEST_MISFIT_PATH),
        'feature_manifest_sha256': test_sha256(TEST_FEATURE_DIR / 'complete.json'),
        'checkpoint_sha256': TEST_CHECKPOINT_HASHES,
        'model_config': TEST_MODEL_CONFIG,
        'models': TEST_MODELS,
        'checkpoint_epoch': epochs,
        'thresholds': TEST_THRESHOLDS,
        'threshold_selection_split': 'valid',
        'default_threshold': 0.5,
        'fixed_threshold_rule': 'np.round',
        'validation_threshold_rule': 'probability >= threshold',
        'n_samples': len(final_test_df),
        'n_single_swap': int(test_single_swap.sum()),
        'n_multi_swap': int(test_multi_swap.sum()),
        'auc_subset': 'original_binary_outfits',
        'localization_subset': 'single_swap',
        'ranking_tie_rule': 'half_credit',
        'max_items': TEST_MAX_ITEMS,
        'training_performed': False,
        'hyperparameter_tuning': False
    }
    FINAL_TEST_RUN_ID = hashlib.sha256(json.dumps(final_test_config, sort_keys=True).encode()).hexdigest()[:16]
    FINAL_TEST_DIR = TEST_PROJECT_ROOT / 'results' / 'final_test' / FINAL_TEST_RUN_ID
    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    config_path = FINAL_TEST_DIR / 'config.json'
    if config_path.exists():
        assert test_read_json(config_path) == final_test_config
    else:
        test_save_json(config_path, final_test_config)

    final_test_index = pd.DataFrame({
        'outfit_index': np.arange(len(final_test_df)),
        'sample_id': final_test_df['sample_id'].astype(str),
        'parent_group': final_test_df['sample_id'].where(
            ~test_altered,
            final_test_df['parent_sample_id']
        ).astype(str),
        'original_positive': test_original_positive,
        'original_negative': test_original_negative,
        'single_swap': test_single_swap,
        'multi_swap': test_multi_swap
    })
    final_test_index.to_csv(FINAL_TEST_DIR / 'test_index.csv', index=False)
    final_test_pairs.to_csv(FINAL_TEST_DIR / 'test_single_swap_pairs.csv', index=False)
    print('\n========== Frozen Models ==========')
    display(pd.DataFrame([{
        'model': name,
        'checkpoint': 'best',
        'epoch': epochs[name],
        'fixed_threshold': 0.5,
        'validation_threshold': TEST_THRESHOLDS[name]
    } for name in TEST_MODELS]))
    print('\n========== Test Dataset ==========')
    display(pd.DataFrame([
        {'sample_type': 'Original Compatible', 'count': int(test_original_positive.sum())},
        {'sample_type': 'Original Incompatible', 'count': int(test_original_negative.sum())},
        {'sample_type': 'Single-swap MISFITs', 'count': int(test_single_swap.sum())},
        {'sample_type': 'Multi-swap MISFITs', 'count': int(test_multi_swap.sum())},
        {'sample_type': 'Total', 'count': len(final_test_df)}
    ]))
    print('\n========== Test Runtime Summary ==========')
    print('Test Run ID:', FINAL_TEST_RUN_ID)
    print('Test outfits:', len(final_test_df))
    print('Test unique items:', len(test_used_ids))
    print('Parent groups:', final_test_index['parent_group'].nunique())
    print('Single-swap pairs:', len(final_test_pairs))
    print('Selected model:', PL_MODEL)
    print('Output:', FINAL_TEST_DIR)

    assert torch.cuda.is_available(), '請切換至 GPU Runtime。'

    state.FINAL_TEST_DIR = FINAL_TEST_DIR
    state.FINAL_TEST_RUN_ID = FINAL_TEST_RUN_ID
    state.TEST_CHECKPOINT_HASHES = TEST_CHECKPOINT_HASHES
    state.TEST_E2E_RUN_ID = TEST_E2E_RUN_ID
    state.TEST_EMBEDDING_DIM = TEST_EMBEDDING_DIM
    state.TEST_EVAL_SOURCE = TEST_EVAL_SOURCE
    state.TEST_EXT_RUN_ID = TEST_EXT_RUN_ID
    state.TEST_FEATURE_IDS_PATH = TEST_FEATURE_IDS_PATH
    state.TEST_FEATURE_KEY = TEST_FEATURE_KEY
    state.TEST_FEATURE_PATHS = TEST_FEATURE_PATHS
    state.TEST_MAX_ITEMS = TEST_MAX_ITEMS
    state.TEST_MISFIT_KEY = TEST_MISFIT_KEY
    state.TEST_MISFIT_PATH = TEST_MISFIT_PATH
    state.TEST_MODELS = TEST_MODELS
    state.TEST_MODEL_CONFIG = TEST_MODEL_CONFIG
    state.TEST_MODEL_PATHS = TEST_MODEL_PATHS
    state.TEST_PL_PARAMETER_ID = TEST_PL_PARAMETER_ID
    state.TEST_PL_PARAMS = TEST_PL_PARAMS
    state.TEST_PROJECT_ROOT = TEST_PROJECT_ROOT
    state.final_test_config = final_test_config
    state.final_test_df = final_test_df
    state.final_test_pairs = final_test_pairs
    state.test_feature_ids = test_feature_ids
    state.test_feature_manifest = test_feature_manifest
    state.test_items = test_items
    state.test_mid_targets = test_mid_targets
    state.test_pads = test_pads
    state.test_parent_config = test_parent_config
    state.test_read_json = test_read_json
    state.test_save_json = test_save_json
    state.test_sha256 = test_sha256
    state.test_targets = test_targets
    state.test_valid_mask = test_valid_mask
