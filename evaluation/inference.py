"""測試集推論。"""


def run(state):
    from pathlib import Path
    import config as cfg
    from IPython.display import display
    import gc
    import inspect
    import json
    import numpy as np
    import pandas as pd
    import shutil
    import sys
    import time
    import torch
    from tqdm.auto import tqdm

    FINAL_TEST_DIR = state.FINAL_TEST_DIR
    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    PL_MODEL = state.PL_MODEL
    PhaseBModelV2 = state.PhaseBModelV2
    TEST_CHECKPOINT_HASHES = state.TEST_CHECKPOINT_HASHES
    TEST_E2E_RUN_ID = state.TEST_E2E_RUN_ID
    TEST_EMBEDDING_DIM = state.TEST_EMBEDDING_DIM
    TEST_EVAL_SOURCE = state.TEST_EVAL_SOURCE
    TEST_EXT_RUN_ID = state.TEST_EXT_RUN_ID
    TEST_FEATURE_KEY = state.TEST_FEATURE_KEY
    TEST_FEATURE_PATHS = state.TEST_FEATURE_PATHS
    TEST_MAX_ITEMS = state.TEST_MAX_ITEMS
    TEST_MISFIT_KEY = state.TEST_MISFIT_KEY
    TEST_MISFIT_PATH = state.TEST_MISFIT_PATH
    TEST_MODELS = state.TEST_MODELS
    TEST_MODEL_CONFIG = state.TEST_MODEL_CONFIG
    TEST_MODEL_PATHS = state.TEST_MODEL_PATHS
    TEST_PL_PARAMETER_ID = state.TEST_PL_PARAMETER_ID
    TEST_PL_PARAMS = state.TEST_PL_PARAMS
    TEST_PROJECT_ROOT = state.TEST_PROJECT_ROOT
    VICTOR = state.VICTOR
    VICTOR_COMMIT = state.VICTOR_COMMIT
    VICTOR_REPO_DIR = state.VICTOR_REPO_DIR
    epochs = state.epochs
    final_test_config = state.final_test_config
    final_test_df = state.final_test_df
    final_test_pairs = state.final_test_pairs
    test_feature_ids = state.test_feature_ids
    test_feature_manifest = state.test_feature_manifest
    test_items = state.test_items
    test_mid_targets = state.test_mid_targets
    test_pads = state.test_pads
    test_parent_config = state.test_parent_config
    test_sha256 = state.test_sha256
    test_targets = state.test_targets
    test_valid_mask = state.test_valid_mask

    # Test Inference and Prediction Cache
    assert len(final_test_df) == 59070
    assert len(final_test_pairs) == 12735
    TEST_DEVICE = torch.device('cuda')
    TEST_INFERENCE_BATCH_SIZE = 128
    TEST_VICTOR_COMMIT = cfg.VICTOR_COMMIT
    TEST_CLIP_COMMIT = cfg.CLIP_COMMIT
    TEST_LOCAL_ROOT = cfg.LOCAL_ROOT
    TEST_LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    TEST_VICTOR_REPO = TEST_LOCAL_ROOT / 'VICTOR_official'
    TEST_SRC_DIR = TEST_PROJECT_ROOT / 'src'
    print('GPU:', torch.cuda.get_device_name(0))
    print('Current PyTorch:', torch.__version__)
    print('Training PyTorch:', test_parent_config['torch_version'])
    assert TEST_VICTOR_REPO.resolve() == VICTOR_REPO_DIR.resolve()
    assert TEST_VICTOR_COMMIT == VICTOR_COMMIT
    for filename, expected_sha in test_parent_config['source_sha256'].items():
        source_path = TEST_SRC_DIR / filename
        assert source_path.is_file()
        assert test_sha256(source_path) == expected_sha, f'Model source changed: {filename}'

    for path in [TEST_SRC_DIR, TEST_VICTOR_REPO]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    assert Path(inspect.getfile(VICTOR)).resolve().is_relative_to(TEST_VICTOR_REPO.resolve())
    assert Path(inspect.getfile(PhaseBModelV2)).resolve().is_relative_to(TEST_SRC_DIR.resolve())
    TEST_LOCAL_FEATURE_DIR = TEST_LOCAL_ROOT / 'final_test_features' / TEST_FEATURE_KEY
    TEST_LOCAL_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    test_local_feature_paths = {}
    for name, source in TEST_FEATURE_PATHS.items():
        destination = TEST_LOCAL_FEATURE_DIR / source.name
        record = test_feature_manifest['files'][source.name]
        valid_local = destination.is_file() and destination.stat().st_size == record['size'] and (test_sha256(destination) == record['sha256'])
        if not valid_local:
            temp = destination.with_suffix('.npy.tmp')
            shutil.copyfile(source, temp)
            assert temp.stat().st_size == record['size']
            assert test_sha256(temp) == record['sha256']
            temp.replace(destination)
            print('[RESTORE]', destination.name)
        test_local_feature_paths[name] = destination

    test_vf_bank = np.load(test_local_feature_paths['visual'], mmap_mode='r')
    test_tf_bank = np.load(test_local_feature_paths['text'], mmap_mode='r')
    assert test_vf_bank.shape == (len(test_feature_ids), 512)
    assert test_tf_bank.shape == (len(test_feature_ids), 512)
    TEST_FEATURE_LOOKUP = {item_id: index for index, item_id in enumerate(test_feature_ids)}
    assert '0' not in TEST_FEATURE_LOOKUP
    TEST_FEATURE_LOOKUP['0'] = -1

    def encode_final_test_indices(items):
        items = np.asarray(items, dtype=object)
        indices = np.fromiter(
            (TEST_FEATURE_LOOKUP[str(item)] for item in items.ravel()),
            dtype=np.int64,
            count=items.size
        )
        return indices.reshape(items.shape)

    test_feature_indices = encode_final_test_indices(test_items)
    assert test_feature_indices.shape == (59070, TEST_MAX_ITEMS)
    assert np.array_equal(test_feature_indices >= 0, test_valid_mask)

    def encode_final_test_batch(indices):
        indices = np.asarray(indices)
        safe_indices = np.maximum(indices, 0)
        visual = test_vf_bank[safe_indices]
        textual = test_tf_bank[safe_indices]
        features = np.concatenate([visual, textual], axis=-1).astype(np.float32, copy=False)
        features[indices < 0] = 0.0
        assert np.isfinite(features).all()
        return features

    probe = encode_final_test_batch(test_feature_indices[:4])
    assert probe.shape == (4, 19, 1024)
    assert np.all(probe[~test_valid_mask[:4]] == 0)
    TEST_VALID_PATH = TEST_MISFIT_PATH.parent / 'disjoint_gen2_19_valid.pkl'
    test_validation_probe_df = pd.read_pickle(TEST_VALID_PATH).reset_index(drop=True)
    assert len(test_validation_probe_df) == 11537
    TEST_PROBE_INDICES = np.linspace(0, len(test_validation_probe_df) - 1, num=32, dtype=int)
    probe_rows = test_validation_probe_df.iloc[TEST_PROBE_INDICES]
    test_probe_items = np.asarray(probe_rows['outfit_items'].tolist(), dtype=object)
    test_probe_feature_indices = encode_final_test_indices(test_probe_items)
    test_probe_pads = probe_rows['PAD0_N'].to_numpy(dtype=int)
    test_validation_cache_summary = pd.read_csv(TEST_EVAL_SOURCE / 'prediction_cache_summary.csv')
    FINAL_TEST_PRED_DIR = FINAL_TEST_DIR / 'predictions'
    FINAL_TEST_PRED_DIR.mkdir(parents=True, exist_ok=True)
    print('\n========== Test Inference Runtime ==========')
    print('Test Run ID:', FINAL_TEST_RUN_ID)
    print('Device:', TEST_DEVICE)
    print('Number of test outfits:', len(final_test_df))
    print('Batch size:', TEST_INFERENCE_BATCH_SIZE)
    print('Embedding dimension:', TEST_EMBEDDING_DIM)
    print('Validation probe:', len(TEST_PROBE_INDICES))
    print('Output:', FINAL_TEST_PRED_DIR)

    assert torch.cuda.is_available()

    def load_final_test_model(name):
        assert name in TEST_MODELS
        checkpoint_path = TEST_MODEL_PATHS[name]
        assert test_sha256(checkpoint_path) == TEST_CHECKPOINT_HASHES[name]
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert int(checkpoint['epoch_number']) == epochs[name]
        config = checkpoint['config']
        if name == 'M0-E2E':
            assert config['model'] == 'M0-E2E'
            assert config['run_id'] == TEST_E2E_RUN_ID
        else:
            assert config['parent_run_id'] == TEST_E2E_RUN_ID
            assert config['hpo_run_id'] == TEST_EXT_RUN_ID
            assert config['parameter_id'] == TEST_PL_PARAMETER_ID
            assert config['params'] == TEST_PL_PARAMS
        model = PhaseBModelV2(model_config=TEST_MODEL_CONFIG, device=TEST_DEVICE, use_relation=name == PL_MODEL)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        gc.collect()
        model = model.to(TEST_DEVICE)
        model.eval()
        return model


    @torch.inference_mode()
    def final_test_forward(model, feature_indices, pads):
        features = encode_final_test_batch(feature_indices)
        x = torch.as_tensor(features, dtype=torch.float32, device=TEST_DEVICE)
        pad = torch.as_tensor(pads, dtype=torch.long, device=TEST_DEVICE)
        outputs = model(x, pad)
        logits = outputs['pred_mid']
        arrays = {
            'reg_pred': outputs['pred_reg'].reshape(-1).cpu().numpy(),
            'mid_logits': logits.cpu().numpy(),
            'mid_prob': torch.sigmoid(logits).cpu().numpy(),
            'valid_mask': outputs['valid_mask'].bool().cpu().numpy()
        }
        assert np.isfinite(arrays['reg_pred']).all()
        assert np.isfinite(arrays['mid_logits']).all()
        assert np.isfinite(arrays['mid_prob']).all()
        return arrays

    def locate_validation_cache(name):
        row = test_validation_cache_summary[(test_validation_cache_summary['model'] == name) & (test_validation_cache_summary['checkpoint'] == 'best')]
        assert len(row) == 1
        assert int(row.iloc[0]['epoch']) == epochs[name]
        new_path = Path(str(row.iloc[0]['cache_path']))
        assert new_path.is_file(), f'Missing validation cache: {new_path}'
        print(new_path)
        return new_path

    def verify_final_test_model(name, model):
        cache_path = locate_validation_cache(name)
        probe = final_test_forward(model, test_probe_feature_indices, test_probe_pads)
        with np.load(cache_path, allow_pickle=False) as data:
            cache_metadata = json.loads(data['metadata'].item())
            assert cache_metadata['model'] == name
            assert cache_metadata['split'] == 'valid'
            assert int(cache_metadata['epoch']) == epochs[name]
            assert cache_metadata['checkpoint_sha256'] == TEST_CHECKPOINT_HASHES[name]
            assert cache_metadata['feature_cache_key'] == TEST_FEATURE_KEY
            assert cache_metadata['misfit_cache_key'] == TEST_MISFIT_KEY
            assert np.array_equal(data['outfit_indices'], np.arange(11537))
            expected_mask = data['valid_mask'][TEST_PROBE_INDICES].astype(bool)
            assert np.array_equal(probe['valid_mask'], expected_mask)
            expected_reg = data['reg_pred'][TEST_PROBE_INDICES]
            expected_mid = data['mid_prob'][TEST_PROBE_INDICES][expected_mask]
            current_mid = probe['mid_prob'][expected_mask]
            reg_difference = float(np.max(np.abs(probe['reg_pred'] - expected_reg)))
            mid_difference = float(np.max(np.abs(current_mid - expected_mid)))
            assert np.allclose(
                probe['reg_pred'],
                expected_reg,
                rtol=0.0001,
                atol=0.0001
            ), f'{name}: compatibility probe mismatch.'
            assert np.allclose(current_mid, expected_mid, rtol=0.0001, atol=0.0001), f'{name}: MID probe mismatch.'
        return {'reg_max_abs_difference': reg_difference, 'mid_max_abs_difference': mid_difference}

    def final_test_cache_metadata(name):
        return {
            'test_run_id': FINAL_TEST_RUN_ID,
            'model': name,
            'checkpoint': 'best',
            'epoch': epochs[name],
            'split': 'test',
            'checkpoint_sha256': TEST_CHECKPOINT_HASHES[name],
            'test_data_sha256': final_test_config['test_data_sha256'],
            'feature_cache_key': TEST_FEATURE_KEY,
            'feature_manifest_sha256': final_test_config['feature_manifest_sha256'],
            'misfit_cache_key': TEST_MISFIT_KEY,
            'victor_commit': TEST_VICTOR_COMMIT,
            'n_samples': len(final_test_df),
            'max_items': TEST_MAX_ITEMS,
            'dtype': 'float32'
        }

    def verify_final_test_cache(path, name):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data['metadata'].item())
            assert metadata == final_test_cache_metadata(name)
            assert np.array_equal(data['outfit_indices'], np.arange(len(final_test_df)))
            assert np.array_equal(data['valid_mask'], test_valid_mask)
            assert np.array_equal(data['mid_target'], test_mid_targets)
            assert np.allclose(data['reg_target'], test_targets)
            for key in ['mid_logits', 'mid_prob']:
                assert data[key].shape == (len(final_test_df), TEST_MAX_ITEMS)
                assert np.isfinite(data[key]).all()
            assert data['reg_pred'].shape == (len(final_test_df),)
            assert np.isfinite(data['reg_pred']).all()
            assert ((data['mid_prob'] >= 0) & (data['mid_prob'] <= 1)).all()
            runtime_metrics = json.loads(data['runtime_metrics'].item())
        return runtime_metrics

    def run_final_test_inference(name, model):
        n_samples = len(final_test_df)
        reg_pred = np.empty(n_samples, dtype=np.float32)
        mid_logits = np.empty((n_samples, TEST_MAX_ITEMS), dtype=np.float32)
        mid_prob = np.empty_like(mid_logits)
        valid_mask = np.empty((n_samples, TEST_MAX_ITEMS), dtype=bool)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        for start in tqdm(range(0, n_samples, TEST_INFERENCE_BATCH_SIZE), desc=f'Test Inference | {name}'):
            end = min(start + TEST_INFERENCE_BATCH_SIZE, n_samples)
            batch = final_test_forward(model, test_feature_indices[start:end], test_pads[start:end])
            assert np.array_equal(batch['valid_mask'], test_valid_mask[start:end])
            reg_pred[start:end] = batch['reg_pred']
            mid_logits[start:end] = batch['mid_logits']
            mid_prob[start:end] = batch['mid_prob']
            valid_mask[start:end] = batch['valid_mask']
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        runtime_metrics = {
            'elapsed_seconds': float(elapsed),
            'outfits_per_second': float(n_samples / elapsed),
            'peak_gpu_memory_gb': float(torch.cuda.max_memory_allocated() / 1024 ** 3),
            'batch_size': TEST_INFERENCE_BATCH_SIZE,
            'torch_version': str(torch.__version__),
            'gpu': torch.cuda.get_device_name(0)
        }
        arrays = {
            'outfit_indices': np.arange(n_samples),
            'reg_pred': reg_pred,
            'reg_target': test_targets.astype(np.float32),
            'mid_logits': mid_logits,
            'mid_prob': mid_prob,
            'mid_target': test_mid_targets.astype(np.int8),
            'valid_mask': valid_mask,
            'metadata': np.array(json.dumps(final_test_cache_metadata(name))),
            'runtime_metrics': np.array(json.dumps(runtime_metrics))
        }
        return arrays

    def save_final_test_npz(path, arrays):
        path = Path(path)
        temp = path.with_suffix('.npz.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f, **arrays)
        temp.replace(path)

    test_cache_rows = []
    for model_name in TEST_MODELS:
        print('\n' + '=' * 60)
        print('Model:', model_name)
        cache_path = FINAL_TEST_PRED_DIR / f'{model_name}_best.npz'
        if cache_path.exists():
            runtime_metrics = verify_final_test_cache(cache_path, model_name)
        else:
            model = load_final_test_model(model_name)
            probe_metrics = verify_final_test_model(model_name, model)
            arrays = run_final_test_inference(model_name, model)
            runtime_metrics = json.loads(arrays['runtime_metrics'].item())
            runtime_metrics.update(probe_metrics)
            arrays['runtime_metrics'] = np.array(json.dumps(runtime_metrics))
            save_final_test_npz(cache_path, arrays)
            verify_final_test_cache(cache_path, model_name)
            del model, arrays
            gc.collect()
            torch.cuda.empty_cache()
            print('[SAVED]', cache_path)
        test_cache_rows.append({
            'model': model_name,
            'checkpoint': 'best',
            'epoch': epochs[model_name],
            'n_outfits': len(final_test_df),
            'cache_path': str(cache_path),
            'cache_sha256': test_sha256(cache_path),
            **runtime_metrics
        })
        pd.DataFrame(test_cache_rows).to_csv(FINAL_TEST_DIR / 'prediction_cache_summary.csv', index=False)

    with np.load(
        FINAL_TEST_PRED_DIR / 'M0-E2E_best.npz',
        allow_pickle=False
    ) as m0_cache, np.load(FINAL_TEST_PRED_DIR / f'{PL_MODEL}_best.npz', allow_pickle=False) as pl_cache:
        for key in ['outfit_indices', 'reg_target', 'mid_target', 'valid_mask']:
            assert np.array_equal(m0_cache[key], pl_cache[key]), f'Different test targets: {key}'

    final_test_cache_summary = pd.DataFrame(test_cache_rows)
    assert len(final_test_cache_summary) == 2
    print('\n========== Test Inference Summary ==========')
    display(final_test_cache_summary[[
        'model',
        'epoch',
        'n_outfits',
        'elapsed_seconds',
        'outfits_per_second',
        'peak_gpu_memory_gb',
        'reg_max_abs_difference',
        'mid_max_abs_difference'
    ]].round(6))
    print('\n========== Completed ==========')
    print('Test Run ID:', FINAL_TEST_RUN_ID)
    print('Models:', len(TEST_MODELS))
    print('Outfits per model:', len(final_test_df))
    print('Total outfit predictions:', len(TEST_MODELS) * len(final_test_df))
    print('Output:', FINAL_TEST_PRED_DIR)

    state.TEST_FEATURE_LOOKUP = TEST_FEATURE_LOOKUP
    state.test_tf_bank = test_tf_bank
    state.test_vf_bank = test_vf_bank
