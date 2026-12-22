"""計算候選分數。"""


def run(state):
    from pathlib import Path
    import config as cfg
    from IPython.display import display
    import gc
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import time
    import torch
    from tqdm.auto import tqdm

    FINAL_TEST_DIR = state.FINAL_TEST_DIR
    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    PhaseBModelV2 = state.PhaseBModelV2
    RANKING_DIR = state.RANKING_DIR
    RANKING_RUN_ID = state.RANKING_RUN_ID
    TEST_CANDIDATE_DIR = state.TEST_CANDIDATE_DIR
    TEST_CANDIDATE_RUN_ID = state.TEST_CANDIDATE_RUN_ID
    TEST_FEATURE_LOOKUP = state.TEST_FEATURE_LOOKUP
    TEST_RUN_ID = state.TEST_RUN_ID
    epochs = state.epochs
    test_tf_bank = state.test_tf_bank
    test_vf_bank = state.test_vf_bank
    training = state.training

    # Test Candidate Scoring
    TEST_REPAIR_DEVICE = torch.device('cuda')
    TEST_REPAIR_BATCH_SIZE = cfg.REPAIR_BATCH_SIZE
    TEST_REPAIR_QUERY_CHUNK = cfg.REPAIR_QUERY_CHUNK

    def repair_test_read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def repair_test_sha(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    def repair_test_save_json(path, data):
        path = Path(path)
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(path)

    def repair_test_save_pickle(df, path):
        path = Path(path)
        temp = path.with_suffix('.pkl.tmp')
        df.to_pickle(temp)
        temp.replace(path)

    candidate_manifest = repair_test_read_json(TEST_CANDIDATE_DIR / 'manifest.json')
    candidate_path = TEST_CANDIDATE_DIR / 'test_candidates.pkl'
    assert repair_test_sha(candidate_path) == candidate_manifest['candidate_sha256']
    test_repair_candidates = pd.read_pickle(candidate_path)
    test_ranking_queries = test_repair_candidates[test_repair_candidates['rank_evaluable']].sort_values('swapped_idx').reset_index(drop=True)
    assert len(test_repair_candidates) == 12735
    assert len(test_ranking_queries) == 12733
    assert test_ranking_queries['n_candidates'].sum() == 253998
    assert test_ranking_queries['query_id'].is_unique
    valid_ranking_config = repair_test_read_json(RANKING_DIR / 'config.json')
    TEST_REPAIR_WEIGHTS = valid_ranking_config['ranking_weights']
    assert TEST_REPAIR_WEIGHTS == cfg.REPAIR_WEIGHTS
    assert valid_ranking_config['batch_size'] == TEST_REPAIR_BATCH_SIZE
    assert valid_ranking_config['query_chunk'] == TEST_REPAIR_QUERY_CHUNK
    test_config = repair_test_read_json(FINAL_TEST_DIR / 'config.json')
    E2E_RUN_ID = training["E2E_RUN_ID"]
    EXT_RUN_ID = training["EXT_RUN_ID"]
    E2E_RESULT_DIR = PROJECT_ROOT / 'results/single_stage' / E2E_RUN_ID
    EXT_RESULT_DIR = E2E_RESULT_DIR / 'optimized' / EXT_RUN_ID
    E2E_CONFIG = repair_test_read_json(E2E_RESULT_DIR / 'config.json')
    EXT_CONFIG = repair_test_read_json(EXT_RESULT_DIR / 'config.json')
    PL_PARAMS = EXT_CONFIG['selected_parameters'][str(training['trial'])]
    PL_PARAMETER_ID = hashlib.sha256(json.dumps(PL_PARAMS, sort_keys=True).encode()).hexdigest()[:16]
    E2E_CKPT_DIR = PROJECT_ROOT / 'checkpoints/single_stage' / E2E_RUN_ID
    TEST_REPAIR_MODEL_PATHS = {
        'M0-E2E': E2E_CKPT_DIR / 'M0-E2E/best.pt',
        PL_MODEL: E2E_CKPT_DIR / 'optimized' / EXT_RUN_ID / PL_PARAMETER_ID / 'best.pt'
    }
    checkpoint_hashes = {name: repair_test_sha(path) for name, path in TEST_REPAIR_MODEL_PATHS.items()}
    assert checkpoint_hashes == valid_ranking_config['checkpoint_sha256']
    assert checkpoint_hashes == test_config['checkpoint_sha256']
    test_repair_reference = {}
    prediction_hashes = {}
    for name in TEST_REPAIR_MODEL_PATHS:
        path = FINAL_TEST_DIR / 'predictions' / f'{name}_best.npz'
        prediction_hashes[name] = repair_test_sha(path)
        with np.load(path, allow_pickle=False) as data:
            assert np.array_equal(data['outfit_indices'], np.arange(59070))
            test_repair_reference[name] = {
                'compatibility': data['reg_pred'].reshape(-1),
                'mid_prob': data['mid_prob'],
                'valid_mask': data['valid_mask'].astype(bool)
            }
        ref = test_repair_reference[name]
        assert len(ref['compatibility']) == 59070
        assert ref['mid_prob'].shape == (59070, 19)
        assert ref['valid_mask'].shape == (59070, 19)
        ref['predicted_position'] = np.where(ref['valid_mask'], ref['mid_prob'], -np.inf).argmax(axis=1)

    test_ranking_config = {
        **valid_ranking_config,
        'split': 'test',
        'test_run_id': TEST_RUN_ID,
        'candidate_run_id': TEST_CANDIDATE_RUN_ID,
        'candidate_sha256': candidate_manifest['candidate_sha256'],
        'validation_ranking_run_id': RANKING_RUN_ID,
        'checkpoint_sha256': checkpoint_hashes,
        'test_prediction_sha256': prediction_hashes,
        'n_queries': 12733,
        'n_candidates': 253998,
        'query_selection': 'rank_evaluable_only'
    }
    TEST_RANKING_RUN_ID = hashlib.sha256(json.dumps(test_ranking_config, sort_keys=True).encode()).hexdigest()[:16]
    TEST_RANKING_DIR = TEST_CANDIDATE_DIR / 'ranking' / TEST_RANKING_RUN_ID
    TEST_RANKING_DIR.mkdir(parents=True, exist_ok=True)
    ranking_config_path = TEST_RANKING_DIR / 'config.json'
    if ranking_config_path.exists():
        assert repair_test_read_json(ranking_config_path) == test_ranking_config
    else:
        repair_test_save_json(ranking_config_path, test_ranking_config)

    FEATURE_KEY = training["FEATURE_CACHE_KEY"]
    FEATURE_DIR = PROJECT_ROOT / 'features/flip' / FEATURE_KEY / 'merged'
    PREFIX = 'vit_base_patch32_224_FLIP'
    required_ids = set()
    for row in test_ranking_queries.itertuples(index=False):
        required_ids.update(row.query_items)
        required_ids.update(row.candidate_item_ids)

    required_ids.discard('0')
    required_ids = sorted(required_ids)
    reuse_test_bank = set(required_ids) <= set(TEST_FEATURE_LOOKUP)
    if reuse_test_bank:
        bank_indices = np.asarray([TEST_FEATURE_LOOKUP[item] for item in required_ids], dtype=np.int64)
        repair_visual_bank = np.asarray(test_vf_bank[bank_indices], dtype=np.float32)
        repair_text_bank = np.asarray(test_tf_bank[bank_indices], dtype=np.float32)
    else:
        all_feature_ids = list(map(str, repair_test_read_json(FEATURE_DIR / f'{PREFIX}_item_ids')))
        all_feature_lookup = {item: i for i, item in enumerate(all_feature_ids)}
        assert set(required_ids) <= set(all_feature_lookup)
        vf = np.load(FEATURE_DIR / f'{PREFIX}_vf.npy', mmap_mode='r')
        tf = np.load(FEATURE_DIR / f'{PREFIX}_tf.npy', mmap_mode='r')
        assert vf.shape == tf.shape
        assert vf.shape == (len(all_feature_ids), 512)
        bank_indices = np.asarray([all_feature_lookup[item] for item in required_ids], dtype=np.int64)
        repair_visual_bank = np.asarray(vf[bank_indices], dtype=np.float32)
        repair_text_bank = np.asarray(tf[bank_indices], dtype=np.float32)

    TEST_REPAIR_FEATURE_BANK = np.concatenate([repair_visual_bank, repair_text_bank], axis=1)
    assert TEST_REPAIR_FEATURE_BANK.shape == (len(required_ids), 1024)
    assert np.isfinite(TEST_REPAIR_FEATURE_BANK).all()
    TEST_REPAIR_FEATURE_LOOKUP = {item_id: TEST_REPAIR_FEATURE_BANK[i] for i, item_id in enumerate(required_ids)}
    TEST_REPAIR_FEATURE_LOOKUP['0'] = np.zeros(1024, dtype=np.float32)
    del repair_visual_bank
    del repair_text_bank
    gc.collect()
    print('Unique required items:', len(required_ids))

    def load_test_repair_model(name):

        checkpoint = torch.load(TEST_REPAIR_MODEL_PATHS[name], map_location='cpu', weights_only=False)
        assert int(checkpoint['epoch_number']) == epochs[name]
        model = PhaseBModelV2(
            model_config=E2E_CONFIG['model_config'],
            device=TEST_REPAIR_DEVICE,
            use_relation=name == PL_MODEL
        )
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint

        model = model.to(TEST_REPAIR_DEVICE).eval()
        assert bool(model.use_relation) == (name == PL_MODEL)
        return model


    @torch.inference_mode()
    def predict_test_repair_batch(model, features, pads, positions):
        parts = []
        for start in range(0, len(features), TEST_REPAIR_BATCH_SIZE):
            end = min(start + TEST_REPAIR_BATCH_SIZE, len(features))
            x = torch.as_tensor(features[start:end], dtype=torch.float32, device=TEST_REPAIR_DEVICE)
            pad = torch.as_tensor(pads[start:end], dtype=torch.long, device=TEST_REPAIR_DEVICE)
            pos = torch.as_tensor(positions[start:end], dtype=torch.long, device=TEST_REPAIR_DEVICE)
            outputs = model(x, pad)
            mask = outputs['valid_mask'].bool()
            b = torch.arange(len(x), device=TEST_REPAIR_DEVICE)
            assert mask[b, pos].all()
            compat = outputs['pred_reg'].reshape(-1)
            mid_prob = torch.sigmoid(outputs['pred_mid'])
            target_mid = mid_prob[b, pos]
            predicted_position = mid_prob.masked_fill(~mask, -torch.inf).argmax(dim=1)
            result = {
                'compatibility': compat.cpu().numpy(),
                'target_mid': target_mid.cpu().numpy(),
                'predicted_position': predicted_position.cpu().numpy()
            }
            if model.use_relation:
                relations = outputs['relations']
                neighbor_mask = mask.clone()
                neighbor_mask[b, pos] = False
                target_relations = relations[b, pos]
                target_relation_mean = (target_relations * neighbor_mask).sum(dim=1) / neighbor_mask.sum(dim=1).clamp_min(1)
                result['target_relation'] = target_relation_mean.cpu().numpy()
            parts.append(pd.DataFrame(result))
        result_df = pd.concat(parts, ignore_index=True)
        assert len(result_df) == len(features)
        assert np.isfinite(result_df.to_numpy(dtype=float)).all()
        return result_df

    def infer_test_repair_chunk(model, chunk):
        query_features = []
        query_pads = []
        query_positions = []
        candidate_features = []
        candidate_pads = []
        candidate_positions = []
        candidate_rows = []
        owners = []
        for query_idx, row in enumerate(chunk.itertuples(index=False)):
            query_x = np.stack([TEST_REPAIR_FEATURE_LOOKUP[item] for item in row.query_items])
            assert query_x.shape == (19, 1024)
            pos = int(row.padded_swap_idx)
            pad = int(row.pad)
            query_features.append(query_x)
            query_pads.append(pad)
            query_positions.append(pos)
            for candidate_idx, candidate_id in enumerate(row.candidate_item_ids):
                candidate_x = query_x.copy()
                candidate_x[pos] = TEST_REPAIR_FEATURE_LOOKUP[candidate_id]
                candidate_features.append(candidate_x)
                candidate_pads.append(pad)
                candidate_positions.append(pos)
                owners.append(query_idx)
                candidate_rows.append({
                    'query_id': row.query_id,
                    'candidate_index': candidate_idx,
                    'candidate_item_id': candidate_id,
                    'padded_swap_idx': pos,
                    'is_original': candidate_id == row.original_item_id
                })
        before = predict_test_repair_batch(model, np.stack(query_features), query_pads, query_positions)
        after = predict_test_repair_batch(model, np.stack(candidate_features), candidate_pads, candidate_positions)
        owners = np.asarray(owners, dtype=np.int64)
        records = pd.DataFrame(candidate_rows)
        records['compat_before'] = before['compatibility'].to_numpy()[owners]
        records['compat_after'] = after['compatibility'].to_numpy()
        records['delta_compat'] = records['compat_after'] - records['compat_before']
        records['mid_before'] = before['target_mid'].to_numpy()[owners]
        records['mid_after'] = after['target_mid'].to_numpy()
        records['delta_mid'] = records['mid_before'] - records['mid_after']
        records['predicted_position'] = before['predicted_position'].to_numpy()[owners]
        if model.use_relation:
            records['relation_before'] = before['target_relation'].to_numpy()[owners]
            records['relation_after'] = after['target_relation'].to_numpy()
            records['delta_relation'] = records['relation_after'] - records['relation_before']
        return records

    def validate_test_repair_chunk(df, chunk, name):
        expected = [
            (row.query_id, i, item) for row in chunk.itertuples(index=False) for i,
            item in enumerate(row.candidate_item_ids)
        ]
        actual = list(zip(df['query_id'], df['candidate_index'], df['candidate_item_id']))
        assert actual == expected
        assert len(df) == int(chunk['n_candidates'].sum())
        assert df.groupby('query_id')['is_original'].sum().eq(1).all()
        required = [
            'compat_before',
            'compat_after',
            'delta_compat',
            'mid_before',
            'mid_after',
            'delta_mid',
            'predicted_position'
        ]
        if name == PL_MODEL:
            required += ['relation_before', 'relation_after', 'delta_relation']
        assert np.isfinite(df[required].to_numpy(dtype=float)).all()
        ref = test_repair_reference[name]
        query_rows = df.drop_duplicates('query_id').set_index('query_id').loc[chunk['query_id']]
        indices = chunk['swapped_idx'].to_numpy(dtype=int)
        positions = chunk['padded_swap_idx'].to_numpy(dtype=int)
        assert np.allclose(query_rows['compat_before'], ref['compatibility'][indices], atol=5e-05, rtol=1e-05)
        assert np.allclose(query_rows['mid_before'], ref['mid_prob'][indices, positions], atol=5e-05, rtol=1e-05)
        assert np.array_equal(query_rows['predicted_position'].to_numpy(), ref['predicted_position'][indices])
        restored = df[df['is_original']].set_index('query_id').loc[chunk['query_id']]
        parent_indices = chunk['parent_idx'].to_numpy(dtype=int)
        assert np.allclose(restored['compat_after'], ref['compatibility'][parent_indices], atol=5e-05, rtol=1e-05)
        assert np.allclose(
            restored['mid_after'],
            ref['mid_prob'][parent_indices, positions],
            atol=5e-05,
            rtol=1e-05
        )

    test_repair_predictions = {}
    inference_summary = []
    for name in TEST_REPAIR_MODEL_PATHS:
        print('\n' + '=' * 60)
        print('Model:', name)
        model_dir = TEST_RANKING_DIR / name
        model_dir.mkdir(parents=True, exist_ok=True)
        all_chunks = []
        model = None
        computed_chunks = 0

        started = time.perf_counter()
        for start in tqdm(
            range(0, len(test_ranking_queries), TEST_REPAIR_QUERY_CHUNK),
            desc=f'{name} Test Candidate Inference'
        ):
            chunk = test_ranking_queries.iloc[start:start + TEST_REPAIR_QUERY_CHUNK]
            if model is None:
                model = load_test_repair_model(name)
            chunk_result = infer_test_repair_chunk(model, chunk)
            validate_test_repair_chunk(chunk_result, chunk, name)
            computed_chunks += 1

            all_chunks.append(chunk_result)
        model_predictions = pd.concat(all_chunks, ignore_index=True)
        validate_test_repair_chunk(model_predictions, test_ranking_queries, name)
        assert len(model_predictions) == 253998
        output_path = model_dir / 'all_predictions.pkl'
        repair_test_save_pickle(model_predictions, output_path)
        test_repair_predictions[name] = model_predictions
        elapsed = time.perf_counter() - started
        inference_summary.append({
            'model': name,
            'queries': len(test_ranking_queries),
            'candidate_outfits': len(model_predictions),
            'computed_chunks': computed_chunks,
            'elapsed_seconds': elapsed,
            'prediction_sha256': repair_test_sha(output_path)
        })
        if model is not None:
            del model
        del all_chunks
        gc.collect()
        torch.cuda.empty_cache()
        print('[SAVED]', output_path)

    m0_test_predictions = test_repair_predictions['M0-E2E']
    pl_test_predictions = test_repair_predictions[PL_MODEL]
    shared_keys = ['query_id', 'candidate_index', 'candidate_item_id', 'padded_swap_idx', 'is_original']
    assert m0_test_predictions[shared_keys].equals(pl_test_predictions[shared_keys])
    test_candidate_score_summary = pd.DataFrame([
        {
            'model': name,
            'n_candidates': len(df),
            'mean_delta_compat': df['delta_compat'].mean(),
            'mean_delta_mid': df['delta_mid'].mean(),
            'mean_delta_relation': df['delta_relation'].mean() if 'delta_relation' in df.columns else np.nan
        } for name,
        df in test_repair_predictions.items()
    ])
    print('\n========== Candidate Score Summary ==========')
    display(test_candidate_score_summary.round(6))
    inference_summary_df = pd.DataFrame(inference_summary)
    print('\n========== Candidate Inference Summary ==========')
    display(inference_summary_df)
    inference_summary_df.to_csv(TEST_RANKING_DIR / 'inference_summary.csv', index=False)
    test_candidate_score_summary.to_csv(TEST_RANKING_DIR / 'candidate_score_summary.csv', index=False)
    repair_test_save_json(
        TEST_RANKING_DIR / 'inference_manifest.json',
        {
            'test_run_id': TEST_RUN_ID,
            'candidate_run_id': TEST_CANDIDATE_RUN_ID,
            'ranking_run_id': TEST_RANKING_RUN_ID,
            'n_queries': 12733,
            'n_candidates_per_model': 253998,
            'models': inference_summary,
            'config_sha256': repair_test_sha(ranking_config_path)
        }
    )
    print('\n========== Completed ==========')
    print('Test Run ID:', TEST_RUN_ID)
    print('Candidate Run ID:', TEST_CANDIDATE_RUN_ID)
    print('Ranking Run ID:', TEST_RANKING_RUN_ID)
    print('Queries:', len(test_ranking_queries))
    print('Candidates per model:', 253998)
    print('Total candidate predictions:', 253998 * 2)
    print('Output:', TEST_RANKING_DIR)
    TEST_RUN_ID = FINAL_TEST_RUN_ID
    FINAL_TEST_DIR = PROJECT_ROOT / 'results/final_test' / TEST_RUN_ID
    TEST_CANDIDATE_DIR = FINAL_TEST_DIR / 'repair' / TEST_CANDIDATE_RUN_ID
    TEST_RANKING_DIR = TEST_CANDIDATE_DIR / 'ranking' / TEST_RANKING_RUN_ID
    TEST_REPAIR_EVAL_DIR = TEST_RANKING_DIR / 'evaluation'

    state.TEST_CANDIDATE_DIR = TEST_CANDIDATE_DIR
    state.TEST_RANKING_DIR = TEST_RANKING_DIR
    state.TEST_RANKING_RUN_ID = TEST_RANKING_RUN_ID
    state.TEST_REPAIR_EVAL_DIR = TEST_REPAIR_EVAL_DIR
    state.TEST_REPAIR_FEATURE_LOOKUP = TEST_REPAIR_FEATURE_LOOKUP
    state.TEST_RUN_ID = TEST_RUN_ID
