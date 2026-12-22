"""重新編碼與排序。"""


def run(state):
    import config as cfg
    from IPython.display import display
    import gc
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import sys
    import torch
    from tqdm.auto import tqdm

    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    REPAIR_CANDIDATE_DIR = state.REPAIR_CANDIDATE_DIR
    REPAIR_CANDIDATE_RUN_ID = state.REPAIR_CANDIDATE_RUN_ID
    REPAIR_OUTPUT_ROOT = state.REPAIR_OUTPUT_ROOT
    REPAIR_SEED = state.REPAIR_SEED
    atomic_text = state.atomic_text
    epochs = state.epochs
    repair_candidates = state.repair_candidates
    repair_sha = state.repair_sha
    tf_df = state.tf_df
    training = state.training
    valid_dataset = state.valid_dataset
    vf_df = state.vf_df

    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
    from phase_b_model_v2 import PhaseBModelV2

    # Runtime Initialization
    assert torch.cuda.is_available(), '請切換至 GPU Runtime'
    assert len(valid_dataset) == 11537
    assert len(repair_candidates) == 2366
    DEVICE = torch.device('cuda')
    E2E_RUN_ID = training["E2E_RUN_ID"]
    EXT_RUN_ID = training["EXT_RUN_ID"]
    E2E_CKPT_DIR = PROJECT_ROOT / 'checkpoints' / 'single_stage' / E2E_RUN_ID
    E2E_RESULT_DIR = PROJECT_ROOT / 'results' / 'single_stage' / E2E_RUN_ID
    EXT_CKPT_DIR = E2E_CKPT_DIR / 'optimized' / EXT_RUN_ID
    EXT_RESULT_DIR = E2E_RESULT_DIR / 'optimized' / EXT_RUN_ID
    E2E_CONFIG = json.loads((E2E_RESULT_DIR / 'config.json').read_text())
    EXT_CONFIG = json.loads((EXT_RESULT_DIR / 'config.json').read_text())
    assert EXT_CONFIG['parent_run_id'] == E2E_RUN_ID
    PL_PARAMS = EXT_CONFIG['selected_parameters'][str(training['trial'])]
    PL_PARAMETER_ID = hashlib.sha256(json.dumps(PL_PARAMS, sort_keys=True).encode()).hexdigest()[:16]
    REPAIR_MODEL_PATHS = {
        'M0-E2E': E2E_CKPT_DIR / 'M0-E2E' / 'best.pt',
        PL_MODEL: EXT_CKPT_DIR / PL_PARAMETER_ID / 'best.pt'
    }
    for name, path in REPAIR_MODEL_PATHS.items():
        assert path.is_file(), f'Missing checkpoint: {path}'
        print(name, ':', path)

    REPAIR_BATCH_SIZE = cfg.REPAIR_BATCH_SIZE
    REPAIR_QUERY_CHUNK = cfg.REPAIR_QUERY_CHUNK
    REPAIR_WEIGHTS = cfg.REPAIR_WEIGHTS
    ranking_config = {
        'version': 'relation_guided_ranking_v1',
        'candidate_run_id': REPAIR_CANDIDATE_RUN_ID,
        'candidate_sha256': repair_sha(REPAIR_CANDIDATE_DIR / 'valid_candidates.pkl'),
        'split': 'valid',
        'checkpoint_sha256': {name: repair_sha(path) for name, path in REPAIR_MODEL_PATHS.items()},
        'model_config': E2E_CONFIG['model_config'],
        'ranking_weights': REPAIR_WEIGHTS,
        'flip_similarity': 'mean_image_text_cosine',
        'batch_size': REPAIR_BATCH_SIZE,
        'query_chunk': REPAIR_QUERY_CHUNK,
        'seed': REPAIR_SEED,
        'exclude_singleton_candidates': True
    }
    RANKING_RUN_ID = hashlib.sha256(json.dumps(ranking_config, sort_keys=True).encode()).hexdigest()[:16]
    RANKING_DIR = REPAIR_OUTPUT_ROOT / 'results' / 'repair' / REPAIR_CANDIDATE_RUN_ID / RANKING_RUN_ID
    RANKING_DIR.mkdir(parents=True, exist_ok=True)
    ranking_config_path = RANKING_DIR / 'config.json'
    if ranking_config_path.exists():
        assert json.loads(ranking_config_path.read_text()) == ranking_config
    else:
        atomic_text(ranking_config_path, json.dumps(ranking_config, indent=2))

    ranking_queries = repair_candidates[repair_candidates['rank_evaluable']].sort_values('swapped_idx').reset_index(drop=True)
    assert len(ranking_queries) > 0
    required_ids = set()
    for row in ranking_queries.itertuples(index=False):
        required_ids.update(row.query_items)
        required_ids.update(row.candidate_item_ids)

    required_ids.discard('0')
    required_ids = sorted(required_ids)
    vf_columns = {str(col): col for col in vf_df.columns}
    tf_columns = {str(col): col for col in tf_df.columns}
    assert set(required_ids) <= set(vf_columns)
    assert set(required_ids) <= set(tf_columns)
    repair_vf = vf_df[[vf_columns[item] for item in required_ids]].to_numpy(dtype=np.float32).T
    repair_tf = tf_df[[tf_columns[item] for item in required_ids]].to_numpy(dtype=np.float32).T
    repair_features = np.concatenate([repair_vf, repair_tf], axis=1)
    REPAIR_FEATURE_LOOKUP = {item_id: repair_features[i] for i, item_id in enumerate(required_ids)}
    REPAIR_FEATURE_LOOKUP['0'] = np.zeros(1024, dtype=np.float32)
    assert np.isfinite(repair_features).all()

    def encode_repair_outfit(items):
        assert len(items) == 19
        return np.stack([REPAIR_FEATURE_LOOKUP[str(item)] for item in items]).astype(np.float32)

    for row in ranking_queries.head(10).itertuples(index=False):
        x_reference, _, pad_reference = valid_dataset[int(row.swapped_idx)]
        x_repair = encode_repair_outfit(row.query_items)
        assert int(pad_reference) == int(row.pad)
        assert np.allclose(np.asarray(x_reference), x_repair, atol=1e-06), 'Feature encoding 與原始 VICTOR 不一致'
        restored_items = list(row.query_items)
        restored_items[int(row.padded_swap_idx)] = row.original_item_id
        x_parent, _, _ = valid_dataset[int(row.parent_idx)]
        assert np.allclose(encode_repair_outfit(restored_items), np.asarray(x_parent), atol=1e-06)

    print('\n========== Ranking Configuration ==========')
    print('Candidate Run:', REPAIR_CANDIDATE_RUN_ID)
    print('Ranking Run:', RANKING_RUN_ID)
    print('Models:', list(REPAIR_MODEL_PATHS))
    print('Ranking queries:', len(ranking_queries))
    print('Total candidate outfits:', ranking_queries['n_candidates'].sum())
    print('Output:', RANKING_DIR)

    def load_repair_model(name):
        checkpoint = torch.load(REPAIR_MODEL_PATHS[name], map_location='cpu', weights_only=False)
        config = checkpoint['config']
        if name == 'M0-E2E':
            assert config['run_id'] == E2E_RUN_ID
            assert config['model'] == 'M0-E2E'
        else:
            assert config['hpo_run_id'] == EXT_RUN_ID
            assert config['parent_run_id'] == E2E_RUN_ID
            assert config['params'] == PL_PARAMS
            assert config['parameter_id'] == PL_PARAMETER_ID
        assert int(checkpoint['epoch_number']) == epochs[name]
        model = PhaseBModelV2(model_config=E2E_CONFIG['model_config'], device=DEVICE, use_relation=name == PL_MODEL)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        return model.to(DEVICE).eval()

    # Candidate Re-encoding and Inference
    @torch.inference_mode()
    def predict_repair_batch(model, features, pads, positions):
        parts = []
        n_samples = len(features)
        for start in range(0, n_samples, REPAIR_BATCH_SIZE):
            end = min(start + REPAIR_BATCH_SIZE, n_samples)
            x = torch.as_tensor(features[start:end], dtype=torch.float32, device=DEVICE)
            pad = torch.as_tensor(pads[start:end], dtype=torch.long, device=DEVICE)
            pos = torch.as_tensor(positions[start:end], dtype=torch.long, device=DEVICE)
            outputs = model(x, pad)
            mask = outputs['valid_mask'].bool()
            b = torch.arange(len(x), device=DEVICE)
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
        prediction_df = pd.concat(parts, ignore_index=True)
        assert len(prediction_df) == n_samples
        assert np.isfinite(prediction_df.to_numpy(dtype=float)).all()
        return prediction_df

    def infer_repair_chunk(model, chunk):
        query_features = []
        query_pads = []
        query_positions = []
        candidate_features = []
        candidate_pads = []
        candidate_positions = []
        candidate_rows = []
        owners = []
        for query_idx, row in enumerate(chunk.itertuples(index=False)):
            query_x = encode_repair_outfit(row.query_items)
            pos = int(row.padded_swap_idx)
            pad = int(row.pad)
            query_features.append(query_x)
            query_pads.append(pad)
            query_positions.append(pos)
            for candidate_idx, candidate_id in enumerate(row.candidate_item_ids):
                candidate_x = query_x.copy()
                candidate_x[pos] = REPAIR_FEATURE_LOOKUP[candidate_id]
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
        before = predict_repair_batch(model, np.stack(query_features), query_pads, query_positions)
        after = predict_repair_batch(model, np.stack(candidate_features), candidate_pads, candidate_positions)
        owners = np.asarray(owners, dtype=int)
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

    def atomic_pickle(df, path):
        temp = path.with_suffix('.pkl.tmp')
        df.to_pickle(temp)
        temp.replace(path)

    def validate_repair_chunk(df, chunk, name):
        expected = [
            (row.query_id, i, item) for row in chunk.itertuples(index=False) for i,
            item in enumerate(row.candidate_item_ids)
        ]
        actual = list(zip(df['query_id'], df['candidate_index'], df['candidate_item_id']))
        assert actual == expected
        assert len(df) == sum(chunk['n_candidates'])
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

    repair_predictions = {}
    for name in REPAIR_MODEL_PATHS:
        print(f'\n========== {name} ==========')
        model_dir = RANKING_DIR / name
        model_dir.mkdir(parents=True, exist_ok=True)
        all_chunks = []
        model = None
        for start in tqdm(range(0, len(ranking_queries), REPAIR_QUERY_CHUNK), desc=f'{name} Candidate Inference'):
            chunk = ranking_queries.iloc[start:start + REPAIR_QUERY_CHUNK]
            if model is None:
                model = load_repair_model(name)
            chunk_result = infer_repair_chunk(model, chunk)
            validate_repair_chunk(chunk_result, chunk, name)

            all_chunks.append(chunk_result)
        model_predictions = pd.concat(all_chunks, ignore_index=True)
        validate_repair_chunk(model_predictions, ranking_queries, name)
        atomic_pickle(model_predictions, model_dir / 'all_predictions.pkl')
        repair_predictions[name] = model_predictions
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()

    m0_predictions = pd.read_pickle(RANKING_DIR / 'M0-E2E' / 'all_predictions.pkl')
    pl_predictions = pd.read_pickle(RANKING_DIR / PL_MODEL / 'all_predictions.pkl')

    # Candidate Ranking
    shared_keys = ['query_id', 'candidate_index', 'candidate_item_id', 'padded_swap_idx', 'is_original']
    assert m0_predictions[shared_keys].equals(pl_predictions[shared_keys])
    ranking_scores = m0_predictions[shared_keys].copy()
    ranking_scores['M0-C'] = m0_predictions['delta_compat']
    ranking_scores['M0-CM'] = m0_predictions['delta_compat'] + m0_predictions['delta_mid']
    ranking_scores['PL-CM'] = pl_predictions['delta_compat'] + pl_predictions['delta_mid']
    ranking_scores['PL-R'] = pl_predictions['delta_relation']
    ranking_scores['PL-CMR'] = REPAIR_WEIGHTS['compatibility'] * pl_predictions['delta_compat'] + REPAIR_WEIGHTS['mid'] * pl_predictions['delta_mid'] + REPAIR_WEIGHTS['relation'] * pl_predictions['delta_relation']

    def cosine_similarity(a, b):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / denominator)

    random_scores = []
    flip_scores = []
    for row in ranking_queries.itertuples(index=False):
        query_id = row.query_id
        query_feature = REPAIR_FEATURE_LOOKUP[row.replacement_item_id]
        seed = int.from_bytes(hashlib.sha256(f'{REPAIR_SEED}|random|{query_id}'.encode()).digest()[:8], 'big')
        rng = np.random.default_rng(seed)
        random_scores.extend(rng.random(len(row.candidate_item_ids)).tolist())
        for candidate_id in row.candidate_item_ids:
            candidate_feature = REPAIR_FEATURE_LOOKUP[candidate_id]
            vf_similarity = cosine_similarity(query_feature[:512], candidate_feature[:512])
            tf_similarity = cosine_similarity(query_feature[512:], candidate_feature[512:])
            flip_scores.append((vf_similarity + tf_similarity) / 2)

    assert len(random_scores) == len(ranking_scores)
    assert len(flip_scores) == len(ranking_scores)
    ranking_scores['Random'] = random_scores
    ranking_scores['FLIP'] = flip_scores
    ranking_scores['M0_predicted_position'] = m0_predictions['predicted_position']
    ranking_scores['PL_predicted_position'] = pl_predictions['predicted_position']
    RANKING_METHODS = ['Random', 'FLIP', 'M0-C', 'M0-CM', 'PL-CM', 'PL-R', 'PL-CMR']
    all_rankings = []
    for method in RANKING_METHODS:
        ranked = ranking_scores[shared_keys + [method]].copy()
        ranked = ranked.rename(columns={method: 'score'})
        ranked['method'] = method
        ranked = ranked.sort_values(['query_id', 'score', 'candidate_index'], ascending=[True, False, True])
        ranked['rank'] = ranked.groupby('query_id').cumcount() + 1
        all_rankings.append(ranked)

    ranking_results = pd.concat(all_rankings, ignore_index=True)
    assert np.isfinite(ranking_results['score']).all()
    assert len(ranking_results) == len(ranking_scores) * len(RANKING_METHODS)
    assert ranking_results.groupby(['method', 'query_id'])['is_original'].sum().eq(1).all()
    rank_counts = ranking_results.groupby(['method', 'query_id'])['rank'].agg(['min', 'max', 'count', 'nunique'])
    assert rank_counts['min'].eq(1).all()
    assert (rank_counts['max'] == rank_counts['count']).all()
    assert (rank_counts['nunique'] == rank_counts['count']).all()
    atomic_pickle(ranking_scores, RANKING_DIR / 'ranking_scores.pkl')
    atomic_pickle(ranking_results, RANKING_DIR / 'ranking_results.pkl')
    ranking_results.to_csv(RANKING_DIR / 'ranking_results.csv', index=False)
    example_query = ranking_queries.iloc[0]['query_id']
    print('========== Candidate Ranking Example ==========')
    print('Query:', example_query)
    display(ranking_results[(ranking_results['query_id'] == example_query) & (ranking_results['rank'] <= 3)][[
        'method',
        'rank',
        'candidate_item_id',
        'score',
        'is_original'
    ]].round(6))
    print('\n========== Ranking Statistics ==========')
    display(ranking_results.groupby('method').agg(
        queries=('query_id', 'nunique'),
        candidates=('candidate_item_id', 'count')
    ))
    print('\nRanking directory:', RANKING_DIR)

    state.DEVICE = DEVICE
    state.E2E_CONFIG = E2E_CONFIG
    state.E2E_RUN_ID = E2E_RUN_ID
    state.EXT_RUN_ID = EXT_RUN_ID
    state.PL_PARAMS = PL_PARAMS
    state.PhaseBModelV2 = PhaseBModelV2
    state.RANKING_DIR = RANKING_DIR
    state.RANKING_RUN_ID = RANKING_RUN_ID
    state.REPAIR_MODEL_PATHS = REPAIR_MODEL_PATHS
    state.encode_repair_outfit = encode_repair_outfit
