"""評估Oracle與端到端修復。"""


def run(state):
    from pathlib import Path
    import config as cfg
    from IPython.display import display
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from tqdm.auto import tqdm

    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    TEST_CANDIDATE_DIR = state.TEST_CANDIDATE_DIR
    TEST_CANDIDATE_RUN_ID = state.TEST_CANDIDATE_RUN_ID
    TEST_RANKING_DIR = state.TEST_RANKING_DIR
    TEST_RANKING_RUN_ID = state.TEST_RANKING_RUN_ID
    TEST_REPAIR_EVAL_DIR = state.TEST_REPAIR_EVAL_DIR
    TEST_REPAIR_FEATURE_LOOKUP = state.TEST_REPAIR_FEATURE_LOOKUP
    TEST_RUN_ID = state.TEST_RUN_ID
    training = state.training

    # Oracle and End-to-End Repair Evaluation
    TEST_REPAIR_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    def read_repair_eval_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def repair_eval_sha(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    def save_repair_eval_pickle(df, path):
        path = Path(path)
        temp = path.with_suffix('.pkl.tmp')
        df.to_pickle(temp)
        temp.replace(path)

    def save_repair_eval_json(path, data):
        path = Path(path)
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(path)

    ranking_config = read_repair_eval_json(TEST_RANKING_DIR / 'config.json')
    inference_manifest = read_repair_eval_json(TEST_RANKING_DIR / 'inference_manifest.json')
    assert ranking_config['split'] == 'test'
    assert inference_manifest['ranking_run_id'] == TEST_RANKING_RUN_ID
    assert inference_manifest['config_sha256'] == repair_eval_sha(TEST_RANKING_DIR / 'config.json')
    assert ranking_config['ranking_weights'] == cfg.REPAIR_WEIGHTS
    TEST_REPAIR_WEIGHTS = ranking_config['ranking_weights']
    TEST_REPAIR_SEED = int(ranking_config['seed'])
    candidate_path = TEST_CANDIDATE_DIR / 'test_candidates.pkl'
    assert repair_eval_sha(candidate_path) == ranking_config['candidate_sha256']
    test_repair_candidates = pd.read_pickle(candidate_path)
    test_ranking_queries = test_repair_candidates[test_repair_candidates['rank_evaluable']].sort_values('swapped_idx').reset_index(drop=True)
    N_TEST_QUERIES = len(test_ranking_queries)
    N_TEST_CANDIDATES = int(test_ranking_queries['n_candidates'].sum())
    assert N_TEST_QUERIES == 12733
    assert N_TEST_CANDIDATES == 253998
    prediction_lookup = {}
    for model_info in inference_manifest['models']:
        name = model_info['model']
        prediction_path = TEST_RANKING_DIR / name / 'all_predictions.pkl'
        assert repair_eval_sha(prediction_path) == model_info['prediction_sha256']
        prediction_lookup[name] = pd.read_pickle(prediction_path)

    m0_test_predictions = prediction_lookup['M0-E2E']
    pl_test_predictions = prediction_lookup[PL_MODEL]
    assert len(m0_test_predictions) == N_TEST_CANDIDATES
    assert len(pl_test_predictions) == N_TEST_CANDIDATES
    shared_keys = ['query_id', 'candidate_index', 'candidate_item_id', 'padded_swap_idx', 'is_original']
    assert m0_test_predictions[shared_keys].equals(pl_test_predictions[shared_keys])
    expected_candidates = [
        (row.query_id, i, item) for row in test_ranking_queries.itertuples(index=False) for i,
        item in enumerate(row.candidate_item_ids)
    ]
    actual_candidates = list(zip(
        m0_test_predictions['query_id'],
        m0_test_predictions['candidate_index'],
        m0_test_predictions['candidate_item_id']
    ))
    assert actual_candidates == expected_candidates
    test_ranking_scores = m0_test_predictions[shared_keys].copy()
    test_ranking_scores['M0-C'] = m0_test_predictions['delta_compat']
    test_ranking_scores['M0-CM'] = m0_test_predictions['delta_compat'] + m0_test_predictions['delta_mid']
    test_ranking_scores['PL-CM'] = pl_test_predictions['delta_compat'] + pl_test_predictions['delta_mid']
    test_ranking_scores['PL-R'] = pl_test_predictions['delta_relation']
    test_ranking_scores['PL-CMR'] = TEST_REPAIR_WEIGHTS['compatibility'] * pl_test_predictions['delta_compat'] + TEST_REPAIR_WEIGHTS['mid'] * pl_test_predictions['delta_mid'] + TEST_REPAIR_WEIGHTS['relation'] * pl_test_predictions['delta_relation']
    required_ids = set()
    for row in test_ranking_queries.itertuples(index=False):
        required_ids.add(row.replacement_item_id)
        required_ids.update(row.candidate_item_ids)

    if required_ids <= set(TEST_REPAIR_FEATURE_LOOKUP):
        flip_feature_lookup = TEST_REPAIR_FEATURE_LOOKUP
    else:
        feature_dir = PROJECT_ROOT / 'features/flip' / training["FEATURE_CACHE_KEY"] / 'merged'
        prefix = 'vit_base_patch32_224_FLIP'
        feature_ids_path = feature_dir / f'{prefix}_item_ids'
        candidate_manifest = read_repair_eval_json(TEST_CANDIDATE_DIR / 'manifest.json')
        assert repair_eval_sha(feature_ids_path) == candidate_manifest['config']['source_sha256']['feature_ids']
        feature_ids = list(map(str, read_repair_eval_json(feature_ids_path)))
        feature_index = {item: i for i, item in enumerate(feature_ids)}
        assert required_ids <= set(feature_index)
        vf = np.load(feature_dir / f'{prefix}_vf.npy', mmap_mode='r')
        tf = np.load(feature_dir / f'{prefix}_tf.npy', mmap_mode='r')
        assert vf.shape == tf.shape
        assert vf.shape == (len(feature_ids), 512)
        required_ids = sorted(required_ids)
        indices = np.asarray([feature_index[item] for item in required_ids], dtype=np.int64)
        flip_features = np.concatenate(
            [np.asarray(vf[indices], dtype=np.float32), np.asarray(tf[indices], dtype=np.float32)],
            axis=1
        )
        assert np.isfinite(flip_features).all()
        flip_feature_lookup = {item: flip_features[i] for i, item in enumerate(required_ids)}

    def test_cosine_similarity(a, b):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / denominator)

    random_scores = []
    flip_scores = []
    for row in tqdm(
        test_ranking_queries.itertuples(index=False),
        total=N_TEST_QUERIES,
        desc='Random and FLIP Ranking'
    ):
        seed = int.from_bytes(
            hashlib.sha256(f'{TEST_REPAIR_SEED}|random|{row.query_id}'.encode()).digest()[:8],
            'big'
        )
        rng = np.random.default_rng(seed)
        random_scores.extend(rng.random(len(row.candidate_item_ids)).tolist())
        query_feature = flip_feature_lookup[row.replacement_item_id]
        for candidate_id in row.candidate_item_ids:
            candidate_feature = flip_feature_lookup[candidate_id]
            vf_similarity = test_cosine_similarity(query_feature[:512], candidate_feature[:512])
            tf_similarity = test_cosine_similarity(query_feature[512:], candidate_feature[512:])
            flip_scores.append((vf_similarity + tf_similarity) / 2)

    assert len(random_scores) == N_TEST_CANDIDATES
    assert len(flip_scores) == N_TEST_CANDIDATES
    test_ranking_scores['Random'] = random_scores
    test_ranking_scores['FLIP'] = flip_scores
    test_ranking_scores['M0_predicted_position'] = m0_test_predictions['predicted_position']
    test_ranking_scores['PL_predicted_position'] = pl_test_predictions['predicted_position']
    RANKING_METHODS = ['Random', 'FLIP', 'M0-C', 'M0-CM', 'PL-CM', 'PL-R', 'PL-CMR']
    assert np.isfinite(test_ranking_scores[RANKING_METHODS].to_numpy(dtype=float)).all()
    all_rankings = []
    for method in tqdm(RANKING_METHODS, desc='Generating Test Rankings'):
        ranked = test_ranking_scores[shared_keys + [method]].copy()
        ranked = ranked.rename(columns={method: 'score'})
        ranked['method'] = method
        ranked = ranked.sort_values(['query_id', 'score', 'candidate_index'], ascending=[True, False, True])
        ranked['rank'] = ranked.groupby('query_id').cumcount() + 1
        all_rankings.append(ranked)

    test_ranking_results = pd.concat(all_rankings, ignore_index=True)
    assert len(test_ranking_results) == N_TEST_CANDIDATES * len(RANKING_METHODS)
    assert not test_ranking_results.duplicated(['method', 'query_id', 'candidate_index']).any()
    assert test_ranking_results.groupby(['method', 'query_id'])['is_original'].sum().eq(1).all()
    rank_counts = test_ranking_results.groupby(['method', 'query_id'])['rank'].agg(['min', 'max', 'count', 'nunique'])
    assert rank_counts['min'].eq(1).all()
    assert (rank_counts['max'] == rank_counts['count']).all()
    assert (rank_counts['nunique'] == rank_counts['count']).all()
    save_repair_eval_pickle(test_ranking_scores, TEST_RANKING_DIR / 'ranking_scores.pkl')
    save_repair_eval_pickle(test_ranking_results, TEST_RANKING_DIR / 'ranking_results.pkl')
    localization_columns = ['M0_predicted_position', 'PL_predicted_position']
    assert test_ranking_scores.groupby('query_id')[localization_columns].nunique().eq(1).all().all()
    test_localization_df = test_ranking_scores[[
        'query_id',
        'padded_swap_idx',
        'M0_predicted_position',
        'PL_predicted_position'
    ]].drop_duplicates(subset='query_id').copy()
    assert len(test_localization_df) == N_TEST_QUERIES
    test_localization_df['M0_correct'] = test_localization_df['M0_predicted_position'] == test_localization_df['padded_swap_idx']
    test_localization_df['PL_correct'] = test_localization_df['PL_predicted_position'] == test_localization_df['padded_swap_idx']
    test_repair_localization_summary = pd.DataFrame({
        'model': ['M0-E2E', PL_MODEL],
        'n_queries': [N_TEST_QUERIES, N_TEST_QUERIES],
        'correct': [test_localization_df['M0_correct'].sum(), test_localization_df['PL_correct'].sum()],
        'localization': [test_localization_df['M0_correct'].mean(), test_localization_df['PL_correct'].mean()]
    })
    print('\n========== Localization on Rankable Queries ==========')
    display(test_repair_localization_summary.round(6))
    ground_truth_ranks = test_ranking_results[test_ranking_results['is_original']].copy()
    assert len(ground_truth_ranks) == N_TEST_QUERIES * len(RANKING_METHODS)
    query_info = test_ranking_queries[[
        'query_id',
        'parent_idx',
        'swapped_idx',
        'parent_sample_id',
        'original_item_id',
        'n_candidates',
        'padded_swap_idx',
        'category_name'
    ]].copy()
    test_recovery_df = ground_truth_ranks.merge(
        query_info,
        on=['query_id', 'padded_swap_idx'],
        validate='many_to_one'
    )
    assert (test_recovery_df['candidate_item_id'] == test_recovery_df['original_item_id']).all()
    assert test_recovery_df['rank'].ge(1).all()
    assert (test_recovery_df['rank'] <= test_recovery_df['n_candidates']).all()
    test_recovery_df = test_recovery_df.merge(
        test_localization_df,
        on=['query_id', 'padded_swap_idx'],
        validate='many_to_one'
    )
    assert len(test_recovery_df) == N_TEST_QUERIES * len(RANKING_METHODS)
    test_recovery_df['localizer'] = np.where(test_recovery_df['method'].str.startswith('PL-'), PL_MODEL, 'M0-E2E')
    test_recovery_df['localization_correct'] = np.where(
        test_recovery_df['localizer'] == PL_MODEL,
        test_recovery_df['PL_correct'],
        test_recovery_df['M0_correct']
    )
    test_recovery_df['oracle_rank'] = test_recovery_df['rank'].astype(float)
    test_recovery_df['e2e_rank'] = np.where(
        test_recovery_df['localization_correct'],
        test_recovery_df['oracle_rank'],
        np.inf
    )
    test_recovery_df['shared_e2e_rank'] = np.where(
        test_recovery_df['M0_correct'],
        test_recovery_df['oracle_rank'],
        np.inf
    )
    METRIC_COLS = ['Recall@1', 'Recall@5', 'Recall@10', 'MRR']

    def calculate_test_recovery_metrics(ranks):
        ranks = np.asarray(ranks, dtype=float)
        assert len(ranks) > 0
        assert np.all(ranks >= 1)
        return {
            'Recall@1': float((ranks <= 1).mean()),
            'Recall@5': float((ranks <= 5).mean()),
            'Recall@10': float((ranks <= 10).mean()),
            'MRR': float((1.0 / ranks).mean())
        }

    def evaluate_test_recovery(df):
        rows = []
        evaluation_types = {'Oracle': 'oracle_rank', 'E2E': 'e2e_rank', 'E2E-Shared-M0': 'shared_e2e_rank'}
        for method in RANKING_METHODS:
            group = df[df['method'] == method]
            for evaluation, rank_col in evaluation_types.items():
                rows.append({
                    'method': method,
                    'evaluation': evaluation,
                    'n_queries': len(group),
                    **calculate_test_recovery_metrics(group[rank_col])
                })
        return pd.DataFrame(rows)

    test_recovery_metrics = evaluate_test_recovery(test_recovery_df)
    test_oracle_results = test_recovery_metrics[test_recovery_metrics['evaluation'] == 'Oracle'].reset_index(drop=True)
    test_e2e_results = test_recovery_metrics[test_recovery_metrics['evaluation'] == 'E2E'].reset_index(drop=True)
    test_shared_e2e_results = test_recovery_metrics[test_recovery_metrics['evaluation'] == 'E2E-Shared-M0'].reset_index(drop=True)
    assert len(test_recovery_metrics) == 21
    assert test_recovery_metrics['n_queries'].eq(N_TEST_QUERIES).all()
    assert (test_oracle_results[METRIC_COLS].to_numpy() >= test_e2e_results[METRIC_COLS].to_numpy()).all()
    assert (test_oracle_results[METRIC_COLS].to_numpy() >= test_shared_e2e_results[METRIC_COLS].to_numpy()).all()
    assert (test_recovery_metrics['Recall@1'] <= test_recovery_metrics['Recall@5']).all()
    assert (test_recovery_metrics['Recall@5'] <= test_recovery_metrics['Recall@10']).all()
    assert test_recovery_metrics[METRIC_COLS].ge(0).all().all()
    assert test_recovery_metrics[METRIC_COLS].le(1).all().all()
    print('\n========== Oracle Recovery ==========')
    display(test_oracle_results.drop(columns='evaluation').round(6))
    print('\n========== End-to-End Recovery ==========')
    display(test_e2e_results.drop(columns='evaluation').round(6))
    print('\n========== Shared M0 Localization Recovery ==========')
    display(test_shared_e2e_results.drop(columns='evaluation').round(6))
    comparisons = [
        ('MID Ranking Contribution', 'M0-C', 'M0-CM'),
        ('Relation Learning Contribution', 'M0-CM', 'PL-CM'),
        ('Relation Ranking Contribution', 'PL-CM', 'PL-CMR'),
        ('Overall Contribution', 'M0-CM', 'PL-CMR')
    ]
    contribution_rows = []
    for evaluation in ['Oracle', 'E2E', 'E2E-Shared-M0']:
        table = test_recovery_metrics[test_recovery_metrics['evaluation'] == evaluation].set_index('method')
        for label, baseline, proposed in comparisons:
            result = {'evaluation': evaluation, 'contribution': label, 'baseline': baseline, 'proposed': proposed}
            for metric in METRIC_COLS:
                result[f'{metric}_delta_pp'] = (table.loc[proposed, metric] - table.loc[baseline, metric]) * 100
            contribution_rows.append(result)

    test_contribution_df = pd.DataFrame(contribution_rows)
    print('\n========== Recovery Contributions ==========')
    display(test_contribution_df.round(4))
    test_full_pool_df = test_recovery_df[test_recovery_df['n_candidates'] == 20].copy()
    assert test_full_pool_df['query_id'].nunique() == 12670
    test_full_pool_metrics = evaluate_test_recovery(test_full_pool_df)
    print('\n========== Full 20-Candidate Evaluation ==========')
    print('Full candidate queries:', test_full_pool_df['query_id'].nunique())
    display(test_full_pool_metrics[test_full_pool_metrics['evaluation'].isin(['Oracle', 'E2E'])].round(6))
    example_query = test_ranking_queries.iloc[0]['query_id']
    print('\n========== Top-3 Recommendation Example ==========')
    print('Query:', example_query)
    display(test_ranking_results[(test_ranking_results['query_id'] == example_query) & (test_ranking_results['rank'] <= 3)][[
        'method',
        'rank',
        'candidate_item_id',
        'score',
        'is_original'
    ]].round(6))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    colors = ['#9CA3AF', '#9CA3AF', '#4C78A8', '#4C78A8', '#009E80', '#009E80', '#007A60']
    max_r1 = max(test_oracle_results['Recall@1'].max(), test_e2e_results['Recall@1'].max()) * 100
    ylim = max(10, max_r1 * 1.2)
    for ax, table, title in zip(
        axes,
        [test_oracle_results, test_e2e_results],
        ['Oracle Recovery', 'Localization-Gated End-to-End Recovery']
    ):
        values = table['Recall@1'].to_numpy() * 100
        bars = ax.bar(table['method'], values, color=colors)
        ax.bar_label(bars, fmt='%.2f%%', padding=3, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel('Recall@1 (%)')
        ax.set_ylim(0, ylim)
        ax.tick_params(axis='x', rotation=35)
        ax.grid(axis='y', alpha=0.2)

    fig.suptitle('Final Held-out Test: Outfit Repair Performance', fontsize=15)
    plt.tight_layout()
    plt.savefig(TEST_REPAIR_EVAL_DIR / 'test_repair_recall_at_1.png', dpi=200, bbox_inches='tight')
    plt.savefig(TEST_REPAIR_EVAL_DIR / 'test_repair_recall_at_1.svg', bbox_inches='tight')
    plt.close()
    plt.close(fig)
    outputs = {
        'oracle_recovery.csv': test_oracle_results,
        'e2e_recovery.csv': test_e2e_results,
        'shared_localization_recovery.csv': test_shared_e2e_results,
        'recovery_metrics.csv': test_recovery_metrics,
        'recovery_contributions.csv': test_contribution_df,
        'full_pool_metrics.csv': test_full_pool_metrics,
        'localization_summary.csv': test_repair_localization_summary,
        'per_query_recovery.csv': test_recovery_df
    }
    for filename, dataframe in outputs.items():
        path = TEST_REPAIR_EVAL_DIR / filename
        temp = path.with_suffix('.csv.tmp')
        dataframe.to_csv(temp, index=False)
        temp.replace(path)

    save_repair_eval_pickle(test_recovery_df, TEST_REPAIR_EVAL_DIR / 'per_query_recovery.pkl')
    save_repair_eval_json(
        TEST_REPAIR_EVAL_DIR / 'evaluation_manifest.json',
        {
            'test_run_id': TEST_RUN_ID,
            'candidate_run_id': TEST_CANDIDATE_RUN_ID,
            'ranking_run_id': TEST_RANKING_RUN_ID,
            'n_original_queries': len(test_repair_candidates),
            'n_rankable_queries': N_TEST_QUERIES,
            'n_candidates': N_TEST_CANDIDATES,
            'n_methods': len(RANKING_METHODS),
            'methods': RANKING_METHODS,
            'e2e_definition': 'oracle_candidate_rank_gated_by_localization',
            'shared_localizer': 'M0-E2E',
            'inference_manifest_sha256': repair_eval_sha(TEST_RANKING_DIR / 'inference_manifest.json'),
            'ranking_scores_sha256': repair_eval_sha(TEST_RANKING_DIR / 'ranking_scores.pkl'),
            'ranking_results_sha256': repair_eval_sha(TEST_RANKING_DIR / 'ranking_results.pkl'),
            'per_query_recovery_sha256': repair_eval_sha(TEST_REPAIR_EVAL_DIR / 'per_query_recovery.pkl')
        }
    )
    print('\n========== Final Repair Evaluation Completed ==========')
    print('Test Run ID:', TEST_RUN_ID)
    print('Candidate Run ID:', TEST_CANDIDATE_RUN_ID)
    print('Ranking Run ID:', TEST_RANKING_RUN_ID)
    print('Evaluated queries:', N_TEST_QUERIES)
    print('Candidate outfits:', N_TEST_CANDIDATES)
    print('Ranking methods:', len(RANKING_METHODS))
    print('Ranking records:', len(test_ranking_results))
    print('Per-query recovery records:', len(test_recovery_df))
    print('Output:', TEST_REPAIR_EVAL_DIR)

