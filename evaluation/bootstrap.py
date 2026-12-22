"""配對Bootstrap。"""


def run(state):
    from pathlib import Path
    from IPython.display import display
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from tqdm.auto import tqdm

    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    TEST_CANDIDATE_RUN_ID = state.TEST_CANDIDATE_RUN_ID
    TEST_RANKING_RUN_ID = state.TEST_RANKING_RUN_ID

    TEST_RUN_ID = FINAL_TEST_RUN_ID
    FINAL_TEST_DIR = PROJECT_ROOT / 'results/final_test' / TEST_RUN_ID
    TEST_RANKING_DIR = FINAL_TEST_DIR / 'repair' / TEST_CANDIDATE_RUN_ID / 'ranking' / TEST_RANKING_RUN_ID
    TEST_REPAIR_EVAL_DIR = TEST_RANKING_DIR / 'evaluation'
    N_BOOTSTRAP = 5000
    BOOTSTRAP_SEED = 42
    CONFIDENCE_LEVEL = 0.95

    # Paired Bootstrap Statistical Analysis
    N_CORE_COMPARISONS = 4

    def bootstrap_read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def bootstrap_sha(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
                h.update(chunk)
        return h.hexdigest()

    def bootstrap_save_json(path, data):
        path = Path(path)
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(path)

    ranking_config = bootstrap_read_json(TEST_RANKING_DIR / 'config.json')
    evaluation_manifest = bootstrap_read_json(TEST_REPAIR_EVAL_DIR / 'evaluation_manifest.json')
    assert evaluation_manifest['test_run_id'] == TEST_RUN_ID
    assert evaluation_manifest['ranking_run_id'] == TEST_RANKING_RUN_ID
    recovery_path = TEST_REPAIR_EVAL_DIR / 'per_query_recovery.pkl'
    assert bootstrap_sha(recovery_path) == evaluation_manifest['per_query_recovery_sha256']
    bootstrap_recovery_df = pd.read_pickle(recovery_path)
    assert len(bootstrap_recovery_df) == 89131
    assert bootstrap_recovery_df['query_id'].nunique() == 12733
    assert not bootstrap_recovery_df.duplicated(['method', 'query_id']).any()
    localization_pairs_path = FINAL_TEST_DIR / 'test_single_swap_pairs.csv'
    bootstrap_loc_pairs = pd.read_csv(localization_pairs_path).sort_values('swapped_idx').reset_index(drop=True)
    assert len(bootstrap_loc_pairs) == 12735
    assert bootstrap_loc_pairs['swapped_idx'].is_unique
    loc_indices = bootstrap_loc_pairs['swapped_idx'].to_numpy(dtype=int)
    true_positions = bootstrap_loc_pairs['padded_swap_idx'].to_numpy(dtype=int)
    localization_predictions = {}
    for name in ['M0-E2E', PL_MODEL]:
        prediction_path = FINAL_TEST_DIR / 'predictions' / f'{name}_best.npz'
        assert bootstrap_sha(prediction_path) == ranking_config['test_prediction_sha256'][name]
        with np.load(prediction_path, allow_pickle=False) as data:
            assert np.array_equal(data['outfit_indices'], np.arange(59070))
            probabilities = data['mid_prob'][loc_indices]
            valid_mask = data['valid_mask'][loc_indices].astype(bool)
            assert valid_mask[np.arange(len(loc_indices)), true_positions].all()
            predicted_positions = np.where(valid_mask, probabilities, -np.inf).argmax(axis=1)
        localization_predictions[name] = (predicted_positions == true_positions).astype(np.float64)

    print('\n========== Original Localization ==========')
    display(pd.DataFrame({
        'model': ['M0-E2E', PL_MODEL],
        'n_queries': [len(loc_indices), len(loc_indices)],
        'correct': [localization_predictions['M0-E2E'].sum(), localization_predictions[PL_MODEL].sum()],
        'localization': [localization_predictions['M0-E2E'].mean(), localization_predictions[PL_MODEL].mean()]
    }).round(6))
    RANKING_METHODS = ['Random', 'FLIP', 'M0-C', 'M0-CM', 'PL-CM', 'PL-R', 'PL-CMR']
    assert set(bootstrap_recovery_df['method']) == set(RANKING_METHODS)
    reference_queries = bootstrap_recovery_df[bootstrap_recovery_df['method'] == 'M0-CM'].sort_values('swapped_idx').reset_index(drop=True)
    query_ids = reference_queries['query_id'].tolist()
    assert len(query_ids) == 12733
    recovery_by_method = {}
    for method in RANKING_METHODS:
        group = bootstrap_recovery_df[bootstrap_recovery_df['method'] == method].set_index('query_id').loc[query_ids].reset_index()
        assert len(group) == len(query_ids)
        assert group['query_id'].tolist() == query_ids
        assert np.array_equal(group['parent_idx'].to_numpy(), reference_queries['parent_idx'].to_numpy())
        for col in ['oracle_rank', 'e2e_rank', 'shared_e2e_rank']:
            ranks = group[col].to_numpy(dtype=float)
            assert not np.isnan(ranks).any()
            assert np.all(ranks >= 1)
        recovery_by_method[method] = group

    def rank_to_metric(ranks, metric):
        ranks = np.asarray(ranks, dtype=np.float64)
        if metric == 'MRR':
            return 1.0 / ranks
        if metric.startswith('Recall@'):
            k = int(metric.split('@')[1])
            return (ranks <= k).astype(np.float64)
        raise ValueError(metric)

    METRICS = ['Recall@1', 'Recall@5', 'Recall@10', 'MRR']
    EVALUATION_TYPES = {'Oracle': 'oracle_rank', 'E2E': 'e2e_rank', 'E2E-Shared-M0': 'shared_e2e_rank'}
    COMPARISONS = [
        ('MID Ranking Contribution', 'M0-C', 'M0-CM'),
        ('Relation Learning Contribution', 'M0-CM', 'PL-CM'),
        ('Relation Ranking Contribution', 'PL-CM', 'PL-CMR'),
        ('Overall Contribution', 'M0-CM', 'PL-CMR')
    ]

    def paired_cluster_bootstrap(parent_ids, comparisons, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
        parent_ids = np.asarray(parent_ids)
        cluster_indices, unique_parents = pd.factorize(parent_ids, sort=True)
        assert np.all(cluster_indices >= 0)
        n_clusters = len(unique_parents)
        n_cases = len(parent_ids)
        assert n_clusters > 1
        baseline_values = np.column_stack([item['baseline_values'] for item in comparisons])
        proposed_values = np.column_stack([item['proposed_values'] for item in comparisons])
        assert baseline_values.shape == proposed_values.shape == (n_cases, len(comparisons))
        assert np.isfinite(baseline_values).all()
        assert np.isfinite(proposed_values).all()
        differences = proposed_values - baseline_values
        cluster_sums = np.zeros((n_clusters, len(comparisons)), dtype=np.float64)
        np.add.at(cluster_sums, cluster_indices, differences)
        cluster_counts = np.bincount(cluster_indices, minlength=n_clusters).astype(np.float64)
        rng = np.random.default_rng(seed)
        distributions = np.zeros((n_bootstrap, len(comparisons)), dtype=np.float64)
        batch_size = 32
        for start in tqdm(range(0, n_bootstrap, batch_size), desc='Paired Cluster Bootstrap'):
            end = min(start + batch_size, n_bootstrap)
            weights = np.empty((end - start, n_clusters), dtype=np.float64)
            for i in range(end - start):
                sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
                weights[i] = np.bincount(sampled_clusters, minlength=n_clusters)
            denominator = weights @ cluster_counts
            distributions[start:end] = weights @ cluster_sums / denominator[:, None]
        alpha = 1 - CONFIDENCE_LEVEL
        ci_lower, ci_upper = np.quantile(distributions, [alpha / 2, 1 - alpha / 2], axis=0)
        adjusted_alpha = alpha / N_CORE_COMPARISONS
        adjusted_lower, adjusted_upper = np.quantile(
            distributions,
            [adjusted_alpha / 2, 1 - adjusted_alpha / 2],
            axis=0
        )
        result_rows = []
        for i, comparison in enumerate(comparisons):
            baseline = baseline_values[:, i].mean()
            proposed = proposed_values[:, i].mean()
            delta = proposed - baseline
            if ci_lower[i] > 0:
                conclusion = 'positive'
            elif ci_upper[i] < 0:
                conclusion = 'negative'
            else:
                conclusion = 'inconclusive'
            result_rows.append({
                'evaluation': comparison['evaluation'],
                'contribution': comparison['contribution'],
                'metric': comparison['metric'],
                'baseline': comparison['baseline'],
                'proposed': comparison['proposed'],
                'n_cases': n_cases,
                'n_parent_clusters': n_clusters,
                'baseline_value': baseline,
                'proposed_value': proposed,
                'delta_pp': delta * 100,
                'ci_lower_pp': ci_lower[i] * 100,
                'ci_upper_pp': ci_upper[i] * 100,
                'ci_conclusion': conclusion,
                'core_comparison': comparison['core_comparison'],
                'adjusted_ci_lower_pp': adjusted_lower[i] * 100 if comparison['core_comparison'] else np.nan,
                'adjusted_ci_upper_pp': adjusted_upper[i] * 100 if comparison['core_comparison'] else np.nan
            })
        return (pd.DataFrame(result_rows), distributions)

    localization_comparisons = [{
        'evaluation': 'Diagnosis',
        'contribution': 'Localization Contribution',
        'metric': 'Localization',
        'baseline': 'M0-E2E',
        'proposed': PL_MODEL,
        'core_comparison': True,
        'baseline_values': localization_predictions['M0-E2E'],
        'proposed_values': localization_predictions[PL_MODEL]
    }]
    localization_bootstrap_df, localization_distributions = paired_cluster_bootstrap(
        parent_ids=bootstrap_loc_pairs['parent_idx'],
        comparisons=localization_comparisons,
        seed=BOOTSTRAP_SEED
    )
    print('\n========== Localization Bootstrap ==========')
    display(localization_bootstrap_df[[
        'n_cases',
        'n_parent_clusters',
        'baseline_value',
        'proposed_value',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'ci_conclusion'
    ]].round(4))
    recovery_comparisons = []
    for evaluation, rank_col in EVALUATION_TYPES.items():
        for contribution, baseline, proposed in COMPARISONS:
            for metric in METRICS:
                is_core = metric == 'Recall@1' and (contribution == 'Overall Contribution' and evaluation in ['Oracle', 'E2E'] or (contribution == 'Relation Ranking Contribution' and evaluation == 'Oracle'))
                recovery_comparisons.append({
                    'evaluation': evaluation,
                    'contribution': contribution,
                    'metric': metric,
                    'baseline': baseline,
                    'proposed': proposed,
                    'core_comparison': is_core,
                    'baseline_values': rank_to_metric(recovery_by_method[baseline][rank_col], metric),
                    'proposed_values': rank_to_metric(recovery_by_method[proposed][rank_col], metric)
                })

    recovery_bootstrap_df, recovery_distributions = paired_cluster_bootstrap(
        parent_ids=reference_queries['parent_idx'],
        comparisons=recovery_comparisons,
        seed=BOOTSTRAP_SEED + 1
    )
    test_bootstrap_results = pd.concat([localization_bootstrap_df, recovery_bootstrap_df], ignore_index=True)
    assert len(test_bootstrap_results) == 49
    assert test_bootstrap_results['core_comparison'].sum() == N_CORE_COMPARISONS
    test_bootstrap_results['ci_excludes_zero'] = (test_bootstrap_results['ci_lower_pp'] > 0) | (test_bootstrap_results['ci_upper_pp'] < 0)
    test_bootstrap_results['adjusted_ci_excludes_zero'] = ((test_bootstrap_results['adjusted_ci_lower_pp'] > 0) | (test_bootstrap_results['adjusted_ci_upper_pp'] < 0)).astype('boolean')
    test_bootstrap_results.loc[~test_bootstrap_results['core_comparison'], 'adjusted_ci_excludes_zero'] = pd.NA
    print('\n========== Recall@1 Bootstrap Contributions ==========')
    display(test_bootstrap_results[test_bootstrap_results['metric'] == 'Recall@1'][[
        'evaluation',
        'contribution',
        'baseline',
        'proposed',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'ci_conclusion'
    ]].round(4))
    print('\n========== Overall Method Contributions ==========')
    display(test_bootstrap_results[test_bootstrap_results['contribution'] == 'Overall Contribution'][[
        'evaluation',
        'metric',
        'baseline_value',
        'proposed_value',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'ci_conclusion'
    ]].round(4))
    core_results = test_bootstrap_results[test_bootstrap_results['core_comparison']].copy()
    print('\n========== Core Bootstrap Comparisons ==========')
    display(core_results[[
        'evaluation',
        'contribution',
        'metric',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'adjusted_ci_lower_pp',
        'adjusted_ci_upper_pp',
        'adjusted_ci_excludes_zero'
    ]].round(4))
    bootstrap_config = {
        'test_run_id': TEST_RUN_ID,
        'candidate_run_id': TEST_CANDIDATE_RUN_ID,
        'ranking_run_id': TEST_RANKING_RUN_ID,
        'n_bootstrap': N_BOOTSTRAP,
        'seed': BOOTSTRAP_SEED,
        'confidence_level': CONFIDENCE_LEVEL,
        'resampling_unit': 'parent_outfit',
        'paired': True,
        'ci_method': 'percentile',
        'core_comparison_adjustment': 'bonferroni',
        'n_core_comparisons': N_CORE_COMPARISONS,
        'core_selection': 'posthoc_research_focused',
        'source_sha256': {
            'recovery': bootstrap_sha(recovery_path),
            'localization_pairs': bootstrap_sha(localization_pairs_path),
            'ranking_config': bootstrap_sha(TEST_RANKING_DIR / 'config.json')
        }
    }
    BOOTSTRAP_RUN_ID = hashlib.sha256(json.dumps(bootstrap_config, sort_keys=True).encode()).hexdigest()[:16]
    TEST_BOOTSTRAP_DIR = FINAL_TEST_DIR / 'bootstrap' / BOOTSTRAP_RUN_ID
    TEST_BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = core_results.copy()
    plot_df['label'] = [
        f'Localization: {PL_MODEL} vs. M0',
        'Oracle R@1: PL-CMR vs. PL-CM',
        'Oracle R@1: PL-CMR vs. M0-CM',
        'E2E R@1: PL-CMR vs. M0-CM'
    ]
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, row in plot_df.iterrows():
        color = '#009E80' if row['adjusted_ci_lower_pp'] > 0 else '#9CA3AF'
        ax.hlines(y=i, xmin=row['adjusted_ci_lower_pp'], xmax=row['adjusted_ci_upper_pp'], color=color, linewidth=2)
        ax.scatter(row['delta_pp'], i, color=color, s=55, zorder=3)
        ax.annotate(
            f"{row['delta_pp']:+.2f} pp",
            (row['adjusted_ci_upper_pp'], i),
            xytext=(7, 0),
            textcoords='offset points',
            va='center',
            fontsize=9
        )

    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(range(len(plot_df)), plot_df['label'])
    ax.set_xlabel('Performance Improvement (Percentage Points)')
    ax.set_title('Paired Parent-level Bootstrap\nBonferroni-adjusted Confidence Intervals')
    ax.margins(x=0.18)
    ax.grid(axis='x', alpha=0.2)
    plt.tight_layout()
    plt.savefig(TEST_BOOTSTRAP_DIR / 'bootstrap_core_contributions.png', dpi=200, bbox_inches='tight')
    plt.savefig(TEST_BOOTSTRAP_DIR / 'bootstrap_core_contributions.svg', bbox_inches='tight')
    plt.close()
    plt.close(fig)
    test_bootstrap_results.to_csv(TEST_BOOTSTRAP_DIR / 'bootstrap_results.csv', index=False)
    core_results.to_csv(TEST_BOOTSTRAP_DIR / 'bootstrap_core_comparisons.csv', index=False)
    np.savez_compressed(
        TEST_BOOTSTRAP_DIR / 'bootstrap_distributions.npz',
        localization=localization_distributions,
        recovery=recovery_distributions
    )
    bootstrap_save_json(TEST_BOOTSTRAP_DIR / 'config.json', bootstrap_config)
    print('\n========== Bootstrap Completed ==========')
    print('Bootstrap Run ID:', BOOTSTRAP_RUN_ID)
    print('Resampling iterations:', N_BOOTSTRAP)
    print('Confidence level:', CONFIDENCE_LEVEL)
    print('Localization cases:', len(loc_indices))
    print('Recovery cases:', len(reference_queries))
    print('Total comparisons:', len(test_bootstrap_results))
    print('Core comparisons:', len(core_results))
    print('Output:', TEST_BOOTSTRAP_DIR)
    TEST_RUN_ID = FINAL_TEST_RUN_ID
    CANDIDATE_RUN_ID = TEST_CANDIDATE_RUN_ID
    RANKING_RUN_ID = TEST_RANKING_RUN_ID
    FINAL_TEST_DIR = PROJECT_ROOT / 'results/final_test' / TEST_RUN_ID
    DIAGNOSIS_DIR = FINAL_TEST_DIR / 'diagnosis_evaluation'
    REPAIR_EVAL_DIR = FINAL_TEST_DIR / 'repair' / CANDIDATE_RUN_ID / 'ranking' / RANKING_RUN_ID / 'evaluation'

    state.BOOTSTRAP_RUN_ID = BOOTSTRAP_RUN_ID
    state.CANDIDATE_RUN_ID = CANDIDATE_RUN_ID
    state.DIAGNOSIS_DIR = DIAGNOSIS_DIR
    state.FINAL_TEST_DIR = FINAL_TEST_DIR
    state.RANKING_RUN_ID = RANKING_RUN_ID
    state.REPAIR_EVAL_DIR = REPAIR_EVAL_DIR
    state.TEST_RUN_ID = TEST_RUN_ID
