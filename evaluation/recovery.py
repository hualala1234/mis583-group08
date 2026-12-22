"""評估原單品找回率。"""


def run(state):
    from pathlib import Path
    from IPython.display import display
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    RANKING_DIR = state.RANKING_DIR
    training = state.training

    # Outfit Repair Metrics
    REPAIR_OUTPUT_ROOT = Path(PROJECT_ROOT)
    REPAIR_ROOT = REPAIR_OUTPUT_ROOT / 'results' / 'repair'


    RANKING_DIR = Path(RANKING_DIR)
    RANKING_EVAL_DIR = RANKING_DIR / 'evaluation'
    RANKING_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ranking_config = json.loads((RANKING_DIR / 'config.json').read_text())
    REPAIR_CANDIDATE_RUN_ID = ranking_config['candidate_run_id']
    REPAIR_CANDIDATE_DIR = REPAIR_OUTPUT_ROOT / 'data' / 'candidates' / training["MISFIT_CACHE_KEY"] / REPAIR_CANDIDATE_RUN_ID
    ranking_scores = pd.read_pickle(RANKING_DIR / 'ranking_scores.pkl')
    ranking_results = pd.read_pickle(RANKING_DIR / 'ranking_results.pkl')
    candidate_path = REPAIR_CANDIDATE_DIR / 'valid_candidates.pkl'
    assert hashlib.sha256(candidate_path.read_bytes()).hexdigest() == ranking_config['candidate_sha256']
    repair_candidates = pd.read_pickle(candidate_path)
    ranking_queries = repair_candidates[repair_candidates['rank_evaluable']].copy()
    RANKING_METHODS = ['Random', 'FLIP', 'M0-C', 'M0-CM', 'PL-CM', 'PL-R', 'PL-CMR']
    N_QUERIES = len(ranking_queries)
    assert N_QUERIES == 2364
    assert len(ranking_scores) == 46769
    assert set(ranking_results['method']) == set(RANKING_METHODS)
    assert len(ranking_results) == len(ranking_scores) * len(RANKING_METHODS)
    assert not ranking_results.duplicated(['method', 'query_id', 'candidate_index']).any()
    assert set(ranking_results['query_id']) == set(ranking_queries['query_id'])
    ground_truth_ranks = ranking_results[ranking_results['is_original']].copy()
    assert len(ground_truth_ranks) == N_QUERIES * len(RANKING_METHODS)
    assert not ground_truth_ranks.duplicated(['method', 'query_id']).any()
    query_info = ranking_queries[[
        'query_id',
        'parent_sample_id',
        'original_item_id',
        'n_candidates',
        'padded_swap_idx',
        'category_name'
    ]].copy()
    localization_columns = ['M0_predicted_position', 'PL_predicted_position']
    assert ranking_scores.groupby('query_id')[localization_columns].nunique().eq(1).all().all()
    localization_df = ranking_scores[[
        'query_id',
        'padded_swap_idx',
        'M0_predicted_position',
        'PL_predicted_position'
    ]].drop_duplicates(subset='query_id')
    assert len(localization_df) == N_QUERIES
    localization_df['M0_correct'] = localization_df['M0_predicted_position'] == localization_df['padded_swap_idx']
    localization_df['PL_correct'] = localization_df['PL_predicted_position'] == localization_df['padded_swap_idx']
    print('========== Localization Results ==========')
    display(pd.DataFrame({
        'model': ['M0-E2E', PL_MODEL],
        'correct': [localization_df['M0_correct'].sum(), localization_df['PL_correct'].sum()],
        'localization': [localization_df['M0_correct'].mean(), localization_df['PL_correct'].mean()]
    }).round(6))
    recovery_df = ground_truth_ranks.merge(query_info, on=['query_id', 'padded_swap_idx'], validate='many_to_one')
    assert (recovery_df['candidate_item_id'] == recovery_df['original_item_id']).all()
    assert recovery_df['rank'].ge(1).all()
    assert (recovery_df['rank'] <= recovery_df['n_candidates']).all()
    recovery_df = recovery_df.merge(localization_df, on=['query_id', 'padded_swap_idx'], validate='many_to_one')
    recovery_df['localizer'] = np.where(recovery_df['method'].str.startswith('PL-'), PL_MODEL, 'M0-E2E')
    recovery_df['localization_correct'] = np.where(
        recovery_df['localizer'] == PL_MODEL,
        recovery_df['PL_correct'],
        recovery_df['M0_correct']
    )
    recovery_df['oracle_rank'] = recovery_df['rank'].astype(float)
    recovery_df['e2e_rank'] = np.where(recovery_df['localization_correct'], recovery_df['oracle_rank'], np.inf)
    recovery_df['shared_e2e_rank'] = np.where(recovery_df['M0_correct'], recovery_df['oracle_rank'], np.inf)

    def calculate_recovery_metrics(ranks):
        ranks = np.asarray(ranks, dtype=float)
        assert len(ranks) > 0
        return {
            'Recall@1': float((ranks <= 1).mean()),
            'Recall@5': float((ranks <= 5).mean()),
            'Recall@10': float((ranks <= 10).mean()),
            'MRR': float((1.0 / ranks).mean())
        }

    def evaluate_recovery(df):
        rows = []
        evaluation_types = {'Oracle': 'oracle_rank', 'E2E': 'e2e_rank', 'E2E-Shared-M0': 'shared_e2e_rank'}
        for method in RANKING_METHODS:
            group = df[df['method'] == method]
            if group.empty:
                continue
            for evaluation, rank_col in evaluation_types.items():
                rows.append({
                    'method': method,
                    'evaluation': evaluation,
                    'n_queries': len(group),
                    **calculate_recovery_metrics(group[rank_col])
                })
        return pd.DataFrame(rows)

    recovery_metrics = evaluate_recovery(recovery_df)
    oracle_results = recovery_metrics[recovery_metrics['evaluation'] == 'Oracle'].reset_index(drop=True)
    e2e_results = recovery_metrics[recovery_metrics['evaluation'] == 'E2E'].reset_index(drop=True)
    shared_e2e_results = recovery_metrics[recovery_metrics['evaluation'] == 'E2E-Shared-M0'].reset_index(drop=True)
    metric_cols = ['Recall@1', 'Recall@5', 'Recall@10', 'MRR']
    assert recovery_metrics['n_queries'].eq(N_QUERIES).all()
    assert (oracle_results[metric_cols].to_numpy() >= e2e_results[metric_cols].to_numpy()).all()
    assert recovery_metrics[metric_cols].ge(0).all().all()
    assert recovery_metrics[metric_cols].le(1).all().all()
    print('\n========== Oracle Recovery ==========')
    display(oracle_results.drop(columns='evaluation').round(6))
    print('\n========== End-to-End Recovery ==========')
    display(e2e_results.drop(columns='evaluation').round(6))
    print('\n========== Shared M0 Localization Recovery ==========')
    display(shared_e2e_results.drop(columns='evaluation').round(6))
    comparisons = [
        ('MID Ranking Contribution', 'M0-C', 'M0-CM'),
        ('Relation Learning Contribution', 'M0-CM', 'PL-CM'),
        ('Relation Ranking Contribution', 'PL-CM', 'PL-CMR'),
        ('Overall Contribution', 'M0-CM', 'PL-CMR')
    ]
    contribution_rows = []
    for evaluation in ['Oracle', 'E2E', 'E2E-Shared-M0']:
        table = recovery_metrics[recovery_metrics['evaluation'] == evaluation].set_index('method')
        for label, baseline, proposed in comparisons:
            result = {'evaluation': evaluation, 'contribution': label, 'baseline': baseline, 'proposed': proposed}
            for metric in metric_cols:
                result[f'{metric}_delta_pp'] = (table.loc[proposed, metric] - table.loc[baseline, metric]) * 100
            contribution_rows.append(result)

    contribution_df = pd.DataFrame(contribution_rows)
    print('\n========== Recovery Contributions ==========')
    display(contribution_df.round(4))
    full_pool_df = recovery_df[recovery_df['n_candidates'] == 20].copy()
    full_pool_metrics = evaluate_recovery(full_pool_df)
    print('\n========== Full 20-Candidate Evaluation ==========')
    print('Full candidate queries:', full_pool_df['query_id'].nunique())
    display(full_pool_metrics[full_pool_metrics['evaluation'].isin(['Oracle', 'E2E'])].round(6))
    outputs = {
        'oracle_recovery.csv': oracle_results,
        'e2e_recovery.csv': e2e_results,
        'shared_localization_recovery.csv': shared_e2e_results,
        'recovery_metrics.csv': recovery_metrics,
        'recovery_contributions.csv': contribution_df,
        'full_pool_metrics.csv': full_pool_metrics,
        'per_query_recovery.csv': recovery_df
    }
    for filename, dataframe in outputs.items():
        path = RANKING_EVAL_DIR / filename
        temp = path.with_suffix('.csv.tmp')
        dataframe.to_csv(temp, index=False)
        temp.replace(path)

    print('\nEvaluation directory:', RANKING_EVAL_DIR)

    plt.rcParams.update({
        'font.size': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'svg.fonttype': 'none'
    })
    FIGURE_DIR = RANKING_EVAL_DIR / 'figures'

    # Recovery Visualization
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        'Random': '#B0B0B0',
        'FLIP': '#8C8C8C',
        'M0-C': '#90B5DB',
        'M0-CM': '#4C78A8',
        'PL-CM': '#72B7B2',
        'PL-R': '#F2CF5B',
        'PL-CMR': '#009E73'
    }
    fig, axes = plt.subplots(2, 2, figsize=(17, 10))
    oracle_table = oracle_results.set_index('method').loc[RANKING_METHODS]
    e2e_table = e2e_results.set_index('method').loc[RANKING_METHODS]
    x = np.arange(len(RANKING_METHODS))
    width = 0.36
    for ax, metric in zip(axes.flat, metric_cols):
        oracle_values = oracle_table[metric].to_numpy() * 100
        e2e_values = e2e_table[metric].to_numpy() * 100
        bars1 = ax.bar(x - width / 2, oracle_values, width, label='Oracle', color='#4C78A8')
        bars2 = ax.bar(x + width / 2, e2e_values, width, label='E2E', color='#009E73')
        ax.bar_label(bars1, fmt='%.1f', fontsize=8, padding=2)
        ax.bar_label(bars2, fmt='%.1f', fontsize=8, padding=2)
        ax.set_title(metric)
        ax.set_ylabel('MRR (×100)' if metric == 'MRR' else 'Recall (%)')
        ax.set_ylim(0, max(5, max(oracle_values) * 1.2))
        ax.set_xticks(x)
        ax.set_xticklabels(RANKING_METHODS, rotation=25, ha='right')
        ax.grid(axis='y', alpha=0.2)
        ax.legend()

    fig.suptitle('Oracle vs. End-to-End Outfit Recovery', fontsize=17)
    plt.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(FIGURE_DIR / f'recovery_comparison.{ext}', dpi=300, bbox_inches='tight')

    plt.close()
    plt.close(fig)
    models = ['M0-CM', 'PL-CM', 'PL-R', 'PL-CMR']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, table, title in [
        (axes[0], oracle_table, 'Oracle Recovery'),
        (axes[1], e2e_table, 'End-to-End Recovery')
    ]:
        values = table.loc[models, 'Recall@1'].to_numpy() * 100
        bars = ax.bar(models, values, color=[colors[m] for m in models])
        ax.bar_label(bars, fmt='%.2f%%', padding=4)
        ax.set_title(title)
        ax.set_ylabel('Recall@1 (%)')
        ax.set_ylim(0, max(5, max(values) * 1.25))
        ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(FIGURE_DIR / f'relation_contribution.{ext}', dpi=300, bbox_inches='tight')

    plt.close()
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, rank_col, title in [
        (axes[0], 'oracle_rank', 'Oracle Recovery'),
        (axes[1], 'e2e_rank', 'End-to-End Recovery')
    ]:
        for method in RANKING_METHODS:
            group = recovery_df[recovery_df['method'] == method]
            ranks = group[rank_col].to_numpy()
            k_values = np.arange(1, 21)
            recalls = [(ranks <= k).mean() * 100 for k in k_values]
            ax.plot(
                k_values,
                recalls,
                label=method,
                color=colors[method],
                linewidth=3 if method == 'PL-CMR' else 1.8,
                linestyle='--' if method == 'Random' else '-'
            )
        ax.set_title(title)
        ax.set_xlabel('K')
        ax.set_ylabel('Recall@K (%)')
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

    plt.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(FIGURE_DIR / f'cumulative_recovery.{ext}', dpi=300, bbox_inches='tight')

    plt.close()
    plt.close(fig)
    print('Figures saved to:', FIGURE_DIR)

    state.RANKING_DIR = RANKING_DIR
    state.REPAIR_CANDIDATE_RUN_ID = REPAIR_CANDIDATE_RUN_ID
    state.REPAIR_OUTPUT_ROOT = REPAIR_OUTPUT_ROOT
    state.ranking_config = ranking_config
    state.ranking_queries = ranking_queries
