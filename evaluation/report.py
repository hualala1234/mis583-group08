"""彙整正式結果。"""


def run(state):
    import config as cfg
    from IPython.display import display
    import hashlib
    import json
    import pandas as pd

    BOOTSTRAP_RUN_ID = state.BOOTSTRAP_RUN_ID
    CANDIDATE_RUN_ID = state.CANDIDATE_RUN_ID
    DIAGNOSIS_DIR = state.DIAGNOSIS_DIR
    EXPLAIN_RUN_ID = state.EXPLAIN_RUN_ID
    FINAL_TEST_DIR = state.FINAL_TEST_DIR
    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    PL_MODEL = state.PL_MODEL
    RANKING_RUN_ID = state.RANKING_RUN_ID
    REPAIR_EVAL_DIR = state.REPAIR_EVAL_DIR
    TEST_RUN_ID = state.TEST_RUN_ID
    explain_config = state.explain_config
    training = state.training

    # Final Results Consolidation
    BOOTSTRAP_DIR = FINAL_TEST_DIR / 'bootstrap' / BOOTSTRAP_RUN_ID
    FINAL_SUMMARY_DIR = FINAL_TEST_DIR / 'final_summary'
    FINAL_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    diagnosis_comparison = pd.read_csv(DIAGNOSIS_DIR / 'model_comparison.csv')
    recovery_metrics = pd.read_csv(REPAIR_EVAL_DIR / 'recovery_metrics.csv')
    recovery_contributions = pd.read_csv(REPAIR_EVAL_DIR / 'recovery_contributions.csv')
    bootstrap_results = pd.read_csv(BOOTSTRAP_DIR / 'bootstrap_results.csv')
    bootstrap_core = pd.read_csv(BOOTSTRAP_DIR / 'bootstrap_core_comparisons.csv')
    assert len(bootstrap_results) == 49
    assert len(bootstrap_core) == 4
    assert len(recovery_metrics) == 21
    assert recovery_metrics['n_queries'].eq(12733).all()
    diagnosis_lookup = diagnosis_comparison.set_index('metric')
    diagnosis_metric_names = {
        'mse': 'Compatibility MSE',
        'auc': 'Compatibility AUC',
        'paired_ranking_all': 'Compatibility Ranking (All)',
        'paired_ranking_single': 'Compatibility Ranking (Single)',
        'mid_ap': 'MID Average Precision',
        'mid_f1_05': 'MID F1 @ 0.5',
        'mid_f1_val': 'MID F1 @ Validation Threshold',
        'localization': 'Single-swap Localization',
        'exact_match_05': 'MID Exact Match @ 0.5'
    }
    summary_rows = []
    for metric, label in diagnosis_metric_names.items():
        row = diagnosis_lookup.loc[metric]
        summary_rows.append({
            'task': 'Diagnosis',
            'evaluation': 'Held-out Test',
            'metric': label,
            'baseline_method': 'M0-E2E',
            'proposed_method': PL_MODEL,
            'baseline_value': row['M0-E2E'],
            'proposed_value': row[PL_MODEL],
            'difference': row[PL_MODEL] - row['M0-E2E'],
            'difference_pp': (row[PL_MODEL] - row['M0-E2E']) * 100 if metric != 'mse' else None,
            'preferred_direction': 'lower' if metric == 'mse' else 'higher'
        })

    for evaluation in ['Oracle', 'E2E', 'E2E-Shared-M0']:
        table = recovery_metrics[recovery_metrics['evaluation'] == evaluation].set_index('method')
        for metric in ['Recall@1', 'Recall@5', 'Recall@10', 'MRR']:
            baseline = table.loc['M0-CM', metric]
            proposed = table.loc['PL-CMR', metric]
            summary_rows.append({
                'task': 'Repair',
                'evaluation': evaluation,
                'metric': metric,
                'baseline_method': 'M0-CM',
                'proposed_method': 'PL-CMR',
                'baseline_value': baseline,
                'proposed_value': proposed,
                'difference': proposed - baseline,
                'difference_pp': (proposed - baseline) * 100,
                'preferred_direction': 'higher'
            })

    final_main_results = pd.DataFrame(summary_rows)
    print('\n========== Final Main Results ==========')
    display(final_main_results.round(6))
    final_core_results = bootstrap_core[[
        'evaluation',
        'contribution',
        'metric',
        'baseline',
        'proposed',
        'baseline_value',
        'proposed_value',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'adjusted_ci_lower_pp',
        'adjusted_ci_upper_pp'
    ]].copy()
    final_core_results['adjusted_significant'] = (final_core_results['adjusted_ci_lower_pp'] > 0) | (final_core_results['adjusted_ci_upper_pp'] < 0)
    print('\n========== Core Research Findings ==========')
    display(final_core_results.round(4))
    final_relation_results = bootstrap_results[bootstrap_results['metric'].eq('Recall@1') & bootstrap_results['contribution'].isin([
        'MID Ranking Contribution',
        'Relation Learning Contribution',
        'Relation Ranking Contribution',
        'Overall Contribution'
    ])].copy()
    print('\n========== Ablation Study Summary ==========')
    display(final_relation_results[[
        'evaluation',
        'contribution',
        'baseline',
        'proposed',
        'delta_pp',
        'ci_lower_pp',
        'ci_upper_pp',
        'ci_conclusion'
    ]].round(4))
    paper_table = final_main_results.copy()
    paper_table['baseline_display'] = paper_table.apply(
        lambda row: f"{row['baseline_value']:.4f}" if row['metric'] in ['Compatibility MSE', 'MRR'] else f"{row['baseline_value'] * 100:.2f}%",
        axis=1
    )
    paper_table['proposed_display'] = paper_table.apply(
        lambda row: f"{row['proposed_value']:.4f}" if row['metric'] in ['Compatibility MSE', 'MRR'] else f"{row['proposed_value'] * 100:.2f}%",
        axis=1
    )
    paper_table['improvement_display'] = paper_table.apply(
        lambda row: f"{row['difference']:+.4f}" if row['metric'] in ['Compatibility MSE', 'MRR'] else f"{row['difference_pp']:+.2f} pp",
        axis=1
    )
    paper_table = paper_table[[
        'task',
        'evaluation',
        'metric',
        'baseline_display',
        'proposed_display',
        'improvement_display'
    ]]
    print('\n========== Paper-ready Results ==========')
    display(paper_table)
    outputs = {
        'final_main_results.csv': final_main_results,
        'paper_ready_results.csv': paper_table,
        'core_research_findings.csv': final_core_results,
        'relation_contribution_summary.csv': final_relation_results,
        'all_recovery_metrics.csv': recovery_metrics,
        'all_bootstrap_results.csv': bootstrap_results
    }
    for filename, df in outputs.items():
        df.to_csv(FINAL_SUMMARY_DIR / filename, index=False)

    source_paths = {
        'diagnosis': DIAGNOSIS_DIR / 'model_comparison.csv',
        'recovery': REPAIR_EVAL_DIR / 'recovery_metrics.csv',
        'contributions': REPAIR_EVAL_DIR / 'recovery_contributions.csv',
        'bootstrap': BOOTSTRAP_DIR / 'bootstrap_results.csv',
        'bootstrap_core': BOOTSTRAP_DIR / 'bootstrap_core_comparisons.csv'
    }
    final_manifest = {
        'test_run_id': TEST_RUN_ID,
        'candidate_run_id': CANDIDATE_RUN_ID,
        'ranking_run_id': RANKING_RUN_ID,
        'bootstrap_run_id': BOOTSTRAP_RUN_ID,
        'baseline_model': 'M0-E2E',
        'proposed_model': PL_MODEL,
        'baseline_repair': 'M0-CM',
        'proposed_repair': 'PL-CMR',
        'test_outfits': 59070,
        'localization_queries': 12735,
        'repair_queries': 12733,
        'candidate_outfits': 253998,
        'bootstrap_iterations': 5000,
        'bootstrap_resampling_unit': 'parent_outfit',
        'comparison_selection': 'posthoc',
        'checkpoints_frozen': True,
        'test_parameter_tuning': False,
        'source_sha256': {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name,
            path in source_paths.items()
        }
    }
    (FINAL_SUMMARY_DIR / 'manifest.json').write_text(
        json.dumps(final_manifest, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )
    print('\n========== Final Evaluation Completed ==========')
    print('Main result rows:', len(final_main_results))
    print('Core research comparisons:', len(final_core_results))
    print('Core adjusted significant comparisons:', final_core_results['adjusted_significant'].sum())
    print('Output:', FINAL_SUMMARY_DIR)

    cfg.write_run("02_repair_and_test", training=training, test=FINAL_TEST_RUN_ID,
                  ranking=explain_config["ranking_run_id"], explanation=EXPLAIN_RUN_ID)

