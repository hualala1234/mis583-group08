"""配對Bootstrap與最終選模。"""


def run(state):
    import config as cfg
    import hashlib
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import pandas as pd
    from IPython.display import display
    from tqdm.auto import tqdm

    E2E_RUN_ID = state.E2E_RUN_ID
    EXT_RUN_ID = state.EXT_RUN_ID
    FEATURE_CACHE_KEY = state.FEATURE_CACHE_KEY
    FLIP_RUN_ID = state.FLIP_RUN_ID
    IMAGE_CACHE_KEY = state.IMAGE_CACHE_KEY
    MISFIT_CACHE_KEY = state.MISFIT_CACHE_KEY
    V66_BEST_EPOCHS = state.V66_BEST_EPOCHS
    V66_CONFIG = state.V66_CONFIG
    V66_EVAL_DIR = state.V66_EVAL_DIR
    V66_EXT_CKPT = state.V66_EXT_CKPT
    V66_EXT_CONFIG = state.V66_EXT_CONFIG
    V66_EXT_ID = state.V66_EXT_ID
    V66_MODELS = state.V66_MODELS
    V66_PARENT_ID = state.V66_PARENT_ID
    V66_SHORT = state.V66_SHORT
    reference_mask = state.reference_mask
    v66_predictions = state.v66_predictions
    v66_save_figure = state.v66_save_figure
    v66_single_swap = state.v66_single_swap
    v66_validation_index = state.v66_validation_index

    BOOT_N = 1000
    BOOT_SEED = 2026
    BOOT_KIND = 'best'
    BOOT_METRICS = ['AP', 'F1_at_05', 'F1_at_optimal', 'Localization']
    assert len(v66_predictions) == 12
    cluster_codes, cluster_names = pd.factorize(v66_validation_index['parent_group'], sort=True)
    N_CLUSTERS = len(cluster_names)
    assert (cluster_codes >= 0).all()
    item_clusters = np.broadcast_to(cluster_codes[:, None], reference_mask.shape)[reference_mask]
    localization_clusters = cluster_codes[v66_single_swap]
    assert len(item_clusters) == reference_mask.sum()
    assert len(localization_clusters) == 2366
    print('Bootstrap 群組數：', N_CLUSTERS)
    print('Bootstrap 次數：', BOOT_N)
    v66_boot_prepared = {}
    for model in V66_MODELS:
        data = v66_predictions[model, BOOT_KIND]
        y = data['y_true'].astype(bool)
        p = data['y_prob']
        order = np.argsort(-p, kind='stable')
        sorted_p = p[order]
        tie_end = np.r_[np.flatnonzero(sorted_p[:-1] != sorted_p[1:]), len(sorted_p) - 1]
        pred_fixed = np.round(p).astype(bool)
        pred_optimal = p >= data['optimized']['threshold']
        v66_boot_prepared[model] = {
            'y': y,
            'order': order,
            'sorted_y': y[order],
            'tie_end': tie_end,
            'pred_fixed': pred_fixed,
            'pred_optimal': pred_optimal,
            'localization_correct': data['localization_correct']
        }

    def v66_weighted_ap(prepared, weights):
        order = prepared['order']
        ends = prepared['tie_end']
        sorted_weights = weights[order]
        tp = np.cumsum(sorted_weights * prepared['sorted_y'], dtype=np.float64)[ends]
        total = np.cumsum(sorted_weights, dtype=np.float64)[ends]
        if tp[-1] == 0:
            return np.nan
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        recall_increment = np.diff(tp, prepend=0) / tp[-1]
        return float(np.sum(recall_increment * precision))

    def v66_weighted_f1(y, pred, weights):
        tp = weights[y & pred].sum()
        fp = weights[~y & pred].sum()
        fn = weights[y & ~pred].sum()
        return float(2 * tp / max(2 * tp + fp + fn, 1))

    # Paired Cluster Bootstrap 統計分析
    def v66_boot_scores(prepared, cluster_counts):
        item_weights = cluster_counts[item_clusters]
        loc_weights = cluster_counts[localization_clusters]
        ap = v66_weighted_ap(prepared, item_weights)
        f1_fixed = v66_weighted_f1(prepared['y'], prepared['pred_fixed'], item_weights)
        f1_optimal = v66_weighted_f1(prepared['y'], prepared['pred_optimal'], item_weights)
        localization = (loc_weights * prepared['localization_correct']).sum() / max(loc_weights.sum(), 1)
        return np.array([ap, f1_fixed, f1_optimal, localization])

    observed = []
    for model in V66_MODELS:
        prepared = v66_boot_prepared[model]
        scores = v66_boot_scores(prepared, np.ones(N_CLUSTERS, dtype=np.int64))
        data = v66_predictions[model, BOOT_KIND]
        expected = np.array([
            data['ap'],
            data['fixed']['f1'],
            data['optimized']['f1'],
            data['localization_correct'].mean()
        ])
        assert np.allclose(scores, expected, atol=1e-08, rtol=0), f'{model} Bootstrap 指標驗證失敗。'
        observed.append(scores)

    observed = np.stack(observed)
    BOOT_FINAL_PATH = V66_EVAL_DIR / f'bootstrap_{BOOT_KIND}_samples.npz'
    fingerprint = hashlib.sha256()
    fingerprint.update(np.asarray(cluster_codes).tobytes())
    fingerprint.update(np.asarray(reference_mask).tobytes())
    fingerprint.update(np.asarray(v66_single_swap).tobytes())
    for model in V66_MODELS:
        data = v66_predictions[model, BOOT_KIND]
        for key in ['y_true', 'y_prob', 'localization_correct']:
            fingerprint.update(np.asarray(data[key]).tobytes())
        fingerprint.update(str(data['optimized']['threshold']).encode())

    boot_config = {
        'version': 'cluster_bootstrap_resume_v1',
        'checkpoint': BOOT_KIND,
        'n_bootstrap': BOOT_N,
        'seed': BOOT_SEED,
        'models': list(V66_MODELS),
        'metrics': list(BOOT_METRICS),
        'n_clusters': N_CLUSTERS,
        'data_sha256': fingerprint.hexdigest()
    }
    bootstrap_scores = np.full((BOOT_N, len(V66_MODELS), len(BOOT_METRICS)), np.nan, dtype=np.float64)

    def atomic_bootstrap_save(path, **arrays):
        temp_path = path.with_suffix('.tmp')
        with open(temp_path, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(temp_path, path)

    progress = tqdm(range(0, BOOT_N), total=BOOT_N, desc='Paired Cluster Bootstrap')
    for b in progress:
        rng = np.random.default_rng(np.random.SeedSequence([BOOT_SEED, b]))
        sampled_clusters = rng.integers(0, N_CLUSTERS, size=N_CLUSTERS)
        cluster_counts = np.bincount(sampled_clusters, minlength=N_CLUSTERS)
        for j, model in enumerate(V66_MODELS):
            bootstrap_scores[b, j] = v66_boot_scores(v66_boot_prepared[model], cluster_counts)
        assert np.isfinite(bootstrap_scores[b]).all()

    assert np.isfinite(bootstrap_scores).all()
    atomic_bootstrap_save(
        BOOT_FINAL_PATH,
        scores=bootstrap_scores,
        observed=observed,
        models=np.array(V66_MODELS),
        metrics=np.array(BOOT_METRICS),
        seed=np.array(BOOT_SEED),
        n_clusters=np.array(N_CLUSTERS),
        config=np.array(json.dumps(boot_config, sort_keys=True))
    )
    print('完成次數：', BOOT_N)
    print('完整結果：', BOOT_FINAL_PATH)
    BOOT_COMPARISONS = [
        ('M0-E2E', 'M1-P-E2E'),
        ('M1-P-E2E', 'M1-PA-E2E'),
        ('M1-P-E2E', 'M1-PL-E2E'),
        ('M1-PA-E2E', 'M1-PL-E2E'),
        ('M0-E2E', 'M1-PL-E2E'),
        ('M1-PL-E2E', 'PL-T7'),
        ('M1-PL-E2E', 'PL-T9'),
        ('M0-E2E', 'PL-T7'),
        ('M0-E2E', 'PL-T9'),
        ('PL-T7', 'PL-T9')
    ]
    bootstrap_rows = []
    for baseline, proposed in BOOT_COMPARISONS:
        i = V66_MODELS.index(baseline)
        j = V66_MODELS.index(proposed)
        for k, metric in enumerate(BOOT_METRICS):
            observed_delta = (observed[j, k] - observed[i, k]) * 100
            bootstrap_delta = (bootstrap_scores[:, j, k] - bootstrap_scores[:, i, k]) * 100
            ci_low, ci_high = np.quantile(bootstrap_delta, [0.025, 0.975])
            bootstrap_rows.append({
                'checkpoint': BOOT_KIND,
                'baseline': baseline,
                'proposed': proposed,
                'metric': metric,
                'delta_pp': observed_delta,
                'bootstrap_mean_pp': bootstrap_delta.mean(),
                'ci_low_pp': ci_low,
                'ci_high_pp': ci_high,
                'bootstrap_positive_rate': (bootstrap_delta > 0).mean(),
                'CI_excludes_zero': bool(ci_low > 0 or ci_high < 0)
            })

    v66_bootstrap_summary = pd.DataFrame(bootstrap_rows)
    display(v66_bootstrap_summary.round(6))
    v66_bootstrap_summary.to_csv(V66_EVAL_DIR / f'bootstrap_{BOOT_KIND}_comparison.csv', index=False)
    focus_pairs = [
        ('M0-E2E', 'M1-PL-E2E'),
        ('M1-PA-E2E', 'M1-PL-E2E'),
        ('M1-PL-E2E', 'PL-T7'),
        ('M1-PL-E2E', 'PL-T9'),
        ('M0-E2E', 'PL-T7'),
        ('M0-E2E', 'PL-T9'),
        ('PL-T7', 'PL-T9')
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, metric in zip(axes.flat, BOOT_METRICS):
        rows = []
        for baseline, proposed in focus_pairs:
            row = v66_bootstrap_summary[(v66_bootstrap_summary['baseline'] == baseline) & (v66_bootstrap_summary['proposed'] == proposed) & (v66_bootstrap_summary['metric'] == metric)].iloc[0]
            rows.append(row)
        for idx, row in enumerate(rows):
            color = '#009E73' if row['ci_low_pp'] > 0 else '#D55E00' if row['ci_high_pp'] < 0 else '#7F8790'
            ax.hlines(idx, row['ci_low_pp'], row['ci_high_pp'], color=color, linewidth=2)
            ax.scatter(row['delta_pp'], idx, color=color, s=55, zorder=3)
        labels = [f'{V66_SHORT[p]} - {V66_SHORT[b]}' for b, p in focus_pairs]
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.axvline(0, color='#999999', linestyle='--')
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.set_xlabel('Performance Difference (pp)')
        ax.grid(axis='x', alpha=0.2)

    fig.suptitle('Paired Cluster Bootstrap — 95% Confidence Intervals', fontsize=16, fontweight='bold')
    v66_save_figure(fig, f'11_bootstrap_{BOOT_KIND}_confidence_intervals')
    v66_selection_table = pd.read_csv(V66_EVAL_DIR / 'best_comparison.csv', dtype={'parameter_id': str})
    v66_threshold_summary = pd.read_csv(V66_EVAL_DIR / 'threshold_summary.csv')
    AP_TOLERANCE = 0.002
    LOCALIZATION_TOLERANCE = 0.01
    reference = v66_selection_table[v66_selection_table['model'] == 'M1-PL-E2E'].iloc[0]
    min_ap = reference['val_mid_ap'] - AP_TOLERANCE
    min_localization = reference['val_localization'] - LOCALIZATION_TOLERANCE
    candidates = v66_selection_table[v66_selection_table['model'].isin(['PL-T7', 'PL-T9'])].copy()
    candidates['qualified'] = (candidates['val_mid_ap'] >= min_ap) & (candidates['val_localization'] >= min_localization)
    candidates['base_loss_reduction_pct'] = (reference['val_base_loss'] - candidates['val_base_loss']) / reference['val_base_loss'] * 100
    qualified = candidates[candidates['qualified']].sort_values(
        ['val_base_loss', 'val_mid_ap', 'val_localization'],
        ascending=[True, False, False]
    )
    assert not qualified.empty
    selected = qualified.iloc[0]
    SELECTED_MODEL = selected['model']
    SELECTED_TRIAL = int(SELECTED_MODEL.replace('PL-T', ''))
    SELECTED_EPOCH = int(selected['epoch'])
    SELECTED_PARAMS = V66_EXT_CONFIG['selected_parameters'][str(SELECTED_TRIAL)]
    SELECTED_CKPT = V66_EXT_CKPT / selected['parameter_id'] / 'best.pt'
    assert SELECTED_CKPT.exists()
    threshold_row = v66_threshold_summary[(v66_threshold_summary['model'] == SELECTED_MODEL) & (v66_threshold_summary['checkpoint'] == 'best')].iloc[0]
    assert int(threshold_row['epoch']) == SELECTED_EPOCH
    SELECTED_THRESHOLD = float(threshold_row['optimal_threshold'])
    final_selection = {
        'parent_run_id': V66_PARENT_ID,
        'extension_run_id': V66_EXT_ID,
        'selected_model': SELECTED_MODEL,
        'selected_trial': SELECTED_TRIAL,
        'selected_epoch': SELECTED_EPOCH,
        'checkpoint_path': str(SELECTED_CKPT),
        'model_config': V66_CONFIG['model_config'],
        'feature_cache_key': V66_CONFIG['feature_cache_key'],
        'misfit_cache_key': V66_CONFIG['misfit_cache_key'],
        'training_config': {
            'initialization': 'shared_random',
            'initial_state_sha256': V66_CONFIG['initial_state_sha256'],
            'epochs': 20,
            'batch_size': V66_CONFIG['batch_size'],
            'optimizer': 'Adam',
            'learning_rate': float(SELECTED_PARAMS['learning_rate']),
            'lambda_rel': float(SELECTED_PARAMS['lambda_rel']),
            'margin': float(SELECTED_PARAMS['margin']),
            'mid_alpha': V66_CONFIG['mid_alpha'],
            'scheduler': 'StepLR',
            'step_size': V66_CONFIG['step_size'],
            'gamma': V66_CONFIG['gamma'],
            'seed': V66_CONFIG['seed']
        },
        'selection_rule': {
            'reference': 'M1-PL-E2E',
            'ap_tolerance': AP_TOLERANCE,
            'localization_tolerance': LOCALIZATION_TOLERANCE,
            'objective': 'min_validation_base_loss'
        },
        'threshold': {
            'default': 0.5,
            'validation_optimal': SELECTED_THRESHOLD,
            'selection_split': 'valid',
            'rule': 'probability >= threshold'
        },
        'validation_metrics': {metric: float(selected[metric]) for metric in [
            'val_base_loss',
            'val_auc',
            'val_mae',
            'val_mid_ap',
            'val_mid_f1',
            'val_localization',
            'val_D_swap',
            'val_D_other',
            'val_relative_gap',
            'val_other_drift'
        ]},
        'threshold_metrics': {
            'F1_at_05': float(threshold_row['F1_at_05']),
            'F1_at_optimal': float(threshold_row['F1_at_optimal']),
            'precision_at_optimal': float(threshold_row['precision_at_optimal']),
            'recall_at_optimal': float(threshold_row['recall_at_optimal'])
        },
        'selection_split': 'valid'
    }

    # 最終模型與超參數選擇
    FINAL_SELECTION_PATH = V66_EVAL_DIR / 'selected_model_config.json'
    FINAL_SELECTION_PATH.write_text(json.dumps(final_selection, indent=4), encoding='utf-8')
    candidates.to_csv(V66_EVAL_DIR / 'candidate_selection.csv', index=False)
    print('========== 候選模型比較 ==========')
    display(candidates[[
        'model',
        'epoch',
        'val_mid_ap',
        'val_localization',
        'val_base_loss',
        'base_loss_reduction_pct',
        'qualified'
    ]].round(6))
    print('\n========== 最終模型 ==========')
    print('Selected model:', SELECTED_MODEL)
    print('Trial:', SELECTED_TRIAL)
    print('Best epoch:', SELECTED_EPOCH)
    print('\n========== 最終超參數 ==========')
    display(pd.DataFrame([final_selection['training_config']]).T)
    print('\n========== 最終驗證效能 ==========')
    display(pd.DataFrame([final_selection['validation_metrics']]).T)
    print('\n========== 分類門檻 ==========')
    print('Optimal threshold:', SELECTED_THRESHOLD)
    display(pd.DataFrame([final_selection['threshold_metrics']]).T)
    print('\nCheckpoint:', SELECTED_CKPT)
    print('Configuration:', FINAL_SELECTION_PATH)

    cfg.write_run("01_training",
        FLIP_RUN_ID=FLIP_RUN_ID,
        FEATURE_CACHE_KEY=FEATURE_CACHE_KEY,
        IMAGE_CACHE_KEY=IMAGE_CACHE_KEY,
        MISFIT_CACHE_KEY=MISFIT_CACHE_KEY,
        E2E_RUN_ID=E2E_RUN_ID,
        EXT_RUN_ID=EXT_RUN_ID,
        selected=SELECTED_MODEL, trial=SELECTED_TRIAL,
        epochs={k: int(V66_BEST_EPOCHS[k]) for k in ("M0-E2E", SELECTED_MODEL)},
    )

