"""計算診斷指標。"""


def run(state):
    from pathlib import Path
    from sklearn.metrics import average_precision_score
    import config as cfg
    from sklearn.metrics import confusion_matrix
    from IPython.display import display
    from sklearn.metrics import f1_score
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_score
    from sklearn.metrics import recall_score
    from sklearn.metrics import roc_auc_score

    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    PL_MODEL = state.PL_MODEL
    epochs = state.epochs

    DIAG_PROJECT_ROOT = cfg.PROJECT_ROOT
    DIAG_TEST_RUN_ID = FINAL_TEST_RUN_ID
    DIAG_TEST_DIR = DIAG_PROJECT_ROOT / 'results' / 'final_test' / DIAG_TEST_RUN_ID

    # Final Diagnosis Metrics
    DIAG_PRED_DIR = DIAG_TEST_DIR / 'predictions'
    DIAG_OUTPUT_DIR = DIAG_TEST_DIR / 'diagnosis_evaluation'
    DIAG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_MODELS = ['M0-E2E', PL_MODEL]
    diag_config = json.loads((DIAG_TEST_DIR / 'config.json').read_text(encoding='utf-8'))
    assert diag_config['split'] == 'test'
    assert diag_config['threshold_selection_split'] == 'valid'
    assert diag_config['checkpoint_epoch'] == epochs
    assert diag_config['models'] == DIAG_MODELS
    diag_index = pd.read_csv(DIAG_TEST_DIR / 'test_index.csv', dtype={'sample_id': str, 'parent_group': str})
    diag_single_pairs = pd.read_csv(DIAG_TEST_DIR / 'test_single_swap_pairs.csv')
    diag_cache_summary = pd.read_csv(DIAG_TEST_DIR / 'prediction_cache_summary.csv')
    assert len(diag_index) == 59070
    assert len(diag_single_pairs) == 12735
    assert diag_index['sample_id'].is_unique
    assert np.array_equal(diag_index['outfit_index'].to_numpy(), np.arange(len(diag_index)))
    diag_original_positive = diag_index['original_positive'].astype(bool).to_numpy()
    diag_original_negative = diag_index['original_negative'].astype(bool).to_numpy()
    diag_single_swap = diag_index['single_swap'].astype(bool).to_numpy()
    diag_multi_swap = diag_index['multi_swap'].astype(bool).to_numpy()
    diag_original = diag_original_positive | diag_original_negative
    diag_altered = diag_single_swap | diag_multi_swap
    assert diag_original.sum() == 30290
    assert diag_single_swap.sum() == 12735
    assert diag_multi_swap.sum() == 16045
    assert diag_altered.sum() == 28780
    assert np.all(diag_original.astype(int) + diag_altered.astype(int) == 1)
    diag_sample_lookup = {sample_id: index for index, sample_id in enumerate(diag_index['sample_id'])}
    diag_swapped_indices = np.flatnonzero(diag_altered)
    diag_parent_indices = np.asarray(
        [diag_sample_lookup[parent_id] for parent_id in diag_index.loc[diag_altered, 'parent_group']],
        dtype=int
    )
    assert diag_original_positive[diag_parent_indices].all()
    assert len(diag_parent_indices) == 28780
    diag_pair_is_single = diag_single_swap[diag_swapped_indices]
    diag_reconstructed_single = pd.DataFrame({
        'parent_idx': diag_parent_indices[diag_pair_is_single],
        'swapped_idx': diag_swapped_indices[diag_pair_is_single]
    }).sort_values('swapped_idx').reset_index(drop=True)
    assert np.array_equal(
        diag_reconstructed_single.to_numpy(),
        diag_single_pairs[['parent_idx', 'swapped_idx']].sort_values('swapped_idx').to_numpy()
    )

    def diagnosis_sha256(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()

    def load_diagnosis_prediction(name):
        path = DIAG_PRED_DIR / f'{name}_best.npz'
        row = diag_cache_summary[diag_cache_summary['model'] == name]
        assert len(row) == 1
        assert diagnosis_sha256(path) == row.iloc[0]['cache_sha256']
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data['metadata'].item())
            assert metadata['test_run_id'] == DIAG_TEST_RUN_ID
            assert metadata['model'] == name
            assert metadata['split'] == 'test'
            assert metadata['epoch'] == epochs[name]
            assert metadata['checkpoint_sha256'] == diag_config['checkpoint_sha256'][name]
            arrays = {key: data[key] for key in [
                'outfit_indices',
                'reg_pred',
                'reg_target',
                'mid_logits',
                'mid_prob',
                'mid_target',
                'valid_mask'
            ]}
        assert np.array_equal(arrays['outfit_indices'], diag_index['outfit_index'].to_numpy())
        assert arrays['mid_prob'].shape == (len(diag_index), 19)
        return arrays

    def compute_diagnosis_mid_metrics(y_true, probabilities, threshold, original_round=False):
        if original_round:
            y_pred = np.round(probabilities).astype(int)
        else:
            y_pred = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            'threshold': float(threshold),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'accuracy': float((y_true == y_pred).mean()),
            'predicted_positive_rate': float(y_pred.mean()),
            'false_positive_rate': float(fp / max(fp + tn, 1)),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp)
        }

    def diagnosis_pair_ranking(parent_scores, swapped_scores):
        differences = parent_scores - swapped_scores
        wins = differences > 0
        ties = differences == 0
        losses = differences < 0
        return {
            'n_pairs': len(differences),
            'strict_win_rate': float(wins.mean()),
            'tie_rate': float(ties.mean()),
            'loss_rate': float(losses.mean()),
            'ranking_accuracy': float(wins.mean() + 0.5 * ties.mean()),
            'mean_compatibility_gap': float(differences.mean())
        }

    diagnosis_rows = []
    threshold_rows = []
    ranking_rows = []
    subset_rows = []
    reference_labels = None
    for model_name in DIAG_MODELS:
        print('\n' + '=' * 60)
        print('Evaluating:', model_name)
        data = load_diagnosis_prediction(model_name)
        reg_pred = data['reg_pred'].astype(np.float64)
        reg_target = data['reg_target'].astype(np.float64)
        mid_prob = data['mid_prob']
        mid_target = data['mid_target']
        mid_logits = data['mid_logits'].astype(np.float64)
        mask = data['valid_mask'].astype(bool)
        assert np.isfinite(reg_pred).all()
        assert np.isfinite(mid_prob).all()
        assert np.isfinite(mid_logits).all()
        assert np.isin(mid_target[mask], [0, 1]).all()
        assert np.isin(reg_target[diag_original], [0, 1]).all()
        if reference_labels is None:
            reference_labels = {
                'reg_target': reg_target.copy(),
                'mid_target': mid_target.copy(),
                'valid_mask': mask.copy()
            }
        else:
            assert np.array_equal(reference_labels['reg_target'], reg_target)
            assert np.array_equal(reference_labels['mid_target'], mid_target)
            assert np.array_equal(reference_labels['valid_mask'], mask)
        mse = float(np.square(reg_pred - reg_target).mean())
        mae = float(np.abs(reg_pred - reg_target).mean())
        auc = float(roc_auc_score(reg_target[diag_original], reg_pred[diag_original]))
        parent_scores = reg_pred[diag_parent_indices]
        swapped_scores = reg_pred[diag_swapped_indices]
        rank_all = diagnosis_pair_ranking(parent_scores, swapped_scores)
        rank_single = diagnosis_pair_ranking(
            parent_scores[diag_pair_is_single],
            swapped_scores[diag_pair_is_single]
        )
        rank_multi = diagnosis_pair_ranking(
            parent_scores[~diag_pair_is_single],
            swapped_scores[~diag_pair_is_single]
        )
        for subset, ranking_result in [
            ('all_swaps', rank_all),
            ('single_swap', rank_single),
            ('multi_swap', rank_multi)
        ]:
            ranking_rows.append({'model': model_name, 'subset': subset, **ranking_result})
        y_true = mid_target[mask].astype(int)
        y_prob = mid_prob[mask]
        mid_ap = float(average_precision_score(y_true, y_prob))
        fixed = compute_diagnosis_mid_metrics(y_true, y_prob, threshold=0.5, original_round=True)
        frozen_threshold = float(diag_config['thresholds'][model_name])
        optimized = compute_diagnosis_mid_metrics(y_true, y_prob, threshold=frozen_threshold, original_round=False)
        threshold_rows.append({'model': model_name, 'threshold_type': 'fixed_0.5', **fixed})
        threshold_rows.append({'model': model_name, 'threshold_type': 'validation_selected', **optimized})
        predicted_positions = np.where(mask, mid_prob, -np.inf).argmax(axis=1)
        true_positions = mid_target.argmax(axis=1)
        pair_rows = diag_single_pairs['swapped_idx'].to_numpy(dtype=int)
        pair_positions = diag_single_pairs['padded_swap_idx'].to_numpy(dtype=int)
        assert mask[pair_rows, pair_positions].all()
        assert np.array_equal(true_positions[pair_rows], pair_positions)
        assert (mid_target[diag_single_swap].sum(axis=1) == 1).all()
        localization = float((predicted_positions[pair_rows] == pair_positions).mean())
        random_localization = float((1 / mask[pair_rows].sum(axis=1)).mean())
        pred_mid_fixed = np.round(mid_prob).astype(int)
        exact_match = float(((pred_mid_fixed == mid_target) | ~mask).all(axis=1).mean())
        item_bce = np.logaddexp(0, mid_logits) - mid_target * mid_logits
        mid_bce = float(((item_bce * mask).sum(axis=1) / mask.sum(axis=1)).mean())
        base_loss = mse + 0.2 * mid_bce
        for subset_name, subset_mask in [
            ('original_compatible', diag_original_positive),
            ('original_incompatible', diag_original_negative),
            ('single_swap', diag_single_swap),
            ('multi_swap', diag_multi_swap)
        ]:
            subset_error = reg_pred[subset_mask] - reg_target[subset_mask]
            subset_rows.append({
                'model': model_name,
                'subset': subset_name,
                'n_outfits': int(subset_mask.sum()),
                'mse': float(np.square(subset_error).mean()),
                'mae': float(np.abs(subset_error).mean()),
                'mean_prediction': float(reg_pred[subset_mask].mean())
            })
        diagnosis_rows.append({
            'model': model_name,
            'checkpoint_epoch': epochs,
            'n_outfits': len(diag_index),
            'n_valid_items': int(mask.sum()),
            'base_loss': base_loss,
            'mse': mse,
            'mae': mae,
            'auc': auc,
            'paired_ranking_all': rank_all['ranking_accuracy'],
            'paired_ranking_single': rank_single['ranking_accuracy'],
            'paired_ranking_multi': rank_multi['ranking_accuracy'],
            'mid_bce': mid_bce,
            'mid_ap': mid_ap,
            'mid_precision_05': fixed['precision'],
            'mid_recall_05': fixed['recall'],
            'mid_f1_05': fixed['f1'],
            'mid_accuracy_05': fixed['accuracy'],
            'validation_threshold': frozen_threshold,
            'mid_precision_val': optimized['precision'],
            'mid_recall_val': optimized['recall'],
            'mid_f1_val': optimized['f1'],
            'localization': localization,
            'random_localization': random_localization,
            'exact_match_05': exact_match
        })

    diagnosis_df = pd.DataFrame(diagnosis_rows)
    diagnosis_threshold_df = pd.DataFrame(threshold_rows)
    diagnosis_ranking_df = pd.DataFrame(ranking_rows)
    diagnosis_subset_df = pd.DataFrame(subset_rows)
    assert len(diagnosis_df) == 2
    diagnosis_df.to_csv(DIAG_OUTPUT_DIR / 'diagnosis_metrics.csv', index=False)
    diagnosis_threshold_df.to_csv(DIAG_OUTPUT_DIR / 'mid_threshold_metrics.csv', index=False)
    diagnosis_ranking_df.to_csv(DIAG_OUTPUT_DIR / 'paired_ranking_metrics.csv', index=False)
    diagnosis_subset_df.to_csv(DIAG_OUTPUT_DIR / 'compatibility_by_subset.csv', index=False)
    diag_comparison = diagnosis_df.set_index('model')
    m0 = diag_comparison.loc['M0-E2E']
    pl = diag_comparison.loc[PL_MODEL]
    comparison_rows = []
    for metric in [
        'mse',
        'mae',
        'auc',
        'paired_ranking_all',
        'paired_ranking_single',
        'mid_ap',
        'mid_f1_05',
        'mid_f1_val',
        'localization',
        'exact_match_05'
    ]:
        baseline = float(m0[metric])
        proposed = float(pl[metric])
        difference = proposed - baseline
        lower_is_better = metric in ['mse', 'mae']
        comparison_rows.append({
            'metric': metric,
            'M0-E2E': baseline,
            PL_MODEL: proposed,
            'difference': difference,
            'difference_pp': np.nan if lower_is_better else difference * 100,
            'better_model': 'Tie' if difference == 0 else PL_MODEL if (difference < 0 if lower_is_better else difference > 0) else 'M0-E2E'
        })

    diagnosis_delta_df = pd.DataFrame(comparison_rows)
    diagnosis_delta_df.to_csv(DIAG_OUTPUT_DIR / 'model_comparison.csv', index=False)
    print('\n========== Outfit Compatibility ==========')
    display(diagnosis_df[['model', 'mse', 'mae', 'auc', 'paired_ranking_all', 'paired_ranking_single']].round(6))
    print('\n========== Item-level MID ==========')
    display(diagnosis_df[[
        'model',
        'mid_ap',
        'mid_precision_05',
        'mid_recall_05',
        'mid_f1_05',
        'validation_threshold',
        'mid_f1_val'
    ]].round(6))
    print('\n========== Single-swap Localization ==========')
    display(diagnosis_df[['model', 'localization', 'random_localization']].round(6))
    print('\n========== Threshold Comparison ==========')
    display(diagnosis_threshold_df.round(6))
    print(f'\n========== {PL_MODEL} vs. M0-E2E ==========')
    display(diagnosis_delta_df.round(6))
    print('\n========== Compatibility by Subset ==========')
    display(diagnosis_subset_df.round(6))
    plot_metrics = [
        ('auc', 'Compatibility AUC'),
        ('paired_ranking_single', 'Single-swap Ranking'),
        ('mid_ap', 'MID Average Precision'),
        ('mid_f1_05', 'MID F1 @ 0.5'),
        ('mid_f1_val', 'MID F1 @ Val Threshold'),
        ('localization', 'Localization Accuracy')
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(plot_metrics))
    width = 0.35
    colors = {'M0-E2E': '#4C78A8', PL_MODEL: '#009E73'}
    for i, name in enumerate(DIAG_MODELS):
        values = [diag_comparison.loc[name, metric] * 100 for metric, _ in plot_metrics]
        bars = ax.bar(x + (i - 0.5) * width, values, width, label=name, color=colors[name])
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)

    ax.set_xticks(x, [label for _, label in plot_metrics], rotation=15, ha='right')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Final Held-out Test Diagnosis Performance')
    ax.set_ylim(0, 110)
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(DIAG_OUTPUT_DIR / 'final_test_diagnosis.svg', bbox_inches='tight')
    fig.savefig(DIAG_OUTPUT_DIR / 'final_test_diagnosis.png', dpi=300, bbox_inches='tight')
    plt.close()
    plt.close(fig)
    print('\n========== Final Diagnosis Evaluation ==========')
    print('Test Run ID:', DIAG_TEST_RUN_ID)
    print('Test outfits:', len(diag_index))
    print('Binary AUC outfits:', diag_original.sum())
    print('Ranking pairs:', len(diag_parent_indices))
    print('Localization pairs:', len(diag_single_pairs))
    print('Output:', DIAG_OUTPUT_DIR)

