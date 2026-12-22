"""選擇MID門檻。"""


def run(state):
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        precision_recall_curve,
    )

    V66_COLORS = state.V66_COLORS
    V66_EVAL_DIR = state.V66_EVAL_DIR
    V66_EXT_ID = state.V66_EXT_ID
    V66_MODELS = state.V66_MODELS
    V66_PARENT_ID = state.V66_PARENT_ID
    V66_SHORT = state.V66_SHORT
    reference_mask = state.reference_mask
    reference_target = state.reference_target
    v66_predictions = state.v66_predictions
    v66_save_figure = state.v66_save_figure
    v66_threshold_metrics = state.v66_threshold_metrics

    # 分類門檻與錯誤分析
    summary_rows = []
    confusion_rows = []
    for (model, kind), data in v66_predictions.items():
        y_true = data['y_true']
        y_prob = data['y_prob']
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        p = precision[:-1]
        r = recall[:-1]
        f1_curve = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
        best_idx = np.flatnonzero(np.isclose(f1_curve, f1_curve.max(), rtol=0, atol=1e-12))[-1]
        optimal_threshold = float(thresholds[best_idx])
        fixed = v66_threshold_metrics(y_true, y_prob, threshold=0.5, original_round=True)
        optimized = v66_threshold_metrics(y_true, y_prob, threshold=optimal_threshold)
        data.update({
            'precision_curve': precision,
            'recall_curve': recall,
            'thresholds': thresholds,
            'f1_curve': f1_curve,
            'fixed': fixed,
            'optimized': optimized,
            'ap': average_precision_score(y_true, y_prob),
            'brier': brier_score_loss(y_true, y_prob)
        })
        summary_rows.append({
            'model': model,
            'checkpoint': kind,
            'epoch': data['epoch'],
            'AP': data['ap'],
            'Localization': data['localization_correct'].mean(),
            'precision_at_05': fixed['precision'],
            'recall_at_05': fixed['recall'],
            'F1_at_05': fixed['f1'],
            'optimal_threshold': optimal_threshold,
            'precision_at_optimal': optimized['precision'],
            'recall_at_optimal': optimized['recall'],
            'F1_at_optimal': optimized['f1'],
            'F1_gain_pp': (optimized['f1'] - fixed['f1']) * 100,
            'positive_rate_true': y_true.mean(),
            'positive_rate_at_05': fixed['predicted_positive_rate'],
            'positive_rate_at_optimal': optimized['predicted_positive_rate'],
            'FPR_at_05': fixed['false_positive_rate'],
            'FPR_at_optimal': optimized['false_positive_rate'],
            'brier_score': data['brier']
        })
        for mode, result in [('default', fixed), ('optimized', optimized)]:
            confusion_rows.append({
                'model': model,
                'checkpoint': kind,
                'epoch': data['epoch'],
                'mode': mode,
                **result
            })

    v66_threshold_summary = pd.DataFrame(summary_rows)
    v66_confusion_summary = pd.DataFrame(confusion_rows)
    print('========== 最佳 Checkpoint 分類效能 ==========')
    display(v66_threshold_summary[v66_threshold_summary['checkpoint'] == 'best'].round(6))
    print('========== 最終 Checkpoint 分類效能 ==========')
    display(v66_threshold_summary[v66_threshold_summary['checkpoint'] == 'last'].round(6))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, kind in zip(axes, ['best', 'last']):
        for model in V66_MODELS:
            data = v66_predictions[model, kind]
            ax.step(
                data['recall_curve'],
                data['precision_curve'],
                where='post',
                color=V66_COLORS[model],
                linewidth=2,
                label=f"{V66_SHORT[model]} (AP={data['ap']:.4f})"
            )
            ax.scatter(
                data['fixed']['recall'],
                data['fixed']['precision'],
                color=V66_COLORS[model],
                s=45,
                edgecolor='white',
                zorder=5
            )
        prevalence = reference_target[reference_mask].mean()
        ax.axhline(prevalence, linestyle='--', color='#999999', label=f'Prevalence={prevalence:.3f}')
        ax.set_title('Best Checkpoint' if kind == 'best' else 'Epoch 20')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle('Optimized MID Precision-Recall Curves', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '06_precision_recall')
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, kind in zip(axes, ['best', 'last']):
        for model in V66_MODELS:
            data = v66_predictions[model, kind]
            ax.step(
                data['thresholds'],
                data['f1_curve'],
                where='pre',
                color=V66_COLORS[model],
                linewidth=2,
                label=f"{V66_SHORT[model]} (t={data['optimized']['threshold']:.3f})"
            )
            ax.scatter(
                data['optimized']['threshold'],
                data['optimized']['f1'],
                marker='*',
                s=120,
                color=V66_COLORS[model],
                edgecolor='white',
                zorder=5
            )
            ax.scatter(0.5, data['fixed']['f1'], color=V66_COLORS[model], s=45)
        ax.axvline(0.5, linestyle='--', color='#999999')
        ax.set_title('Best Checkpoint' if kind == 'best' else 'Epoch 20')
        ax.set_xlabel('Classification Threshold')
        ax.set_ylabel('F1')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle('Optimized MID F1 vs. Threshold', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '07_f1_vs_threshold')
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    metrics = [
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('F1', 'F1'),
        ('positive_rate', 'Predicted Positive Rate')
    ]
    x = np.arange(len(V66_MODELS))
    for i, kind in enumerate(['best', 'last']):
        group = v66_threshold_summary[v66_threshold_summary['checkpoint'] == kind].set_index('model').loc[V66_MODELS]
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            b1 = ax.bar(x - 0.17, group[f'{metric}_at_05'], 0.34, color='#BCC4CE', label='Threshold 0.5')
            b2 = ax.bar(
                x + 0.17,
                group[f'{metric}_at_optimal'],
                0.34,
                color=[V66_COLORS[m] for m in V66_MODELS],
                label='Validation-optimal'
            )
            ax.bar_label(b1, fmt='%.3f', fontsize=7)
            ax.bar_label(b2, fmt='%.3f', fontsize=7)
            if metric == 'positive_rate':
                ax.axhline(
                    group['positive_rate_true'].iloc[0],
                    linestyle='--',
                    color='#888888',
                    label='Actual positive rate'
                )
            ax.set_xticks(x)
            ax.set_xticklabels([V66_SHORT[m] for m in V66_MODELS])
            ax.set_ylim(0, 1.1)
            ax.set_title(f'{kind.title()} — {title}')
            ax.grid(axis='y', alpha=0.2)
            ax.legend(frameon=False, fontsize=8)

    fig.suptitle('Threshold-dependent Classification Performance', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '08_threshold_comparison')
    focus_models = ['M0-E2E', 'M1-PL-E2E', 'PL-T7', 'PL-T9']
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True)
    for i, model in enumerate(focus_models):
        for j, kind in enumerate(['best', 'last']):
            ax = axes[i, j]
            data = v66_predictions[model, kind]
            y_true = data['y_true']
            y_prob = data['y_prob']
            ax.hist(
                y_prob[y_true == 0],
                bins=np.linspace(0, 1, 41),
                density=True,
                alpha=0.5,
                color='#4C78A8',
                label='Label 0'
            )
            ax.hist(
                y_prob[y_true == 1],
                bins=np.linspace(0, 1, 41),
                density=True,
                alpha=0.5,
                color='#E69F00',
                label='Label 1'
            )
            threshold = data['optimized']['threshold']
            ax.axvline(0.5, linestyle='--', color='#888888')
            ax.axvline(threshold, linestyle='-.', color='#009E73', label=f'Optimal={threshold:.3f}')
            ax.set_title(f'{model} | {kind}')
            ax.set_xlabel('MID Probability')
            ax.set_ylabel('Density')
            ax.legend(frameon=False)

    fig.suptitle('MID Score Distribution after HPO', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '09_score_distribution')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, kind in zip(axes, ['best', 'last']):
        ax.plot([0, 1], [0, 1], linestyle='--', color='#AAAAAA', label='Perfect calibration')
        for model in V66_MODELS:
            data = v66_predictions[model, kind]
            fraction, mean_probability = calibration_curve(
                data['y_true'],
                data['y_prob'],
                n_bins=10,
                strategy='uniform'
            )
            ax.plot(
                mean_probability,
                fraction,
                marker='o',
                color=V66_COLORS[model],
                label=f"{V66_SHORT[model]} (Brier={data['brier']:.4f})"
            )
        ax.set_title(kind.title())
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Observed Positive Fraction')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle('MID Probability Calibration', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '10_probability_calibration')
    v66_threshold_summary.to_csv(V66_EVAL_DIR / 'threshold_summary.csv', index=False)
    v66_confusion_summary.to_csv(V66_EVAL_DIR / 'confusion_matrix_summary.csv', index=False)
    v66_threshold_config = {
        'parent_run_id': V66_PARENT_ID,
        'extension_run_id': V66_EXT_ID,
        'selection_split': 'valid',
        'selection_metric': 'max_item_level_f1',
        'threshold_rule': 'probability >= threshold',
        'thresholds': {}
    }
    for (model, kind), data in v66_predictions.items():
        v66_threshold_config['thresholds'][f'{model}_{kind}'] = {
            'epoch': data['epoch'],
            'threshold': data['optimized']['threshold'],
            'validation_f1': data['optimized']['f1']
        }

    (V66_EVAL_DIR / 'validation_thresholds.json').write_text(
        json.dumps(v66_threshold_config, indent=4),
        encoding='utf-8'
    )

