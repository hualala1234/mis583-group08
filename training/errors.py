"""門檻與錯誤分析。"""


def run(state):
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from matplotlib.ticker import MaxNLocator
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
    )

    ANALYSIS_DIR = state.ANALYSIS_DIR
    CHECKPOINT_ORDER = state.CHECKPOINT_ORDER
    COLORS = state.COLORS
    FIGURE_DIR = state.FIGURE_DIR
    MID_WEIGHT = state.MID_WEIGHT
    MODEL_ORDER = state.MODEL_ORDER
    N_EPOCHS = state.N_EPOCHS
    RUN_ID = state.RUN_ID
    config = state.config
    history = state.history
    predictions = state.predictions
    reference_indices = state.reference_indices
    reference_labels = state.reference_labels
    reference_mask = state.reference_mask

    # MID Threshold & Error Analysis
    print('Validation outfits:', len(reference_indices))
    print('Valid items:', reference_mask.sum())
    print('Positive rate:', reference_labels[reference_mask].mean())

    def evaluate_threshold(y_true, y_prob, threshold, original_round=False):
        if original_round:
            y_pred = np.round(y_prob).astype(int)
        else:
            y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            'threshold': float(threshold),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'accuracy': accuracy_score(y_true, y_pred),
            'predicted_positive_rate': y_pred.mean(),
            'actual_positive_rate': y_true.mean(),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp)
        }

    def find_best_threshold(y_true, y_prob):
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        precision_t = precision[:-1]
        recall_t = recall[:-1]
        denominator = precision_t + recall_t
        f1_values = np.divide(
            2 * precision_t * recall_t,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0
        )
        max_f1 = f1_values.max()
        best_indices = np.flatnonzero(np.isclose(f1_values, max_f1, rtol=0, atol=1e-12))
        best_idx = best_indices[-1]
        return {
            'precision_curve': precision,
            'recall_curve': recall,
            'thresholds': thresholds,
            'f1_curve': f1_values,
            'best_threshold': float(thresholds[best_idx]),
            'best_f1': float(f1_values[best_idx])
        }

    summary_rows = []
    threshold_rows = []
    distribution_rows = []
    calibration_rows = []
    for key, data in predictions.items():
        model, checkpoint = key
        y_true = data['y_true']
        y_prob = data['y_prob']
        curve = find_best_threshold(y_true, y_prob)
        fixed = evaluate_threshold(y_true, y_prob, threshold=0.5, original_round=True)
        optimized = evaluate_threshold(y_true, y_prob, threshold=curve['best_threshold'])
        ap = average_precision_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
        data['curve'] = curve
        data['fixed'] = fixed
        data['optimized'] = optimized
        summary_rows.append({
            'model': model,
            'checkpoint': checkpoint,
            'epoch': data['epoch'],
            'AP': ap,
            'precision_at_05': fixed['precision'],
            'recall_at_05': fixed['recall'],
            'F1_at_05': fixed['f1'],
            'optimal_threshold': curve['best_threshold'],
            'precision_at_optimal': optimized['precision'],
            'recall_at_optimal': optimized['recall'],
            'F1_at_optimal': optimized['f1'],
            'F1_gain_pp': (optimized['f1'] - fixed['f1']) * 100,
            'positive_rate_true': fixed['actual_positive_rate'],
            'positive_rate_at_05': fixed['predicted_positive_rate'],
            'positive_rate_at_optimal': optimized['predicted_positive_rate'],
            'brier_score': brier
        })
        for mode, result in [('default_0.5', fixed), ('validation_optimal', optimized)]:
            threshold_rows.append({
                'model': model,
                'checkpoint': checkpoint,
                'epoch': data['epoch'],
                'threshold_mode': mode,
                **result
            })
        for label in [0, 1]:
            scores = y_prob[y_true == label]
            distribution_rows.append({
                'model': model,
                'checkpoint': checkpoint,
                'epoch': data['epoch'],
                'ground_truth': label,
                'count': len(scores),
                'mean': scores.mean(),
                'std': scores.std(),
                'q05': np.quantile(scores, 0.05),
                'q25': np.quantile(scores, 0.25),
                'median': np.median(scores),
                'q75': np.quantile(scores, 0.75),
                'q95': np.quantile(scores, 0.95),
                'fraction_above_05': (scores > 0.5).mean()
            })
        fraction_positive, mean_predicted = calibration_curve(y_true, y_prob, n_bins=10, strategy='uniform')
        data['calibration'] = (mean_predicted, fraction_positive)
        for mean_p, fraction_p in zip(mean_predicted, fraction_positive):
            calibration_rows.append({
                'model': model,
                'checkpoint': checkpoint,
                'epoch': data['epoch'],
                'mean_predicted_probability': mean_p,
                'fraction_positive': fraction_p
            })

    summary = pd.DataFrame(summary_rows)
    threshold_summary = pd.DataFrame(threshold_rows)
    distribution_summary = pd.DataFrame(distribution_rows)
    calibration_summary = pd.DataFrame(calibration_rows)
    print('\n========== MID Error Analysis ==========')
    display(summary.round(6))
    print('\n========== Confusion Matrix Summary ==========')
    display(threshold_summary.round(6))
    print('\n========== Score Distribution ==========')
    display(distribution_summary.round(6))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.fontsize': 9,
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'svg.fonttype': 'none'
    })

    def save_error_figure(fig, name):
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        for extension in ['png', 'svg']:
            fig.savefig(FIGURE_DIR / f'{name}.{extension}', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        plt.close(fig)

    def checkpoint_title(checkpoint):
        return 'Best Checkpoint' if checkpoint == 'best' else f'Final Checkpoint (Epoch {N_EPOCHS})'

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        for model in MODEL_ORDER:
            data = predictions[model, checkpoint]
            curve = data['curve']
            ap = average_precision_score(data['y_true'], data['y_prob'])
            ax.step(
                curve['recall_curve'],
                curve['precision_curve'],
                where='post',
                color=COLORS[model],
                linewidth=2,
                label=f'{model} (AP={ap:.4f})'
            )
            fixed = data['fixed']
            ax.scatter(
                fixed['recall'],
                fixed['precision'],
                color=COLORS[model],
                marker='o',
                s=65,
                edgecolor='white',
                zorder=5
            )
        prevalence = reference_labels[reference_mask].mean()
        ax.axhline(prevalence, linestyle='--', color='#AAAAAA', label=f'Positive prevalence ({prevalence:.3f})')
        ax.set_title(checkpoint_title(checkpoint))
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('MID Precision-Recall Curves', fontsize=15, fontweight='bold')
    save_error_figure(fig, '01_precision_recall')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        for model in MODEL_ORDER:
            data = predictions[model, checkpoint]
            curve = data['curve']
            ax.step(
                curve['thresholds'],
                curve['f1_curve'],
                where='pre',
                color=COLORS[model],
                linewidth=2,
                label=model
            )
            ax.scatter(
                curve['best_threshold'],
                curve['best_f1'],
                marker='*',
                s=180,
                color=COLORS[model],
                edgecolor='white',
                zorder=6
            )
            ax.annotate(
                f"{curve['best_threshold']:.3f}",
                (curve['best_threshold'], curve['best_f1']),
                xytext=(5, 8),
                textcoords='offset points',
                fontsize=9,
                color=COLORS[model]
            )
            ax.scatter(0.5, data['fixed']['f1'], color=COLORS[model], marker='o', s=65, zorder=5)
        ax.axvline(0.5, linestyle='--', color='#888888', label='Default threshold = 0.5')
        ax.set_title(checkpoint_title(checkpoint))
        ax.set_xlabel('Classification Threshold')
        ax.set_ylabel('F1 Score')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('MID F1 vs. Classification Threshold', fontsize=15, fontweight='bold')
    save_error_figure(fig, '02_f1_vs_threshold')
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    x = np.arange(len(MODEL_ORDER))
    width = 0.34
    for row_idx, checkpoint in enumerate(CHECKPOINT_ORDER):
        group = summary[summary['checkpoint'] == checkpoint].set_index('model').loc[MODEL_ORDER]
        for col_idx, metric in enumerate(['precision', 'recall', 'F1']):
            ax = axes[row_idx, col_idx]
            fixed = group[f'{metric}_at_05'].to_numpy()
            optimized = group[f'{metric}_at_optimal'].to_numpy()
            b1 = ax.bar(x - width / 2, fixed, width, color='#BFC5CC', label='Threshold 0.5')
            b2 = ax.bar(
                x + width / 2,
                optimized,
                width,
                color=[COLORS[m] for m in MODEL_ORDER],
                label='Validation-optimal'
            )
            ax.bar_label(b1, fmt='%.3f', fontsize=8)
            ax.bar_label(b2, fmt='%.3f', fontsize=8)
            ax.set_title(f'{checkpoint_title(checkpoint)} — {metric.title()}')
            ax.set_xticks(x)
            ax.set_xticklabels(MODEL_ORDER, rotation=15)
            ax.set_ylim(0, 1.1)
            ax.grid(axis='y', alpha=0.2)
            ax.set_axisbelow(True)
            ax.legend(frameon=False)

    fig.suptitle('Threshold-dependent Classification Performance', fontsize=15, fontweight='bold')
    save_error_figure(fig, '03_precision_recall_f1')
    fig, axes = plt.subplots(len(MODEL_ORDER), 2, figsize=(13, 4.5 * len(MODEL_ORDER)), squeeze=False, sharex=True)
    bins = np.linspace(0, 1, 41)
    for row_idx, model in enumerate(MODEL_ORDER):
        for col_idx, checkpoint in enumerate(CHECKPOINT_ORDER):
            ax = axes[row_idx, col_idx]
            data = predictions[model, checkpoint]
            y_true = data['y_true']
            y_prob = data['y_prob']
            ax.hist(
                y_prob[y_true == 0],
                bins=bins,
                density=True,
                alpha=0.5,
                color='#4C78A8',
                label='Compatible (Label 0)'
            )
            ax.hist(
                y_prob[y_true == 1],
                bins=bins,
                density=True,
                alpha=0.5,
                color='#E69F00',
                label='Mismatching (Label 1)'
            )
            ax.axvline(0.5, color='#555555', linestyle='--', linewidth=1.5, label='Default threshold')
            optimal = data['curve']['best_threshold']
            ax.axvline(optimal, color='#009E73', linestyle='-.', linewidth=1.5, label=f'Optimal = {optimal:.3f}')
            ax.set_title(f"{model} | {checkpoint} | Epoch {data['epoch']}")
            ax.set_xlabel('Predicted MID Probability')
            ax.set_ylabel('Density')
            ax.set_xlim(0, 1)
            ax.grid(axis='y', alpha=0.2)
            ax.legend(frameon=False)

    fig.suptitle('MID Probability Distribution by Ground Truth', fontsize=15, fontweight='bold')
    save_error_figure(fig, '04_score_distribution')
    for checkpoint in CHECKPOINT_ORDER:
        fig, axes = plt.subplots(len(MODEL_ORDER), 2, figsize=(10, 4.3 * len(MODEL_ORDER)), squeeze=False)
        for row_idx, model in enumerate(MODEL_ORDER):
            data = predictions[model, checkpoint]
            for col_idx, mode in enumerate(['fixed', 'optimized']):
                ax = axes[row_idx, col_idx]
                result = data[mode]
                cm = np.array([[result['TN'], result['FP']], [result['FN'], result['TP']]])
                cm_normalized = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
                ax.imshow(cm_normalized, cmap='Blues', vmin=0, vmax=1)
                for i in range(2):
                    for j in range(2):
                        value = cm_normalized[i, j]
                        ax.text(
                            j,
                            i,
                            f'{cm[i, j]:,}\n({value:.1%})',
                            ha='center',
                            va='center',
                            color='white' if value > 0.55 else '#333333',
                            fontsize=12
                        )
                ax.set_xticks([0, 1])
                ax.set_xticklabels(['Compatible', 'Mismatch'])
                ax.set_yticks([0, 1])
                ax.set_yticklabels(['Compatible', 'Mismatch'])
                ax.set_xlabel('Prediction')
                ax.set_ylabel('Ground Truth')
                ax.set_title(f"{model}\nThreshold={result['threshold']:.3f} | F1={result['f1']:.4f}")
        fig.suptitle(f'MID Confusion Matrices — {checkpoint_title(checkpoint)}', fontsize=15, fontweight='bold')
        save_error_figure(fig, f'05_confusion_matrix_{checkpoint}')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        group = summary[summary['checkpoint'] == checkpoint].set_index('model').loc[MODEL_ORDER]
        fixed_rate = group['positive_rate_at_05'].to_numpy() * 100
        optimal_rate = group['positive_rate_at_optimal'].to_numpy() * 100
        true_rate = group['positive_rate_true'].iloc[0] * 100
        b1 = ax.bar(x - width / 2, fixed_rate, width, color='#BFC5CC', label='Threshold 0.5')
        b2 = ax.bar(
            x + width / 2,
            optimal_rate,
            width,
            color=[COLORS[m] for m in MODEL_ORDER],
            label='Validation-optimal'
        )
        ax.bar_label(b1, fmt='%.1f%%', fontsize=8)
        ax.bar_label(b2, fmt='%.1f%%', fontsize=8)
        ax.axhline(true_rate, linestyle='--', color='#555555', label=f'Actual positive rate = {true_rate:.1f}%')
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER, rotation=15)
        ax.set_ylabel('Predicted Positive Rate (%)')
        ax.set_title(checkpoint_title(checkpoint))
        ax.set_ylim(0, max(fixed_rate.max(), optimal_rate.max(), true_rate) * 1.2)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('Predicted vs. Actual Mismatch Rate', fontsize=15, fontweight='bold')
    save_error_figure(fig, '06_positive_rate')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        ax.plot([0, 1], [0, 1], color='#999999', linestyle='--', label='Perfect calibration')
        for model in MODEL_ORDER:
            data = predictions[model, checkpoint]
            mean_predicted, fraction_positive = data['calibration']
            brier = brier_score_loss(data['y_true'], data['y_prob'])
            ax.plot(
                mean_predicted,
                fraction_positive,
                marker='o',
                color=COLORS[model],
                linewidth=2,
                label=f'{model} (Brier={brier:.4f})'
            )
        ax.set_title(checkpoint_title(checkpoint))
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Observed Positive Fraction')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('MID Probability Calibration', fontsize=15, fontweight='bold')
    save_error_figure(fig, '07_probability_calibration')
    loss_history = history.copy()
    loss_history['val_mid_bce'] = (loss_history['val_base_loss'] - loss_history['val_mse']) / MID_WEIGHT
    loss_history['val_weighted_mid_bce'] = MID_WEIGHT * loss_history['val_mid_bce']
    loss_history['train_weighted_mid_bce'] = MID_WEIGHT * loss_history['train_mid_bce']
    assert (loss_history['val_mid_bce'] >= -1e-07).all()
    for key, data in predictions.items():
        model, checkpoint = key
        row = loss_history[(loss_history['model'] == model) & (loss_history['epoch'] == data['epoch'])].iloc[0]
        recovered_bce = row['val_mid_bce']
        inferred_bce = data['metrics']['val_mid_bce']
        if not np.isclose(recovered_bce, inferred_bce, rtol=0, atol=0.0001):
            print('[WARNING] BCE mismatch:', model, checkpoint, recovered_bce, inferred_bce)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    loss_metrics = [
        ('train_mse', 'Training Compatibility MSE'),
        ('val_mse', 'Validation Compatibility MSE'),
        ('train_mid_bce', 'Training MID BCE'),
        ('val_mid_bce', 'Validation MID BCE')
    ]
    for ax, (metric, title) in zip(axes.flat, loss_metrics):
        for model in MODEL_ORDER:
            group = loss_history[loss_history['model'] == model].sort_values('epoch')
            ax.plot(
                group['epoch'],
                group[metric],
                marker='o',
                markersize=3,
                linewidth=2,
                color=COLORS[model],
                label=model
            )
        ax.axvline(config['step_size'] + 0.5, color='#AAAAAA', linestyle=':', label='LR decay')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('Compatibility and MID Loss Decomposition', fontsize=15, fontweight='bold')
    save_error_figure(fig, '08_loss_decomposition')
    loss_rows = []
    for key, data in predictions.items():
        model, checkpoint = key
        metrics = data['metrics']
        loss_rows.append({
            'model': model,
            'checkpoint': checkpoint,
            'epoch': data['epoch'],
            'val_mse': metrics['val_mse'],
            'val_mid_bce': metrics['val_mid_bce'],
            'val_weighted_mid_bce': MID_WEIGHT * metrics['val_mid_bce'],
            'val_base_loss': metrics['val_base_loss']
        })

    loss_summary = pd.DataFrame(loss_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        group = loss_summary[loss_summary['checkpoint'] == checkpoint].set_index('model').loc[MODEL_ORDER]
        mse_values = group['val_mse'].to_numpy()
        bce_values = group['val_weighted_mid_bce'].to_numpy()
        ax.bar(x, mse_values, width=0.55, color='#4C78A8', label='Compatibility MSE')
        ax.bar(x, bce_values, bottom=mse_values, width=0.55, color='#E69F00', label=f'{MID_WEIGHT} × MID BCE')
        totals = mse_values + bce_values
        for i, total in enumerate(totals):
            ax.text(i, total + 0.005, f'{total:.4f}', ha='center', fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER, rotation=15)
        ax.set_ylim(0, totals.max() * 1.2)
        ax.set_title(checkpoint_title(checkpoint))
        ax.set_ylabel('Validation Base Loss')
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)

    fig.suptitle('Validation Base Loss Composition', fontsize=15, fontweight='bold')
    save_error_figure(fig, '09_base_loss_components')
    print('\n========== Validation Loss Components ==========')
    display(loss_summary.round(6))
    comparison_rows = []
    for checkpoint in CHECKPOINT_ORDER:
        group = summary[summary['checkpoint'] == checkpoint]
        baseline = group[group['model'] == 'M0-E2E'].iloc[0]
        for _, row in group.iterrows():
            comparison_rows.append({
                'model': row['model'],
                'checkpoint': checkpoint,
                'epoch': row['epoch'],
                'AP_delta_pp': (row['AP'] - baseline['AP']) * 100,
                'default_F1_delta_pp': (row['F1_at_05'] - baseline['F1_at_05']) * 100,
                'optimized_F1_delta_pp': (row['F1_at_optimal'] - baseline['F1_at_optimal']) * 100,
                'optimal_threshold': row['optimal_threshold'],
                'F1_gain_pp': row['F1_gain_pp']
            })

    baseline_comparison = pd.DataFrame(comparison_rows)
    print('\n========== F1 Recovery Analysis ==========')
    display(baseline_comparison.round(6))
    tables = {
        'mid_error_summary.csv': summary,
        'threshold_metrics.csv': threshold_summary,
        'score_distribution.csv': distribution_summary,
        'probability_calibration.csv': calibration_summary,
        'loss_decomposition_history.csv': loss_history,
        'loss_components.csv': loss_summary,
        'baseline_comparison.csv': baseline_comparison
    }
    for filename, dataframe in tables.items():
        dataframe.to_csv(ANALYSIS_DIR / filename, index=False)

    threshold_config = {
        'run_id': RUN_ID,
        'selection_split': 'valid',
        'selection_metric': 'max_item_level_f1',
        'tie_break': 'highest_threshold',
        'thresholds': {}
    }
    for key, data in predictions.items():
        model, checkpoint = key
        threshold_config['thresholds'][f'{model}_{checkpoint}'] = {
            'model': model,
            'checkpoint': checkpoint,
            'epoch': data['epoch'],
            'threshold': data['curve']['best_threshold'],
            'validation_f1': data['optimized']['f1']
        }

    (ANALYSIS_DIR / 'validation_thresholds.json').write_text(
        json.dumps(threshold_config, indent=4),
        encoding='utf-8'
    )
    print('\n========== Error Analysis Completed ==========')
    print('Run ID:', RUN_ID)
    print('Analysis directory:', ANALYSIS_DIR)
    print('Figure directory:', FIGURE_DIR)

