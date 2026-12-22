"""比較訓練曲線。"""


def run(state):
    import config as cfg
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display

    E2E_RUN_ID = state.E2E_RUN_ID
    EXT_RUN_ID = state.EXT_RUN_ID
    valid_dataset = state.valid_dataset
    valid_df = state.valid_df

    V66_ROOT = cfg.PROJECT_ROOT
    V66_PARENT_ID = E2E_RUN_ID
    V66_EXT_ID = EXT_RUN_ID
    V66_PARENT_RESULT = V66_ROOT / 'results' / 'single_stage' / V66_PARENT_ID
    V66_PARENT_CKPT = V66_ROOT / 'checkpoints' / 'single_stage' / V66_PARENT_ID
    V66_EXT_RESULT = V66_PARENT_RESULT / 'optimized' / V66_EXT_ID
    V66_EXT_CKPT = V66_PARENT_CKPT / 'optimized' / V66_EXT_ID
    V66_EVAL_DIR = V66_EXT_RESULT / 'evaluation'
    V66_FIG_DIR = V66_EVAL_DIR / 'figures'
    V66_PRED_DIR = V66_EVAL_DIR / 'predictions'
    for directory in [V66_EVAL_DIR, V66_FIG_DIR, V66_PRED_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    V66_CONFIG = json.loads((V66_PARENT_RESULT / 'config.json').read_text())
    V66_EXT_CONFIG = json.loads((V66_EXT_RESULT / 'config.json').read_text())
    V66_MODELS = ['M0-E2E', 'M1-P-E2E', 'M1-PA-E2E', 'M1-PL-E2E', 'PL-T7', 'PL-T9']
    V66_REL_MODELS = V66_MODELS[1:]
    V66_COLORS = {
        'M0-E2E': '#7F8790',
        'M1-P-E2E': '#4C78A8',
        'M1-PA-E2E': '#E69F00',
        'M1-PL-E2E': '#009E73',
        'PL-T7': '#9B59B6',
        'PL-T9': '#D55E00'
    }
    V66_SHORT = {
        'M0-E2E': 'M0',
        'M1-P-E2E': 'P',
        'M1-PA-E2E': 'PA',
        'M1-PL-E2E': 'PL',
        'PL-T7': 'T7',
        'PL-T9': 'T9'
    }
    v66_original_history = pd.read_csv(V66_PARENT_RESULT / 'all_history.csv')
    v66_optimized_history = pd.read_csv(V66_EXT_RESULT / 'all_history.csv', dtype={'parameter_id': str})
    v66_history = pd.concat([v66_original_history, v66_optimized_history], ignore_index=True)
    assert len(v66_history) == 120
    assert not v66_history.duplicated(['model', 'epoch']).any()
    assert set(v66_history['model']) == set(V66_MODELS)
    for model in V66_MODELS:
        epochs = sorted(v66_history.loc[v66_history['model'] == model, 'epoch'].tolist())
        assert epochs == list(range(1, 21))

    v66_history = v66_history.sort_values(['model', 'epoch']).reset_index(drop=True)
    v66_history['val_mid_bce'] = (v66_history['val_base_loss'] - v66_history['val_mse']) / V66_CONFIG['mid_alpha']
    assert (v66_history['val_mid_bce'] >= -1e-07).all()
    v66_best = v66_history.sort_values(
        ['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
        ascending=[False, False, True, True]
    ).drop_duplicates('model').set_index('model').loc[V66_MODELS].reset_index()

    # 訓練結果與視覺化
    v66_final = v66_history[v66_history['epoch'] == 20].set_index('model').loc[V66_MODELS].reset_index()
    V66_BEST_EPOCHS = v66_best.set_index('model')['epoch'].to_dict()
    V66_METRICS = [
        'model',
        'epoch',
        'val_base_loss',
        'val_auc',
        'val_mae',
        'val_mid_ap',
        'val_mid_f1',
        'val_localization'
    ]
    print('========== 最佳 Checkpoint ==========')
    display(v66_best[V66_METRICS].round(6))
    print('========== 最終 Epoch ==========')
    display(v66_final[V66_METRICS].round(6))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 120,
        'svg.fonttype': 'none'
    })

    def v66_save_figure(fig, name):
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        for ext in ['png', 'svg']:
            fig.savefig(V66_FIG_DIR / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        plt.close(fig)

    def v66_plot_curve(ax, metric, title, models=None, percent=False, reference=None):
        if models is None:
            models = V66_MODELS
        scale = 100 if percent else 1
        for model in models:
            group = v66_history[v66_history['model'] == model]
            if group[metric].isna().all():
                continue
            ax.plot(
                group['epoch'],
                group[metric] * scale,
                color=V66_COLORS[model],
                linestyle='--' if model.startswith('PL-T') else '-',
                marker='o',
                markersize=3,
                linewidth=2,
                label=V66_SHORT[model]
            )
            best = group[group['epoch'] == V66_BEST_EPOCHS[model]]
            ax.scatter(
                best['epoch'],
                best[metric] * scale,
                marker='*',
                s=120,
                color=V66_COLORS[model],
                edgecolor='white',
                zorder=5
            )
        ax.axvline(10.5, color='#AAAAAA', linestyle=':')
        if reference is not None:
            ax.axhline(reference * scale, linestyle='--', color='#888888')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks(range(2, 21, 2))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    metrics = [
        ('val_auc', 'Compatibility AUC', False),
        ('val_mae', 'Compatibility MAE', False),
        ('val_mid_ap', 'MID Average Precision', False),
        ('val_mid_f1', 'MID F1 at Threshold 0.5', False),
        ('val_exact_match', 'Exact Match (%)', True),
        ('val_localization', 'Single-swap Localization (%)', True)
    ]
    for ax, (metric, title, percent) in zip(axes.flat, metrics):
        v66_plot_curve(ax, metric, title, percent=percent)

    fig.suptitle('Optimized Outfit Diagnosis Performance', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '01_diagnosis_performance')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    metrics = [
        ('train_base_loss', 'Training Base Loss'),
        ('val_base_loss', 'Validation Base Loss'),
        ('train_mse', 'Training Compatibility MSE'),
        ('val_mse', 'Validation Compatibility MSE'),
        ('train_mid_bce', 'Training MID BCE'),
        ('val_mid_bce', 'Validation MID BCE')
    ]
    for ax, (metric, title) in zip(axes.flat, metrics):
        v66_plot_curve(ax, metric, title)

    fig.suptitle('Training and Validation Loss', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '02_generalization')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    metrics = [
        ('val_D_swap', 'Swap-related Relation Decrease', None),
        ('val_D_other', 'Other Relation Decrease', 0),
        ('val_relative_gap', 'Relative Relation Gap', 0.1),
        ('val_other_drift', 'Unchanged-pair Relation Drift', None),
        ('val_score_std', 'Relation Score Variation', None),
        ('val_mean_sigmoid_derivative', 'Mean Sigmoid Derivative', 0.25)
    ]
    for ax, (metric, title, reference) in zip(axes.flat, metrics):
        v66_plot_curve(ax, metric, title, models=V66_REL_MODELS, reference=reference)

    fig.suptitle('Optimized Relation Learning', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '03_relation_learning')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    baseline = v66_history[v66_history['model'] == 'M1-PL-E2E'].set_index('epoch')
    metrics = [
        ('val_auc', 'AUC Improvement (pp)', 100, 1),
        ('val_mid_ap', 'MID AP Improvement (pp)', 100, 1),
        ('val_mid_f1', 'MID F1 Improvement (pp)', 100, 1),
        ('val_localization', 'Localization Improvement (pp)', 100, 1),
        ('val_base_loss', 'Base Loss Reduction', 1, -1),
        ('val_other_drift', 'Other Drift Reduction', 1, -1)
    ]
    for ax, (metric, title, scale, sign) in zip(axes.flat, metrics):
        for model in ['PL-T7', 'PL-T9']:
            group = v66_history[v66_history['model'] == model].set_index('epoch')
            delta = (group[metric] - baseline[metric]) * scale * sign
            ax.plot(delta.index, delta, marker='o', markersize=3, linewidth=2, color=V66_COLORS[model], label=model)
        ax.axhline(0, color='#888888', linestyle='--')
        ax.axvline(10.5, color='#AAAAAA', linestyle=':')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('Epoch-wise Improvement over Original PL', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '04_hpo_improvement')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    metrics = [
        ('val_auc', 'Compatibility AUC'),
        ('val_mae', 'Compatibility MAE'),
        ('val_mid_ap', 'MID AP'),
        ('val_mid_f1', 'MID F1'),
        ('val_localization', 'Localization'),
        ('val_base_loss', 'Validation Base Loss')
    ]
    x = np.arange(len(V66_MODELS))
    width = 0.35
    for ax, (metric, title) in zip(axes.flat, metrics):
        b1 = ax.bar(x - width / 2, v66_best[metric], width, color='#BCC4CE', label='Best')
        b2 = ax.bar(
            x + width / 2,
            v66_final[metric],
            width,
            color=[V66_COLORS[m] for m in V66_MODELS],
            label='Final'
        )
        ax.bar_label(b1, fmt='%.3f', fontsize=7)
        ax.bar_label(b2, fmt='%.3f', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([V66_SHORT[m] for m in V66_MODELS])
        ax.set_ylim(0, max(v66_best[metric].max(), v66_final[metric].max()) * 1.2)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('Best vs. Final Checkpoint Comparison', fontsize=16, fontweight='bold')
    v66_save_figure(fig, '05_best_vs_final')
    v66_history.to_csv(V66_EVAL_DIR / 'combined_history.csv', index=False)
    v66_best.to_csv(V66_EVAL_DIR / 'best_comparison.csv', index=False)
    v66_final.to_csv(V66_EVAL_DIR / 'final_comparison.csv', index=False)
    print('圖表位置：', V66_FIG_DIR)
    assert len(valid_dataset) == 11537
    assert len(valid_df) == 11537
    v66_valid = valid_df.reset_index(drop=True).copy()

    state.V66_BEST_EPOCHS = V66_BEST_EPOCHS
    state.V66_COLORS = V66_COLORS
    state.V66_CONFIG = V66_CONFIG
    state.V66_EVAL_DIR = V66_EVAL_DIR
    state.V66_EXT_CKPT = V66_EXT_CKPT
    state.V66_EXT_CONFIG = V66_EXT_CONFIG
    state.V66_EXT_ID = V66_EXT_ID
    state.V66_MODELS = V66_MODELS
    state.V66_PARENT_CKPT = V66_PARENT_CKPT
    state.V66_PARENT_ID = V66_PARENT_ID
    state.V66_PARENT_RESULT = V66_PARENT_RESULT
    state.V66_PRED_DIR = V66_PRED_DIR
    state.V66_SHORT = V66_SHORT
    state.v66_best = v66_best
    state.v66_final = v66_final
    state.v66_optimized_history = v66_optimized_history
    state.v66_save_figure = v66_save_figure
    state.v66_valid = v66_valid
