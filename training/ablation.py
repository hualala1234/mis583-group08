"""訓練P與PA並比較消融結果。"""


def run(state):
    import gc
    import json
    import pandas as pd
    import torch
    from IPython.display import display

    E2E_CKPT_DIR = state.E2E_CKPT_DIR
    E2E_CONFIG = state.E2E_CONFIG
    E2E_EPOCHS = state.E2E_EPOCHS
    E2E_EXPERIMENTS = state.E2E_EXPERIMENTS
    E2E_MARGIN = state.E2E_MARGIN
    E2E_RESULT_DIR = state.E2E_RESULT_DIR
    E2E_RUN_ID = state.E2E_RUN_ID
    REL_MARGIN = state.REL_MARGIN
    UPDATES = state.UPDATES
    train_e2e = state.train_e2e

    assert E2E_EPOCHS == 20
    assert REL_MARGIN == E2E_MARGIN

    saved_config = json.loads((E2E_RESULT_DIR / 'config.json').read_text())
    assert saved_config == E2E_CONFIG
    print('Run ID:', E2E_RUN_ID)
    ABLATION_RUN_MODELS = ['M1-P-E2E', 'M1-PA-E2E']
    for name, kind, weight in E2E_EXPERIMENTS:
        if name not in ABLATION_RUN_MODELS:
            continue
        print(f'\n========== Ablation: {name} ==========')
        train_e2e(name, kind, weight)
        gc.collect()
        torch.cuda.empty_cache()

    ABLATION_MODEL_ORDER = ['M0-E2E', 'M1-P-E2E', 'M1-PA-E2E', 'M1-PL-E2E']
    ablation_histories = []
    for name in ABLATION_MODEL_ORDER:
        history_path = E2E_RESULT_DIR / name / 'history.csv'
        assert history_path.exists(), f'Missing history: {name}'
        model_history = pd.read_csv(history_path)
        assert len(model_history) == E2E_EPOCHS
        assert model_history['model'].eq(name).all()
        assert model_history['epoch'].tolist() == list(range(1, E2E_EPOCHS + 1))
        assert model_history['optimizer_updates'].tolist() == [epoch * UPDATES for epoch in range(1, E2E_EPOCHS + 1)]
        for checkpoint in ['best', 'last']:
            assert (E2E_CKPT_DIR / name / f'{checkpoint}.pt').exists()
        ablation_histories.append(model_history)

    ablation_history = pd.concat(ablation_histories, ignore_index=True)
    assert len(ablation_history) == 80
    assert not ablation_history.duplicated(['model', 'epoch']).any()
    ablation_history.to_csv(E2E_RESULT_DIR / 'all_history.csv', index=False)

    # Complete Single-stage Ablation
    ablation_best = ablation_history.sort_values(
        by=['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
        ascending=[False, False, True, True]
    ).drop_duplicates('model').set_index('model').loc[ABLATION_MODEL_ORDER].reset_index()
    ablation_final = ablation_history[ablation_history['epoch'] == E2E_EPOCHS].set_index('model').loc[ABLATION_MODEL_ORDER].reset_index()
    COMPARISON_COLUMNS = [
        'model',
        'epoch',
        'val_base_loss',
        'val_auc',
        'val_mae',
        'val_mid_ap',
        'val_mid_f1',
        'val_localization'
    ]
    print('\n========== Best Checkpoint Comparison ==========')
    display(ablation_best[COMPARISON_COLUMNS].round(6))
    print('\n========== Final Epoch Comparison ==========')
    display(ablation_final[COMPARISON_COLUMNS].round(6))
    RELATION_COLUMNS = [
        'model',
        'epoch',
        'val_D_swap',
        'val_D_other',
        'val_relative_gap',
        'val_other_drift',
        'val_absolute_hinge_active',
        'val_relative_hinge_active',
        'val_score_mean',
        'val_score_std',
        'val_mean_sigmoid_derivative',
        'val_score_below_001',
        'val_score_above_099'
    ]
    available_relation_columns = [col for col in RELATION_COLUMNS if col in ablation_best.columns]
    print('\n========== Best Relation Diagnostics ==========')
    display(ablation_best[available_relation_columns].round(6))
    print('\n========== Final Relation Diagnostics ==========')
    display(ablation_final[available_relation_columns].round(6))
    ABLATION_COMPARISONS = [
        ('M0-E2E', 'M1-P-E2E', 'Pairwise + Fusion'),
        ('M1-P-E2E', 'M1-PA-E2E', 'Absolute Loss'),
        ('M1-P-E2E', 'M1-PL-E2E', 'Relative Loss'),
        ('M1-PA-E2E', 'M1-PL-E2E', 'Relative vs. Absolute'),
        ('M0-E2E', 'M1-PL-E2E', 'Overall Contribution')
    ]

    def calculate_ablation_contribution(table, checkpoint_type):
        table = table.set_index('model')
        rows = []
        for baseline, proposed, contribution in ABLATION_COMPARISONS:
            base = table.loc[baseline]
            prop = table.loc[proposed]
            rows.append({
                'checkpoint': checkpoint_type,
                'contribution': contribution,
                'baseline': baseline,
                'proposed': proposed,
                'baseline_epoch': int(base['epoch']),
                'proposed_epoch': int(prop['epoch']),
                'AUC_delta_pp': (prop['val_auc'] - base['val_auc']) * 100,
                'MID_AP_delta_pp': (prop['val_mid_ap'] - base['val_mid_ap']) * 100,
                'MID_F1_delta_pp': (prop['val_mid_f1'] - base['val_mid_f1']) * 100,
                'Localization_delta_pp': (prop['val_localization'] - base['val_localization']) * 100,
                'MAE_reduction': base['val_mae'] - prop['val_mae'],
                'Base_Loss_reduction': base['val_base_loss'] - prop['val_base_loss'],
                'Relative_Gap_delta': prop['val_relative_gap'] - base['val_relative_gap'],
                'Other_Drift_reduction': base['val_other_drift'] - prop['val_other_drift']
            })
        return pd.DataFrame(rows)

    best_contribution = calculate_ablation_contribution(ablation_best, 'best')
    final_contribution = calculate_ablation_contribution(ablation_final, 'final')
    ablation_contribution = pd.concat([best_contribution, final_contribution], ignore_index=True)
    print('\n========== Best Checkpoint Contributions ==========')
    display(best_contribution.round(6))
    print('\n========== Equal-budget Contributions ==========')
    display(final_contribution.round(6))
    same_epoch_comparison = ablation_history[ablation_history['epoch'].isin([5, 6, 9, 10, 15, 20])].copy()
    print('\n========== Same-Epoch 9 Comparison ==========')
    display(same_epoch_comparison.loc[same_epoch_comparison['epoch'] == 9, COMPARISON_COLUMNS].round(6))
    tables_to_save = {
        'best_comparison.csv': ablation_best,
        'final_comparison.csv': ablation_final,
        'best_relation_diagnostics.csv': ablation_best[available_relation_columns],
        'final_relation_diagnostics.csv': ablation_final[available_relation_columns],
        'ablation_contribution.csv': ablation_contribution,
        'same_epoch_comparison.csv': same_epoch_comparison
    }
    for filename, dataframe in tables_to_save.items():
        dataframe.to_csv(E2E_RESULT_DIR / filename, index=False)

    print('\n========== Single-stage Ablation Completed ==========')
    print('Run ID:', E2E_RUN_ID)
    print('Models:', ABLATION_MODEL_ORDER)
    print('Epochs per model:', E2E_EPOCHS)
    print('Total history rows:', len(ablation_history))
    print('Checkpoint directory:', E2E_CKPT_DIR)
    print('Result directory:', E2E_RESULT_DIR)

