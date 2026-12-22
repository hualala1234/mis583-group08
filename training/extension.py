"""延長訓練T7與T9。"""


def run(state):
    import gc
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import torch
    from IPython.display import display

    from optuna.trial import TrialState

    E2E_CKPT_DIR = state.E2E_CKPT_DIR
    E2E_EPOCHS = state.E2E_EPOCHS
    E2E_GAMMA = state.E2E_GAMMA
    E2E_RESULT_DIR = state.E2E_RESULT_DIR
    E2E_RUN_ID = state.E2E_RUN_ID
    E2E_STEP_SIZE = state.E2E_STEP_SIZE
    HPO_CKPT_DIR = state.HPO_CKPT_DIR
    HPO_CONFIG = state.HPO_CONFIG
    HPO_EPOCHS = state.HPO_EPOCHS
    HPO_MODEL = state.HPO_MODEL
    HPO_RESULT_DIR = state.HPO_RESULT_DIR
    HPO_RUN_ID = state.HPO_RUN_ID
    UPDATES = state.UPDATES
    atomic_torch_save = state.atomic_torch_save
    hpo_parameter_id = state.hpo_parameter_id
    hpo_selection_key = state.hpo_selection_key
    study = state.study
    train_hpo_configuration = state.train_hpo_configuration

    assert HPO_EPOCHS == 12
    assert E2E_EPOCHS == 20
    assert len(study.get_trials(states=[TrialState.COMPLETE])) >= 10
    EXT_EPOCHS = 20
    EXT_TRIALS = [7, 9]
    EXT_MODELS = {7: 'PL-T7', 9: 'PL-T9'}
    SOURCE_HPO_RUN_ID = HPO_RUN_ID
    SOURCE_HPO_CONFIG = HPO_CONFIG.copy()
    SOURCE_HPO_CKPT_DIR = HPO_CKPT_DIR
    SOURCE_HPO_RESULT_DIR = HPO_RESULT_DIR
    completed_trials = {trial.number: trial for trial in study.get_trials(states=[TrialState.COMPLETE])}
    for number in EXT_TRIALS:
        assert number in completed_trials

    EXT_PARAMS = {number: {
        key: float(value) for key,
        value in completed_trials[number].params.items()
    } for number in EXT_TRIALS}
    EXT_CONFIG = {
        **SOURCE_HPO_CONFIG,
        'version': 'optimized_extension_v1',
        'source_hpo_run_id': SOURCE_HPO_RUN_ID,
        'epochs': EXT_EPOCHS,
        'resume_from_epoch': 12,
        'selected_trials': EXT_TRIALS,
        'selected_parameters': {str(number): params for number, params in EXT_PARAMS.items()}
    }
    EXT_RUN_ID = hashlib.sha256(json.dumps(EXT_CONFIG, sort_keys=True).encode()).hexdigest()[:16]
    EXT_CKPT_DIR = E2E_CKPT_DIR / 'optimized' / EXT_RUN_ID
    EXT_RESULT_DIR = E2E_RESULT_DIR / 'optimized' / EXT_RUN_ID
    for directory in [EXT_CKPT_DIR, EXT_RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / 'config.json'
        if config_path.exists():
            assert json.loads(config_path.read_text()) == EXT_CONFIG
        else:
            config_path.write_text(json.dumps(EXT_CONFIG, indent=4), encoding='utf-8')

    # Optimized Model Training
    print('Source HPO Run ID:', SOURCE_HPO_RUN_ID)
    print('Extension Run ID:', EXT_RUN_ID)
    print('Checkpoint directory:', EXT_CKPT_DIR)
    print('Result directory:', EXT_RESULT_DIR)
    print('\nSelected configurations:')
    display(pd.DataFrame([
        {'trial': number, 'model': EXT_MODELS[number], **params} for number,
        params in EXT_PARAMS.items()
    ]))

    def extension_experiment_config(params):
        return {
            'hpo_run_id': EXT_RUN_ID,
            'parent_run_id': E2E_RUN_ID,
            'parameter_id': hpo_parameter_id(params),
            'model': HPO_MODEL,
            'params': params,
            'epochs': EXT_EPOCHS
        }

    def source_experiment_config(params):
        return {
            'hpo_run_id': SOURCE_HPO_RUN_ID,
            'parent_run_id': E2E_RUN_ID,
            'parameter_id': hpo_parameter_id(params),
            'model': HPO_MODEL,
            'params': params,
            'epochs': 12
        }

    def prepare_extension_checkpoint(number):
        params = EXT_PARAMS[number]
        param_id = hpo_parameter_id(params)
        source_dir = SOURCE_HPO_CKPT_DIR / param_id
        target_dir = EXT_CKPT_DIR / param_id
        target_dir.mkdir(parents=True, exist_ok=True)
        source_last = source_dir / 'last.pt'
        source_best = source_dir / 'best.pt'
        target_last = target_dir / 'last.pt'
        target_best = target_dir / 'best.pt'
        assert source_last.exists()
        assert source_best.exists()
        expected_config = extension_experiment_config(params)
        best_checkpoint = torch.load(source_best, map_location='cpu', weights_only=False)
        assert best_checkpoint['config'] == source_experiment_config(params)
        assert 1 <= best_checkpoint['epoch_number'] <= 12
        original_best_epoch = best_checkpoint['epoch_number']
        original_best_key = hpo_selection_key(best_checkpoint['metrics'])
        best_checkpoint['config'] = expected_config
        best_checkpoint['hpo_config'] = EXT_CONFIG
        atomic_torch_save(best_checkpoint, target_best)
        del best_checkpoint
        gc.collect()
        last_checkpoint = torch.load(source_last, map_location='cpu', weights_only=False)
        assert last_checkpoint['config'] == source_experiment_config(params)
        assert last_checkpoint['completed']
        assert last_checkpoint['next_epoch'] == 12
        assert last_checkpoint['next_batch'] == 0
        assert [row['epoch'] for row in last_checkpoint['history']] == list(range(1, 13))
        assert tuple(last_checkpoint['best_key']) == tuple(original_best_key)
        last_checkpoint['config'] = expected_config
        last_checkpoint['completed'] = False
        atomic_torch_save(last_checkpoint, target_last)
        result_dir = EXT_RESULT_DIR / param_id
        result_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(last_checkpoint['history']).to_csv(result_dir / 'history.csv', index=False)
        del last_checkpoint
        gc.collect()
        print('Original best epoch:', original_best_epoch)
        print('Next training epoch: 13')
        print('Target epoch: 20')
        return target_dir



    RUN_EXT_TRIALS = [7, 9]
    for number in RUN_EXT_TRIALS:
        assert number in EXT_TRIALS
        print(f'\n========== Optimized {EXT_MODELS[number]} ==========')
        params = EXT_PARAMS[number]
        prepare_extension_checkpoint(number)
        history, checkpoint_dir = train_hpo_configuration(
            params, run_id=EXT_RUN_ID, checkpoint_root=EXT_CKPT_DIR,
            result_root=EXT_RESULT_DIR, epochs=EXT_EPOCHS, run_config=EXT_CONFIG)
        assert len(history) == EXT_EPOCHS
        assert [row['epoch'] for row in history] == list(range(1, EXT_EPOCHS + 1))
        gc.collect()
        torch.cuda.empty_cache()

    assert HPO_RUN_ID == SOURCE_HPO_RUN_ID
    assert HPO_EPOCHS == 12
    assert HPO_CKPT_DIR == SOURCE_HPO_CKPT_DIR
    optimized_histories = []
    for number in EXT_TRIALS:
        params = EXT_PARAMS[number]
        param_id = hpo_parameter_id(params)
        history_path = EXT_RESULT_DIR / param_id / 'history.csv'
        if not history_path.exists():
            continue
        model_history = pd.read_csv(history_path)
        if len(model_history) != EXT_EPOCHS:
            print('[NOTE] Incomplete:', EXT_MODELS[number])
            continue
        assert model_history['epoch'].tolist() == list(range(1, EXT_EPOCHS + 1))
        assert model_history['optimizer_updates'].tolist() == [epoch * UPDATES for epoch in range(1, EXT_EPOCHS + 1)]
        for key in ['lambda_rel', 'margin']:
            assert np.allclose(model_history[key], params[key], rtol=1e-10, atol=1e-12)
        expected_lr = params['learning_rate'] * E2E_GAMMA ** ((model_history['epoch'] - 1) // E2E_STEP_SIZE)
        assert np.allclose(model_history['learning_rate'], expected_lr, rtol=1e-10, atol=1e-12)
        source_history = pd.read_csv(SOURCE_HPO_RESULT_DIR / param_id / 'history.csv')
        assert len(source_history) == 12
        pd.testing.assert_frame_equal(
            model_history.iloc[:12].reset_index(drop=True),
            source_history.reset_index(drop=True),
            check_exact=False,
            rtol=1e-10,
            atol=1e-12
        )
        checkpoint = torch.load(EXT_CKPT_DIR / param_id / 'last.pt', map_location='cpu', weights_only=False)
        assert checkpoint['completed']
        assert checkpoint['next_epoch'] == 20
        assert checkpoint['next_batch'] == 0
        del checkpoint
        gc.collect()
        model_history['model'] = EXT_MODELS[number]
        model_history['trial'] = number
        model_history['parameter_id'] = param_id
        model_history['checkpoint_dir'] = str(EXT_CKPT_DIR / param_id)
        optimized_histories.append(model_history)

    assert optimized_histories
    optimized_history = pd.concat(optimized_histories, ignore_index=True)
    optimized_history.to_csv(EXT_RESULT_DIR / 'all_history.csv', index=False)

    def get_optimized_best(history):
        return history.sort_values(
            by=['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
            ascending=[False, False, True, True]
        ).drop_duplicates('model').reset_index(drop=True)

    optimized_best = get_optimized_best(optimized_history)
    optimized_final = optimized_history[optimized_history['epoch'] == EXT_EPOCHS].reset_index(drop=True)
    for _, row in optimized_best.iterrows():
        checkpoint = torch.load(
            EXT_CKPT_DIR / row['parameter_id'] / 'best.pt',
            map_location='cpu',
            weights_only=False
        )
        assert checkpoint['epoch_number'] == int(row['epoch'])
        for metric in ['val_mid_ap', 'val_localization', 'val_base_loss']:
            assert np.isclose(checkpoint['metrics'][metric], row[metric], rtol=0, atol=1e-10)
        del checkpoint
        gc.collect()

    optimized_best.to_csv(EXT_RESULT_DIR / 'best_comparison.csv', index=False)
    optimized_final.to_csv(EXT_RESULT_DIR / 'final_comparison.csv', index=False)
    original_history = pd.read_csv(E2E_RESULT_DIR / 'all_history.csv')
    original_best = get_optimized_best(original_history)
    original_final = original_history[original_history['epoch'] == E2E_EPOCHS].copy()
    COMPARISON_ORDER = ['M0-E2E', 'M1-P-E2E', 'M1-PA-E2E', 'M1-PL-E2E', 'PL-T7', 'PL-T9']
    combined_best = pd.concat([original_best, optimized_best], ignore_index=True)
    combined_final = pd.concat([original_final, optimized_final], ignore_index=True)

    def order_models(table):
        available_models = [model for model in COMPARISON_ORDER if model in table['model'].unique()]
        return table.set_index('model').loc[available_models].reset_index()

    combined_best = order_models(combined_best)
    combined_final = order_models(combined_final)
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
    display(combined_best[COMPARISON_COLUMNS].round(6))
    print('\n========== Final Epoch Comparison ==========')
    display(combined_final[COMPARISON_COLUMNS].round(6))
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
    available_relation_columns = [col for col in RELATION_COLUMNS if col in combined_best.columns]
    print('\n========== Best Relation Diagnostics ==========')
    display(combined_best[available_relation_columns].round(6))
    print('\n========== Final Relation Diagnostics ==========')
    display(combined_final[available_relation_columns].round(6))

    def compare_optimized_models(table, checkpoint_type):
        baseline = table[table['model'] == 'M1-PL-E2E'].iloc[0]
        rows = []
        for _, row in table[table['model'].isin(['PL-T7', 'PL-T9'])].iterrows():
            rows.append({
                'checkpoint': checkpoint_type,
                'model': row['model'],
                'epoch': int(row['epoch']),
                'AUC_delta_pp': (row['val_auc'] - baseline['val_auc']) * 100,
                'MID_AP_delta_pp': (row['val_mid_ap'] - baseline['val_mid_ap']) * 100,
                'F1_delta_pp': (row['val_mid_f1'] - baseline['val_mid_f1']) * 100,
                'Localization_delta_pp': (row['val_localization'] - baseline['val_localization']) * 100,
                'Base_Loss_reduction_pct': (baseline['val_base_loss'] - row['val_base_loss']) / baseline['val_base_loss'] * 100,
                'Relative_Gap_delta': row['val_relative_gap'] - baseline['val_relative_gap'],
                'Other_Drift_reduction': baseline['val_other_drift'] - row['val_other_drift']
            })
        return pd.DataFrame(rows)

    optimized_improvement = pd.concat(
        [compare_optimized_models(combined_best, 'best'), compare_optimized_models(combined_final, 'final')],
        ignore_index=True
    )
    print('\n========== Improvement over Original PL ==========')
    display(optimized_improvement.round(6))
    tables = {
        'combined_best_comparison.csv': combined_best,
        'combined_final_comparison.csv': combined_final,
        'best_relation_diagnostics.csv': combined_best[available_relation_columns],
        'final_relation_diagnostics.csv': combined_final[available_relation_columns],
        'optimized_improvement.csv': optimized_improvement
    }
    for filename, dataframe in tables.items():
        dataframe.to_csv(EXT_RESULT_DIR / filename, index=False)

    print('\n========== Optimized Training Completed ==========')
    print('Extension Run ID:', EXT_RUN_ID)
    print('Completed models:', optimized_history['model'].unique().tolist())
    print('Checkpoint directory:', EXT_CKPT_DIR)
    print('Result directory:', EXT_RESULT_DIR)

    state.EXT_RUN_ID = EXT_RUN_ID
