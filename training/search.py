"""Optuna搜尋。"""


def run(state):
    import config as cfg
    import gc
    import hashlib
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from IPython.display import display
    from tqdm.auto import tqdm

    E2E_CKPT_DIR = state.E2E_CKPT_DIR
    E2E_CONFIG = state.E2E_CONFIG
    E2E_GAMMA = state.E2E_GAMMA
    E2E_RESULT_DIR = state.E2E_RESULT_DIR
    E2E_RUN_ID = state.E2E_RUN_ID
    E2E_STEP_SIZE = state.E2E_STEP_SIZE
    MID_ALPHA = state.MID_ALPHA
    REL_MARGIN = state.REL_MARGIN
    SEED = state.SEED
    UPDATES = state.UPDATES
    atomic_torch_save = state.atomic_torch_save
    build_e2e_model = state.build_e2e_model
    calculate_local = state.calculate_local
    evaluate_relations = state.evaluate_relations
    get_rng_state = state.get_rng_state
    make_loader = state.make_loader
    move_batch = state.move_batch
    phase_b_base_loss = state.phase_b_base_loss
    reset_seed = state.reset_seed
    restore_rng_state = state.restore_rng_state

    import optuna
    from optuna.trial import TrialState

    assert torch.cuda.is_available()
    HPO_MODEL = 'M1-PL-E2E'
    HPO_N_TRIALS = cfg.HPO_N_TRIALS
    HPO_EPOCHS = cfg.HPO_EPOCHS
    HPO_STARTUP_TRIALS = 5
    HPO_SEARCH_SPACE = {
        'learning_rate': {'low': 1e-05, 'high': 0.0003, 'log': True},
        'lambda_rel': {'low': 0.005, 'high': 0.3, 'log': True},
        'margin': {'low': 0.025, 'high': 0.2, 'log': False}
    }
    REFERENCE_PARAMS = {'learning_rate': 0.0001, 'lambda_rel': 0.1, 'margin': 0.1}
    HPO_OBJECTIVES = ['val_mid_ap', 'val_localization', 'val_base_loss']
    HPO_CONFIG = {
        'version': 'single_stage_multiobjective_hpo_v1',
        'parent_run_id': E2E_RUN_ID,
        'parent_config': E2E_CONFIG,
        'model': HPO_MODEL,
        'epochs': HPO_EPOCHS,
        'search_space': HPO_SEARCH_SPACE,
        'sampler': 'TPESampler',
        'n_startup_trials': HPO_STARTUP_TRIALS,
        'objectives': HPO_OBJECTIVES,
        'directions': ['maximize', 'maximize', 'minimize'],
        'diagnostic_margin': REL_MARGIN,
        'selection': ['max_val_mid_ap', 'max_val_localization', 'min_val_base_loss'],
        'optuna_version': optuna.__version__
    }
    HPO_RUN_ID = hashlib.sha256(json.dumps(HPO_CONFIG, sort_keys=True).encode()).hexdigest()[:16]
    HPO_CKPT_DIR = E2E_CKPT_DIR / 'hpo' / HPO_RUN_ID
    HPO_RESULT_DIR = E2E_RESULT_DIR / 'hpo' / HPO_RUN_ID

    # Optuna Study Initialization
    for directory in [HPO_CKPT_DIR, HPO_RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'config.json'
        if path.exists():
            assert json.loads(path.read_text()) == HPO_CONFIG
        else:
            path.write_text(json.dumps(HPO_CONFIG, indent=4), encoding='utf-8')

    reference_history = pd.read_csv(E2E_RESULT_DIR / HPO_MODEL / 'history.csv')
    reference_history = reference_history[reference_history['epoch'] <= HPO_EPOCHS].copy()
    assert len(reference_history) == HPO_EPOCHS
    reference_best = reference_history.sort_values(
        by=['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
        ascending=[False, False, True, True]
    ).iloc[0]
    REFERENCE_VALUES = tuple((float(reference_best[m]) for m in HPO_OBJECTIVES))
    print('\nReference Trial:')
    display(reference_best[[
        'model',
        'epoch',
        'val_auc',
        'val_mid_ap',
        'val_localization',
        'val_base_loss'
    ]].to_frame().T)
    HPO_DB_PATH = HPO_RESULT_DIR / 'optuna_study.db'
    HPO_STORAGE = f'sqlite:///{HPO_DB_PATH}'
    HPO_STUDY_NAME = f'M1_PL_E2E_{HPO_RUN_ID}'
    study = optuna.create_study(
        study_name=HPO_STUDY_NAME,
        storage=HPO_STORAGE,
        load_if_exists=True,
        directions=['maximize', 'maximize', 'minimize'],
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=HPO_STARTUP_TRIALS)
    )
    study.set_metric_names(HPO_OBJECTIVES)
    if len(study.trials) == 0:
        study.enqueue_trial(REFERENCE_PARAMS)
        print('[QUEUED] Original configuration.')

    study = optuna.load_study(
        study_name=HPO_STUDY_NAME,
        storage=HPO_STORAGE,
        sampler=optuna.samplers.TPESampler(seed=SEED + len(study.trials), n_startup_trials=HPO_STARTUP_TRIALS)
    )
    n_completed = len(study.get_trials(states=[TrialState.COMPLETE]))
    print('\n========== Optuna Study Ready ==========')
    print('HPO Run ID:', HPO_RUN_ID)
    print('Model:', HPO_MODEL)
    print('Trial Budget:', HPO_N_TRIALS)
    print('Epochs per Trial:', HPO_EPOCHS)
    print('Completed Trials:', n_completed)
    print('Database:', HPO_DB_PATH)
    print('Checkpoints:', HPO_CKPT_DIR)
    print('Results:', HPO_RESULT_DIR)

    def calculate_hpo_local(outputs, indices, margin):
        local = calculate_local(outputs, indices, 'train', 'relative')
        gap = local['relative_gap']
        eligible = local['eligible'].bool()
        assert gap.requires_grad, 'Relative gap must remain differentiable.'
        assert eligible.any()
        original_loss = torch.relu(REL_MARGIN - gap[eligible]).mean()
        assert torch.allclose(original_loss, local['loss'], atol=1e-06, rtol=1e-05)
        loss = torch.relu(margin - gap[eligible]).mean()
        return (loss, int(eligible.sum()))

    def hpo_parameter_id(params):
        return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]

    def hpo_selection_key(metrics):
        return (float(metrics['val_mid_ap']), float(metrics['val_localization']), -float(metrics['val_base_loss']))

    def new_hpo_running():
        return {
            'samples': 0,
            'pairs': 0,
            'updates': 0,
            'base_loss': 0.0,
            'mse': 0.0,
            'mid_bce': 0.0,
            'local_loss': 0.0,
            'total_loss': 0.0
        }

    def choose_hpo_best(history):
        return max(history, key=hpo_selection_key)

    def train_hpo_configuration(
        params, *, run_id=HPO_RUN_ID, checkpoint_root=HPO_CKPT_DIR,
        result_root=HPO_RESULT_DIR, epochs=HPO_EPOCHS, run_config=HPO_CONFIG,
    ):
        param_id = hpo_parameter_id(params)
        ckpt_dir = checkpoint_root / param_id
        result_dir = result_root / param_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        last_path = ckpt_dir / 'last.pt'
        best_path = ckpt_dir / 'best.pt'
        history_path = result_dir / 'history.csv'
        experiment_config = {
            'hpo_run_id': run_id,
            'parent_run_id': E2E_RUN_ID,
            'parameter_id': param_id,
            'model': HPO_MODEL,
            'params': params,
            'epochs': epochs
        }
        lr = params['learning_rate']
        weight = params['lambda_rel']
        margin = params['margin']
        checkpoint = None
        # The extended trials start from the epoch-12 Optuna weights.
        if epochs > 12:
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
            assert checkpoint['config'] == experiment_config
            assert checkpoint['next_epoch'] == 12
        model = build_e2e_model(HPO_MODEL)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=E2E_STEP_SIZE, gamma=E2E_GAMMA)
        reset_seed()
        history = []
        start_epoch = 0
        running = new_hpo_running()
        best_key = None
        if checkpoint is not None:
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            history = checkpoint['history']
            start_epoch = checkpoint['next_epoch']
            running = checkpoint['running']
            best_key = checkpoint['best_key']
            restore_rng_state(checkpoint['rng_state'])
            del checkpoint

        def save_trial_end(next_epoch):
            atomic_torch_save(
                {
                    'config': experiment_config,
                    'completed': True,
                    'next_epoch': next_epoch,
                    'next_batch': 0,
                    'running': running,
                    'history': history,
                    'best_key': best_key,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'rng_state': get_rng_state()
                },
                last_path
            )
        for epoch in range(start_epoch, epochs):
            running = new_hpo_running()
            current_lr = optimizer.param_groups[0]['lr']
            expected_lr = lr * E2E_GAMMA ** (epoch // E2E_STEP_SIZE)
            assert np.isclose(current_lr, expected_lr, rtol=1e-08, atol=1e-12)
            model.train()
            loader, n_batches = make_loader('train', epoch=epoch)
            assert n_batches == UPDATES
            progress = tqdm(
                loader,
                total=n_batches,
                initial=0,
                desc=f'HPO {param_id[:6]} E{epoch + 1}/{epochs}'
            )
            for step, batch in enumerate(progress):
                indices, x, y_reg, y_mid, pad = move_batch(batch)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(x, pad)
                base_loss, loss_mse, loss_mid = phase_b_base_loss(outputs, y_reg, y_mid, alpha=MID_ALPHA)
                local_loss, pair_count = calculate_hpo_local(outputs, indices, margin=margin)
                total_loss = base_loss + weight * local_loss
                assert torch.isfinite(total_loss)
                total_loss.backward()
                relation_grad = model.relation_network.relation_mlp[0].weight.grad
                assert relation_grad is not None
                assert torch.isfinite(relation_grad).all()
                optimizer.step()
                n = len(x)
                running['samples'] += n
                running['pairs'] += pair_count
                running['updates'] += 1
                running['base_loss'] += base_loss.item() * n
                running['mse'] += loss_mse.item() * n
                running['mid_bce'] += loss_mid.item() * n
                running['local_loss'] += local_loss.item() * pair_count
                running['total_loss'] += total_loss.item() * n
                progress.set_postfix(
                    base=f'{base_loss.item():.4f}',
                    local=f'{local_loss.item():.4f}',
                    lr=f'{current_lr:.1e}'
                )
            assert running['samples'] == 36860
            assert running['pairs'] == 9233
            assert running['updates'] == UPDATES
            assert REL_MARGIN == 0.1
            metrics = evaluate_relations(model)
            assert all((np.isfinite(metrics[key]) for key in HPO_OBJECTIVES))
            result = {
                'model': HPO_MODEL,
                'parameter_id': param_id,
                'epoch': epoch + 1,
                'learning_rate': current_lr,
                'initial_lr': lr,
                'lambda_rel': weight,
                'margin': margin,
                'optimizer_updates': (epoch + 1) * UPDATES,
                'train_base_loss': running['base_loss'] / running['samples'],
                'train_mse': running['mse'] / running['samples'],
                'train_mid_bce': running['mid_bce'] / running['samples'],
                'train_local_loss': running['local_loss'] / running['pairs'],
                'train_total_loss': running['total_loss'] / running['samples'],
                **metrics
            }
            history.append(result)
            current_key = hpo_selection_key(metrics)
            if best_key is None or current_key > best_key:
                best_key = current_key
                atomic_torch_save(
                    {
                        'config': experiment_config,
                        'hpo_config': run_config,
                        'epoch_number': epoch + 1,
                        'metrics': metrics,
                        'model_state_dict': model.state_dict()
                    },
                    best_path
                )
                print(f'[BEST] Epoch {epoch + 1}')
            scheduler.step()
            if epoch + 1 == epochs:
                save_trial_end(epoch + 1)
            pd.DataFrame(history).to_csv(history_path, index=False)
            print(f"\nEpoch {epoch + 1}: AP={metrics['val_mid_ap']:.6f}, Loc={metrics['val_localization']:.6f}, Base={metrics['val_base_loss']:.6f}")
            print(f"Relative Gap={metrics['val_relative_gap']:.6f}, Other Drift={metrics['val_other_drift']:.6f}")
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        return (history, ckpt_dir)

    # Multi-objective Hyperparameter Search
    def objective(trial):
        params = {name: trial.suggest_float(name, **space) for name, space in HPO_SEARCH_SPACE.items()}
        print(f'\n========== Trial {trial.number} ==========')
        print(json.dumps(params, indent=4))
        if params == REFERENCE_PARAMS:
            best = reference_best.to_dict()
            checkpoint_dir = E2E_CKPT_DIR / HPO_MODEL
            trial.set_user_attr('source', 'original_ablation')
        else:
            history, checkpoint_dir = train_hpo_configuration(params)
            best = choose_hpo_best(history)
            trial.set_user_attr('source', 'hpo_training')
        trial.set_user_attr('best_epoch', int(best['epoch']))
        trial.set_user_attr('checkpoint_dir', str(checkpoint_dir))
        for metric in [
            'val_auc',
            'val_mae',
            'val_mid_f1',
            'val_relative_gap',
            'val_other_drift',
            'val_score_mean',
            'val_score_std',
            'val_mean_sigmoid_derivative'
        ]:
            if metric in best and np.isfinite(best[metric]):
                trial.set_user_attr(metric, float(best[metric]))
        values = tuple((float(best[key]) for key in HPO_OBJECTIVES))
        print('\nTrial Results:')
        for metric, value in zip(HPO_OBJECTIVES, values):
            print(f'{metric}: {value:.6f}')
        return values

    def save_study_progress(study, trial):
        study.trials_dataframe().to_csv(HPO_RESULT_DIR / 'all_trials.csv', index=False)
        completed = len(study.get_trials(states=[TrialState.COMPLETE]))
        print(f'\n[STUDY] Completed Trials: {completed}/{HPO_N_TRIALS}')

    completed_trials = study.get_trials(states=[TrialState.COMPLETE])
    remaining_trials = max(HPO_N_TRIALS - len(completed_trials), 0)
    print('Remaining Trials:', remaining_trials)
    if remaining_trials > 0:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            n_jobs=1,
            callbacks=[save_study_progress],
            gc_after_trial=True
        )
    else:
        print('[SKIP] Trial budget already completed.')

    study.trials_dataframe().to_csv(HPO_RESULT_DIR / 'all_trials.csv', index=False)
    print('\n========== HPO Search Completed ==========')
    print('HPO Run ID:', HPO_RUN_ID)
    print('Completed Trials:', len(study.get_trials(states=[TrialState.COMPLETE])))
    print('Pareto-optimal Trials:', len(study.best_trials))
    print('Results:', HPO_RESULT_DIR)
    print('Checkpoints:', HPO_CKPT_DIR)
    ROOT = cfg.PROJECT_ROOT
    PARENT_RUN_ID = E2E_RUN_ID
    HPO_PARENT_DIR = ROOT / 'results' / 'single_stage' / PARENT_RUN_ID / 'hpo'


    HPO_RESULT_DIR = HPO_PARENT_DIR / HPO_RUN_ID
    HPO_CONFIG = json.loads((HPO_RESULT_DIR / 'config.json').read_text())
    db_path = HPO_RESULT_DIR / 'optuna_study.db'
    study = optuna.load_study(study_name=f'M1_PL_E2E_{HPO_RUN_ID}', storage=f'sqlite:///{db_path}')
    FIGURE_DIR = HPO_RESULT_DIR / 'figures'
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pareto_numbers = {trial.number for trial in study.best_trials}
    rows = []
    for trial in study.get_trials(states=[TrialState.COMPLETE]):
        rows.append({
            'trial': trial.number,
            'learning_rate': trial.params['learning_rate'],
            'lambda_rel': trial.params['lambda_rel'],
            'margin': trial.params['margin'],
            'epoch': trial.user_attrs['best_epoch'],
            'val_mid_ap': trial.values[0],
            'val_localization': trial.values[1],
            'val_base_loss': trial.values[2],
            'val_auc': trial.user_attrs.get('val_auc', np.nan),
            'val_mid_f1': trial.user_attrs.get('val_mid_f1', np.nan),
            'val_relative_gap': trial.user_attrs.get('val_relative_gap', np.nan),
            'val_other_drift': trial.user_attrs.get('val_other_drift', np.nan),
            'pareto_optimal': trial.number in pareto_numbers,
            'source': trial.user_attrs.get('source', ''),
            'checkpoint_dir': trial.user_attrs.get('checkpoint_dir', '')
        })

    # Pareto Front Analysis & Visualization
    trials_df = pd.DataFrame(rows)
    assert not trials_df.empty
    reference = trials_df[trials_df['source'] == 'original_ablation'].iloc[0]
    trials_df['AP_delta_pp'] = (trials_df['val_mid_ap'] - reference['val_mid_ap']) * 100
    trials_df['Localization_delta_pp'] = (trials_df['val_localization'] - reference['val_localization']) * 100
    trials_df['Base_Loss_reduction_pct'] = (reference['val_base_loss'] - trials_df['val_base_loss']) / reference['val_base_loss'] * 100
    pareto_df = trials_df[trials_df['pareto_optimal']].copy()
    print('\n========== All Completed Trials ==========')
    display(trials_df.drop(columns=['checkpoint_dir']).round(6))
    print('\n========== Pareto-optimal Trials ==========')
    display(pareto_df.drop(columns=['checkpoint_dir']).round(6))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    pairs = [
        ('val_base_loss', 'val_mid_ap', 'Base Loss vs. MID AP'),
        ('val_base_loss', 'val_localization', 'Base Loss vs. Localization'),
        ('val_mid_ap', 'val_localization', 'MID AP vs. Localization')
    ]
    for ax, (x, y, title) in zip(axes, pairs):
        ax.scatter(trials_df[x], trials_df[y], color='#AAB2BD', s=65, alpha=0.8, label='Completed Trials')
        ax.scatter(pareto_df[x], pareto_df[y], color='#009E73', s=90, label='Pareto-optimal')
        ax.scatter(
            reference[x],
            reference[y],
            color='#E69F00',
            marker='*',
            s=250,
            edgecolor='white',
            label='Original PL',
            zorder=5
        )
        for _, row in pareto_df.iterrows():
            ax.annotate(f"T{int(row['trial'])}", (row[x], row[y]), xytext=(5, 5), textcoords='offset points')
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle('Multi-objective Pareto Front', fontsize=15, fontweight='bold')
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(FIGURE_DIR / f'01_pareto_front.{ext}', dpi=300, bbox_inches='tight')

    plt.close()
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    parameters = ['learning_rate', 'lambda_rel', 'margin']
    objectives = ['val_mid_ap', 'val_localization', 'val_base_loss']
    for i, objective_name in enumerate(objectives):
        for j, parameter in enumerate(parameters):
            ax = axes[i, j]
            ax.scatter(
                trials_df[parameter],
                trials_df[objective_name],
                c=np.where(trials_df['pareto_optimal'], '#009E73', '#AAB2BD'),
                s=70
            )
            ax.scatter(reference[parameter], reference[objective_name], color='#E69F00', marker='*', s=180)
            if parameter in ['learning_rate', 'lambda_rel']:
                ax.set_xscale('log')
            ax.set_xlabel(parameter)
            ax.set_ylabel(objective_name)
            ax.grid(alpha=0.2)

    fig.suptitle('Hyperparameter Sensitivity', fontsize=15, fontweight='bold')
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(FIGURE_DIR / f'02_hyperparameter_sensitivity.{ext}', dpi=300, bbox_inches='tight')

    plt.close()
    AP_TOLERANCE = 0.002
    LOCALIZATION_TOLERANCE = 0.01
    qualified = pareto_df[(pareto_df['val_mid_ap'] >= reference['val_mid_ap'] - AP_TOLERANCE) & (pareto_df['val_localization'] >= reference['val_localization'] - LOCALIZATION_TOLERANCE)].copy()
    qualified = qualified.sort_values(
        by=['val_base_loss', 'val_mid_ap', 'val_localization'],
        ascending=[True, False, False]
    )
    print('\n========== Qualified Candidates ==========')
    display(qualified.drop(columns=['checkpoint_dir']).round(6))
    if qualified.empty:
        print('[NOTE] No Pareto candidate meets the performance tolerances.')
        print('Retain the original configuration until further evaluation.')
    else:
        candidate = qualified.iloc[0]
        print('\nRecommended Candidate:')
        display(candidate[[
            'trial',
            'learning_rate',
            'lambda_rel',
            'margin',
            'val_mid_ap',
            'val_localization',
            'val_base_loss',
            'Base_Loss_reduction_pct'
        ]].to_frame().T)

    trials_df.to_csv(HPO_RESULT_DIR / 'trial_comparison.csv', index=False)
    pareto_df.to_csv(HPO_RESULT_DIR / 'pareto_front.csv', index=False)
    qualified.to_csv(HPO_RESULT_DIR / 'qualified_candidates.csv', index=False)
    print('Results:', HPO_RESULT_DIR)

    state.HPO_CKPT_DIR = HPO_CKPT_DIR
    state.HPO_CONFIG = HPO_CONFIG
    state.HPO_EPOCHS = HPO_EPOCHS
    state.HPO_MODEL = HPO_MODEL
    state.HPO_RESULT_DIR = HPO_RESULT_DIR
    state.HPO_RUN_ID = HPO_RUN_ID
    state.hpo_parameter_id = hpo_parameter_id
    state.hpo_selection_key = hpo_selection_key
    state.study = study
    state.train_hpo_configuration = train_hpo_configuration
