"""訓練M0與PL單階段模型。"""


def run(state):
    import gc
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import torch
    from mis583_runtime import PROJECT_ROOT
    from IPython.display import display
    from tqdm.auto import tqdm

    BATCH_SIZE = state.BATCH_SIZE
    DEVICE = state.DEVICE
    E2E_EPOCHS = state.E2E_EPOCHS
    E2E_EXPERIMENTS = state.E2E_EXPERIMENTS
    E2E_GAMMA = state.E2E_GAMMA
    E2E_LAMBDA = state.E2E_LAMBDA
    E2E_LR = state.E2E_LR
    E2E_MARGIN = state.E2E_MARGIN
    E2E_STEP_SIZE = state.E2E_STEP_SIZE
    FEATURE_CACHE_KEY = state.FEATURE_CACHE_KEY
    M0_CONFIG = state.M0_CONFIG
    M0_STATE_DICT = state.M0_STATE_DICT
    MID_ALPHA = state.MID_ALPHA
    MISFIT_CACHE_KEY = state.MISFIT_CACHE_KEY
    PAIR_INDEX_DIR = state.PAIR_INDEX_DIR

    PhaseBModelV2 = state.PhaseBModelV2
    REL_MARGIN = state.REL_MARGIN
    SEED = state.SEED
    UPDATES = state.UPDATES
    atomic_torch_save = state.atomic_torch_save
    calculate_local = state.calculate_local
    evaluate_relations = state.evaluate_relations
    file_sha256 = state.file_sha256
    make_loader = state.make_loader
    move_batch = state.move_batch
    phase_b_base_loss = state.phase_b_base_loss
    reset_seed = state.reset_seed
    source_hashes = state.source_hashes

    reset_seed()
    initial_model = PhaseBModelV2(model_config=M0_CONFIG, device=DEVICE, use_relation=False)
    E2E_INITIAL_STATE = {
        key: value.detach().cpu().clone() for key,
        value in initial_model.backbone.state_dict().items()
    }
    del initial_model
    gc.collect()
    torch.cuda.empty_cache()

    def state_dict_sha256(state_dict):
        h = hashlib.sha256()
        for key in sorted(state_dict):
            tensor = state_dict[key].detach().cpu().contiguous()
            h.update(key.encode())
            h.update(str(tensor.shape).encode())
            h.update(str(tensor.dtype).encode())
            h.update(tensor.numpy().tobytes())
        return h.hexdigest()

    E2E_INIT_SHA = state_dict_sha256(E2E_INITIAL_STATE)
    assert E2E_INIT_SHA != state_dict_sha256(M0_STATE_DICT)
    print('Initialization SHA:', E2E_INIT_SHA)

    def build_e2e_model(name):
        assert name in [x[0] for x in E2E_EXPERIMENTS]
        reset_seed()
        use_relation = name != 'M0-E2E'
        model = PhaseBModelV2(model_config=M0_CONFIG, device=DEVICE, use_relation=use_relation)
        model.backbone.load_state_dict(E2E_INITIAL_STATE, strict=True)
        return model.to(DEVICE)

    # Single-stage Runtime Initialization
    E2E_CONFIG = {
        'version': 'single_stage_relation_v1',
        'architecture': 'PhaseBModelV2',
        'initialization': 'shared_random_backbone',
        'initial_state_sha256': E2E_INIT_SHA,
        'model_config': M0_CONFIG,
        'feature_cache_key': FEATURE_CACHE_KEY,
        'misfit_cache_key': MISFIT_CACHE_KEY,
        'source_sha256': source_hashes,
        'pair_index_sha256': {split: file_sha256(PAIR_INDEX_DIR / f'{split}_pairs.pkl') for split in ['train', 'valid']},
        'group_sha256': {split: file_sha256(PAIR_INDEX_DIR / f'{split}_groups.json') for split in ['train', 'valid']},
        'seed': SEED,
        'batch_size': BATCH_SIZE,
        'epochs': E2E_EPOCHS,
        'optimizer': 'Adam',
        'learning_rate': E2E_LR,
        'scheduler': 'StepLR',
        'step_size': E2E_STEP_SIZE,
        'gamma': E2E_GAMMA,
        'mid_alpha': MID_ALPHA,
        'margin': E2E_MARGIN,
        'lambda_rel': E2E_LAMBDA,
        'early_stopping': False,
        'selection': ['max_val_mid_ap', 'max_val_localization', 'min_val_base_loss'],
        'experiments': [list(x) for x in E2E_EXPERIMENTS],
        'torch_version': str(torch.__version__)
    }
    E2E_RUN_ID = hashlib.sha256(json.dumps(E2E_CONFIG, sort_keys=True).encode()).hexdigest()[:16]
    E2E_CKPT_DIR = PROJECT_ROOT / 'checkpoints' / 'single_stage' / E2E_RUN_ID
    E2E_RESULT_DIR = PROJECT_ROOT / 'results' / 'single_stage' / E2E_RUN_ID
    for directory in [E2E_CKPT_DIR, E2E_RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / 'config.json'
        if config_path.exists():
            assert json.loads(config_path.read_text()) == E2E_CONFIG
        else:
            config_path.write_text(json.dumps(E2E_CONFIG, indent=4), encoding='utf-8')

    initial_path = E2E_CKPT_DIR / 'initial_backbone.pt'
    if initial_path.exists():
        saved_initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        assert state_dict_sha256(saved_initial) == E2E_INIT_SHA
        del saved_initial
        print('[SKIP] Initial backbone already saved.')
    else:
        atomic_torch_save(E2E_INITIAL_STATE, initial_path)
        print('[SAVED] Initial backbone.')


    print('\n========== Single-stage Runtime Ready ==========')
    print('Run ID:', E2E_RUN_ID)
    print('Initialization: Shared Random')
    print('Pretrained M0 weights: Not used')
    print('Epochs:', E2E_EPOCHS)
    print('Initial LR:', E2E_LR)
    print('Scheduler: StepLR')
    print('Step Size:', E2E_STEP_SIZE)
    print('Gamma:', E2E_GAMMA)
    print('Margin:', E2E_MARGIN)
    print('Lambda:', E2E_LAMBDA)
    print('\nCheckpoint directory:', E2E_CKPT_DIR)
    print('Result directory:', E2E_RESULT_DIR)
    RUN_E2E_MODELS = ['M0-E2E', 'M1-PL-E2E']
    assert REL_MARGIN == E2E_MARGIN

    def e2e_selection_key(metrics):
        return (metrics['val_mid_ap'], metrics['val_localization'], -metrics['val_base_loss'])

    def new_e2e_running():
        return {
            'base': 0.0,
            'mse': 0.0,
            'mid_bce': 0.0,
            'local': 0.0,
            'total': 0.0,
            'samples': 0,
            'pairs': 0,
            'relation_grad_norm': 0.0,
            'updates': 0
        }

    def train_e2e(name, kind, lambda_rel):
        print(f'\n========== Single-stage: {name} ==========')
        run_dir = E2E_CKPT_DIR / name
        result_dir = E2E_RESULT_DIR / name
        run_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        best_path = run_dir / 'best.pt'
        history_path = result_dir / 'history.csv'
        experiment_config = {'run_id': E2E_RUN_ID, 'model': name, 'local_kind': kind, 'lambda_rel': lambda_rel}

        if (run_dir / 'last.pt').exists() and best_path.exists() and history_path.exists():
            saved_history = pd.read_csv(history_path)
            if len(saved_history) == E2E_EPOCHS:
                return saved_history
        model = build_e2e_model(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=E2E_LR)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=E2E_STEP_SIZE, gamma=E2E_GAMMA)
        reset_seed()
        history = []
        running = new_e2e_running()
        best_key = None
        best_epoch = None
        for epoch in range(E2E_EPOCHS):
            running = new_e2e_running()
            current_lr = optimizer.param_groups[0]['lr']
            expected_lr = E2E_LR * E2E_GAMMA ** (epoch // E2E_STEP_SIZE)
            assert np.isclose(current_lr, expected_lr, rtol=1e-08, atol=1e-12), 'Unexpected learning rate.'
            model.train()
            loader, n_batches = make_loader('train', epoch=epoch)
            assert n_batches == UPDATES
            progress = tqdm(loader, total=n_batches, desc=f'{name} Epoch {epoch + 1}/{E2E_EPOCHS}')
            for step, batch in enumerate(progress):
                indices, x, y_reg, y_mid, pad = move_batch(batch)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(x, pad)
                base_loss, loss_mse, loss_mid = phase_b_base_loss(outputs, y_reg, y_mid, alpha=MID_ALPHA)
                local_loss = base_loss.new_zeros(())
                pair_count = 0
                if kind is not None:
                    local = calculate_local(outputs, indices, 'train', kind)
                    local_loss = local['loss']
                    pair_count = int(local['eligible'].sum())
                total_loss = base_loss + lambda_rel * local_loss
                assert torch.isfinite(total_loss)
                total_loss.backward()
                if model.use_relation:
                    relation_grad = model.relation_network.relation_mlp[0].weight.grad
                    assert relation_grad is not None
                    assert torch.isfinite(relation_grad).all()
                    running['relation_grad_norm'] += relation_grad.norm().item()
                optimizer.step()
                running['base'] += base_loss.item() * len(x)
                running['mse'] += loss_mse.item() * len(x)
                running['mid_bce'] += loss_mid.item() * len(x)
                running['local'] += local_loss.item() * pair_count
                running['total'] += total_loss.item() * len(x)
                running['samples'] += len(x)
                running['pairs'] += pair_count
                running['updates'] += 1
                progress.set_postfix(
                    base=f'{base_loss.item():.4f}',
                    local=f'{local_loss.item():.4f}',
                    lr=f'{current_lr:.1e}'
                )
            assert running['samples'] == 36860
            assert running['updates'] == UPDATES
            if kind is not None:
                assert running['pairs'] == 9233
            metrics = evaluate_relations(model)
            assert all((np.isfinite(metrics[key]) for key in ['val_mid_ap', 'val_localization', 'val_base_loss']))
            result = {
                'model': name,
                'epoch': epoch + 1,
                'learning_rate': current_lr,
                'lambda_rel': lambda_rel,
                'optimizer_updates': (epoch + 1) * UPDATES,
                'train_base_loss': running['base'] / running['samples'],
                'train_mse': running['mse'] / running['samples'],
                'train_mid_bce': running['mid_bce'] / running['samples'],
                'train_local_loss': running['local'] / max(running['pairs'], 1),
                'train_total_loss': running['total'] / running['samples'],
                **metrics
            }
            if model.use_relation:
                result.update({
                    'train_mean_relation_grad_norm': running['relation_grad_norm'] / running['updates'],
                    'gamma_mid': model.fusion.gamma_mid.item(),
                    'gamma_reg': model.fusion.gamma_reg.item(),
                    'relation_bias': model.fusion.w_b.item()
                })
            history.append(result)
            current_key = e2e_selection_key(metrics)
            if best_key is None or current_key > best_key:
                best_key = current_key
                best_epoch = epoch + 1
                atomic_torch_save(
                    {
                        'config': experiment_config,
                        'e2e_config': E2E_CONFIG,
                        'epoch': epoch,
                        'epoch_number': epoch + 1,
                        'metrics': metrics,
                        'model_state_dict': model.state_dict()
                    },
                    best_path
                )
                print(f"[BEST] Epoch {best_epoch} | AP={metrics['val_mid_ap']:.6f}")
            scheduler.step()
            next_lr = optimizer.param_groups[0]['lr']
            pd.DataFrame(history).to_csv(history_path, index=False)
            print(f"\nEpoch {epoch + 1}: LR={current_lr:.1e}, AUC={metrics['val_auc']:.4f}, AP={metrics['val_mid_ap']:.4f}, F1={metrics['val_mid_f1']:.4f}, Loc={metrics['val_localization']:.4f}")
            if model.use_relation:
                print(f"Relation Mean={metrics['val_score_mean']:.4f}, Std={metrics['val_score_std']:.4f}, Gap={metrics['val_relative_gap']:.4f}, Drift={metrics['val_other_drift']:.4f}")
                print(f"Low Saturation={metrics['val_score_below_001']:.2%}, High Saturation={metrics['val_score_above_099']:.2%}")
            if next_lr != current_lr:
                print(f'[LR UPDATE] {current_lr:.1e} -> {next_lr:.1e}')
        # Final weights are compared against the best validation epoch.
        atomic_torch_save({
            'config': experiment_config,
            'completed': True,
            'next_epoch': E2E_EPOCHS,
            'model_state_dict': model.state_dict(),
        }, run_dir / 'last.pt')
        print('Best Epoch:', best_epoch)
        return pd.DataFrame(history)

    # Single-stage Feasibility Training
    for name, kind, weight in E2E_EXPERIMENTS:
        if name not in RUN_E2E_MODELS:
            print('[SKIP] Not selected:', name)
            continue
        train_e2e(name, kind, weight)
        gc.collect()
        torch.cuda.empty_cache()

    completed_histories = []
    for name, _, _ in E2E_EXPERIMENTS:
        history_path = E2E_RESULT_DIR / name / 'history.csv'
        if not history_path.exists():
            continue
        history_df = pd.read_csv(history_path)
        if len(history_df) != E2E_EPOCHS:
            print('[NOTE] Incomplete:', name)
            continue
        assert history_df['epoch'].tolist() == list(range(1, E2E_EPOCHS + 1))
        completed_histories.append(history_df)

    assert completed_histories
    e2e_history = pd.concat(completed_histories, ignore_index=True)
    e2e_history.to_csv(E2E_RESULT_DIR / 'all_history.csv', index=False)
    e2e_best = e2e_history.sort_values(
        by=['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
        ascending=[False, False, True, True]
    ).drop_duplicates('model').reset_index(drop=True)
    e2e_final = e2e_history[e2e_history['epoch'] == E2E_EPOCHS].reset_index(drop=True)
    columns = [
        'model',
        'epoch',
        'learning_rate',
        'val_base_loss',
        'val_auc',
        'val_mae',
        'val_mid_ap',
        'val_mid_f1',
        'val_localization'
    ]
    print('\n========== E2E Best Checkpoints ==========')
    display(e2e_best[columns].round(6))
    print('\n========== E2E Final Epoch ==========')
    display(e2e_final[columns].round(6))
    relation_columns = [
        'model',
        'epoch',
        'val_D_swap',
        'val_D_other',
        'val_relative_gap',
        'val_other_drift',
        'val_score_mean',
        'val_score_std',
        'val_mean_sigmoid_derivative'
    ]
    available_columns = [col for col in relation_columns if col in e2e_best.columns]
    print('\n========== E2E Relation Diagnostics ==========')
    display(e2e_best[available_columns].round(6))
    e2e_best.to_csv(E2E_RESULT_DIR / 'best_comparison.csv', index=False)
    e2e_final.to_csv(E2E_RESULT_DIR / 'final_comparison.csv', index=False)
    print('\nRun ID:', E2E_RUN_ID)
    print('Checkpoints:', E2E_CKPT_DIR)
    print('Results:', E2E_RESULT_DIR)
    print('Completed models:', e2e_history['model'].unique().tolist())

    state.E2E_CKPT_DIR = E2E_CKPT_DIR
    state.E2E_CONFIG = E2E_CONFIG
    state.E2E_RESULT_DIR = E2E_RESULT_DIR
    state.E2E_RUN_ID = E2E_RUN_ID
    state.build_e2e_model = build_e2e_model
    state.train_e2e = train_e2e
