"""驗證集推論。"""


def run(state):
    import config as cfg
    import gc
    import hashlib
    import json
    import numpy as np
    import os
    import pandas as pd
    import torch
    from IPython.display import display
    from sklearn.metrics import average_precision_score, f1_score
    from tqdm.auto import tqdm

    DEVICE = state.DEVICE
    E2E_RUN_ID = state.E2E_RUN_ID
    PhaseBModelV2 = state.PhaseBModelV2
    make_loader = state.make_loader
    move_batch = state.move_batch
    phase_b_base_loss = state.phase_b_base_loss
    valid_dataset = state.valid_dataset

    ERROR_ROOT = cfg.PROJECT_ROOT
    ERROR_RUN_ID = E2E_RUN_ID
    ERROR_CKPT_DIR = ERROR_ROOT / 'checkpoints' / 'single_stage' / ERROR_RUN_ID
    ERROR_RESULT_DIR = ERROR_ROOT / 'results' / 'single_stage' / ERROR_RUN_ID
    ERROR_ANALYSIS_DIR = ERROR_RESULT_DIR / 'error_analysis'
    PREDICTION_DIR = ERROR_ANALYSIS_DIR / 'predictions'
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    ERROR_CONFIG = json.loads((ERROR_RESULT_DIR / 'config.json').read_text())
    error_history = pd.read_csv(ERROR_RESULT_DIR / 'all_history.csv')
    ERROR_MODEL_ORDER = ['M0-E2E', 'M1-P-E2E', 'M1-PA-E2E', 'M1-PL-E2E']
    ERROR_MODELS = [name for name in ERROR_MODEL_ORDER if name in error_history['model'].unique()]
    ERROR_CHECKPOINTS = ['best', 'last']
    ERROR_N_VALID = 11537
    ERROR_MAX_ITEMS = 19
    ERROR_EPOCHS = ERROR_CONFIG['epochs']
    assert torch.cuda.is_available()
    assert len(valid_dataset) == ERROR_N_VALID
    assert 'M0-E2E' in ERROR_MODELS
    print('Run ID:', ERROR_RUN_ID)
    print('Models:', ERROR_MODELS)
    print('Checkpoints:', ERROR_CHECKPOINTS)
    print('Validation outfits:', ERROR_N_VALID)
    print('Prediction directory:', PREDICTION_DIR)

    def get_checkpoint_history_row(model_name, checkpoint_kind):
        group = error_history[error_history['model'] == model_name]
        assert sorted(group['epoch'].tolist()) == list(range(1, ERROR_EPOCHS + 1))
        if checkpoint_kind == 'best':
            return group.sort_values(
                by=['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
                ascending=[False, False, True, True]
            ).iloc[0]
        if checkpoint_kind == 'last':
            return group[group['epoch'] == ERROR_EPOCHS].iloc[0]
        raise ValueError(checkpoint_kind)

    # Validation Inference & Prediction Cache
    def error_file_sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()

    def atomic_save_npz(path, **arrays):
        temp_path = path.with_suffix('.tmp')
        with open(temp_path, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(temp_path, path)

    def valid_prediction_cache(path, expected_metadata):
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data['metadata'].item())
                if metadata != expected_metadata:
                    return False
                if data['mid_prob'].shape != (ERROR_N_VALID, ERROR_MAX_ITEMS):
                    return False
                for key in ['mid_logits', 'mid_target', 'valid_mask']:
                    if data[key].shape != (ERROR_N_VALID, ERROR_MAX_ITEMS):
                        return False
                for key in ['reg_pred', 'reg_target']:
                    if data[key].shape != (ERROR_N_VALID,):
                        return False
                if not np.array_equal(data['outfit_indices'], np.arange(ERROR_N_VALID)):
                    return False
                if not np.isfinite(data['mid_prob']).all():
                    return False
            return True
        except Exception:
            return False

    def load_error_model(model_name, checkpoint_kind):
        checkpoint_path = ERROR_CKPT_DIR / model_name / f'{checkpoint_kind}.pt'
        assert checkpoint_path.exists(), f'Missing checkpoint: {checkpoint_path}'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert checkpoint['config']['run_id'] == ERROR_RUN_ID
        assert checkpoint['config']['model'] == model_name
        if checkpoint_kind == 'best':
            epoch = int(checkpoint['epoch_number'])
        else:
            assert checkpoint['completed']
            epoch = int(checkpoint['next_epoch'])
        model = PhaseBModelV2(
            model_config=ERROR_CONFIG['model_config'],
            device=DEVICE,
            use_relation=model_name != 'M0-E2E'
        )
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model = model.to(DEVICE)
        model.eval()
        del checkpoint
        gc.collect()
        return (model, epoch)


    @torch.inference_mode()
    def collect_validation_predictions(model):
        model.eval()
        loader, _ = make_loader('valid', epoch=0)
        collected = {
            'outfit_indices': [],
            'mid_logits': [],
            'mid_prob': [],
            'mid_target': [],
            'valid_mask': [],
            'reg_pred': [],
            'reg_target': []
        }
        base_sum = 0.0
        mse_sum = 0.0
        mid_bce_sum = 0.0
        n_samples = 0
        for batch in tqdm(loader, desc='Validation Inference'):
            indices, x, y_reg, y_mid, pad = move_batch(batch)
            outputs = model(x, pad)
            base_loss, mse_loss, mid_loss = phase_b_base_loss(
                outputs,
                y_reg,
                y_mid,
                alpha=ERROR_CONFIG['mid_alpha']
            )
            logits = outputs['pred_mid']
            probs = torch.sigmoid(logits)
            mask = outputs['valid_mask'].bool()
            assert torch.isfinite(logits).all()
            assert torch.isfinite(base_loss)
            collected['outfit_indices'].append(indices.cpu().numpy().reshape(-1))
            collected['mid_logits'].append(logits.cpu().numpy())
            collected['mid_prob'].append(probs.cpu().numpy())
            collected['mid_target'].append(y_mid.cpu().numpy())
            collected['valid_mask'].append(mask.cpu().numpy())
            collected['reg_pred'].append(outputs['pred_reg'].cpu().numpy().reshape(-1))
            collected['reg_target'].append(y_reg.cpu().numpy().reshape(-1))
            batch_size = len(x)
            base_sum += base_loss.item() * batch_size
            mse_sum += mse_loss.item() * batch_size
            mid_bce_sum += mid_loss.item() * batch_size
            n_samples += batch_size
        assert n_samples == ERROR_N_VALID
        arrays = {key: np.concatenate(value, axis=0) for key, value in collected.items()}
        order = np.argsort(arrays['outfit_indices'])
        arrays = {key: value[order] for key, value in arrays.items()}
        assert np.array_equal(arrays['outfit_indices'], np.arange(ERROR_N_VALID))
        assert arrays['mid_prob'].shape == (ERROR_N_VALID, ERROR_MAX_ITEMS)
        mask = arrays['valid_mask'].astype(bool)
        y_true = arrays['mid_target'][mask]
        y_prob = arrays['mid_prob'][mask]
        assert np.isin(y_true, [0, 1]).all()
        y_pred = np.round(y_prob).astype(int)
        metrics = {
            'val_base_loss': base_sum / n_samples,
            'val_mse': mse_sum / n_samples,
            'val_mid_bce': mid_bce_sum / n_samples,
            'val_mid_ap': float(average_precision_score(y_true, y_prob)),
            'val_mid_f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'n_valid_outfits': n_samples,
            'n_valid_items': int(mask.sum()),
            'n_positive_items': int(y_true.sum())
        }
        arrays['inference_metrics'] = np.array(json.dumps(metrics))
        return (arrays, metrics)

    cache_rows = []
    for model_name in ERROR_MODELS:
        for checkpoint_kind in ERROR_CHECKPOINTS:
            print(f'\n========== {model_name} | {checkpoint_kind} ==========')
            history_row = get_checkpoint_history_row(model_name, checkpoint_kind)
            expected_epoch = int(history_row['epoch'])
            checkpoint_path = ERROR_CKPT_DIR / model_name / f'{checkpoint_kind}.pt'
            assert checkpoint_path.exists()
            cache_path = PREDICTION_DIR / f'{model_name}_{checkpoint_kind}.npz'
            metadata = {
                'cache_version': 1,
                'run_id': ERROR_RUN_ID,
                'model': model_name,
                'checkpoint': checkpoint_kind,
                'epoch': expected_epoch,
                'split': 'valid',
                'checkpoint_sha256': error_file_sha256(checkpoint_path),
                'feature_cache_key': ERROR_CONFIG['feature_cache_key'],
                'misfit_cache_key': ERROR_CONFIG['misfit_cache_key']
            }
            if valid_prediction_cache(cache_path, metadata):
                print('[SKIP] Valid prediction cache exists.')
                with np.load(cache_path, allow_pickle=False) as data:
                    metrics = json.loads(data['inference_metrics'].item())
            else:
                model, actual_epoch = load_error_model(model_name, checkpoint_kind)
                assert actual_epoch == expected_epoch
                arrays, metrics = collect_validation_predictions(model)
                for metric in ['val_base_loss', 'val_mse', 'val_mid_ap', 'val_mid_f1']:
                    expected = float(history_row[metric])
                    actual = metrics[metric]
                    print(f'{metric}: History={expected:.6f}, Inference={actual:.6f}')
                    if not np.isclose(expected, actual, rtol=0, atol=2e-05):
                        print('[WARNING] Metric differs from saved training history:', metric)
                arrays['metadata'] = np.array(json.dumps(metadata))
                atomic_save_npz(cache_path, **arrays)
                print('[SAVED]', cache_path.name)
                del model, arrays
                gc.collect()
                torch.cuda.empty_cache()
            cache_rows.append({
                'model': model_name,
                'checkpoint': checkpoint_kind,
                'epoch': expected_epoch,
                **metrics,
                'cache_path': str(cache_path)
            })

    cache_summary = pd.DataFrame(cache_rows)
    display(cache_summary.drop(columns=['cache_path']).round(6))
    cache_summary.to_csv(ERROR_ANALYSIS_DIR / 'prediction_cache_summary.csv', index=False)
    print('\n========== Prediction Cache Completed ==========')
    print('Completed caches:', len(cache_summary))
    print('Prediction directory:', PREDICTION_DIR)

    ROOT = cfg.PROJECT_ROOT
    RUN_ID = E2E_RUN_ID
    RESULT_DIR = ROOT / 'results' / 'single_stage' / RUN_ID
    ANALYSIS_DIR = RESULT_DIR / 'error_analysis'
    PREDICTION_DIR = ANALYSIS_DIR / 'predictions'
    FIGURE_DIR = ANALYSIS_DIR / 'figures'
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(RESULT_DIR / 'all_history.csv')
    config = json.loads((RESULT_DIR / 'config.json').read_text())
    MID_WEIGHT = config['mid_alpha']
    N_EPOCHS = config['epochs']
    MODEL_ORDER = [name for name in [
        'M0-E2E',
        'M1-P-E2E',
        'M1-PA-E2E',
        'M1-PL-E2E'
    ] if name in history['model'].unique()]
    CHECKPOINT_ORDER = ['best', 'last']
    COLORS = {'M0-E2E': '#7F8790', 'M1-P-E2E': '#4C78A8', 'M1-PA-E2E': '#E69F00', 'M1-PL-E2E': '#009E73'}
    predictions = {}
    reference_labels = None
    reference_mask = None
    reference_indices = None
    for model in MODEL_ORDER:
        group = history[history['model'] == model]
        assert sorted(group['epoch'].tolist()) == list(range(1, N_EPOCHS + 1))
        best_epoch = int(group.sort_values(
            ['val_mid_ap', 'val_localization', 'val_base_loss', 'epoch'],
            ascending=[False, False, True, True]
        ).iloc[0]['epoch'])
        for checkpoint in CHECKPOINT_ORDER:
            path = PREDICTION_DIR / f'{model}_{checkpoint}.npz'
            assert path.exists(), f'Missing prediction cache: {path}'
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data['metadata'].item())
                assert metadata['run_id'] == RUN_ID
                assert metadata['model'] == model
                assert metadata['checkpoint'] == checkpoint
                assert metadata['split'] == 'valid'
                assert metadata['epoch'] == (best_epoch if checkpoint == 'best' else N_EPOCHS)
                mask = data['valid_mask'].astype(bool)
                targets = data['mid_target']
                indices = data['outfit_indices']
                if reference_labels is None:
                    reference_labels = targets.copy()
                    reference_mask = mask.copy()
                    reference_indices = indices.copy()
                else:
                    assert np.array_equal(reference_mask, mask)
                    assert np.array_equal(reference_labels[mask], targets[mask])
                    assert np.array_equal(reference_indices, indices)
                y_true = targets[mask].astype(int)
                y_prob = data['mid_prob'][mask]
                y_logits = data['mid_logits'][mask]
                metrics = json.loads(data['inference_metrics'].item())
                predictions[model, checkpoint] = {
                    'model': model,
                    'checkpoint': checkpoint,
                    'epoch': metadata['epoch'],
                    'y_true': y_true,
                    'y_prob': y_prob,
                    'y_logits': y_logits,
                    'metrics': metrics
                }

    state.ANALYSIS_DIR = ANALYSIS_DIR
    state.CHECKPOINT_ORDER = CHECKPOINT_ORDER
    state.COLORS = COLORS
    state.FIGURE_DIR = FIGURE_DIR
    state.MID_WEIGHT = MID_WEIGHT
    state.MODEL_ORDER = MODEL_ORDER
    state.N_EPOCHS = N_EPOCHS
    state.RUN_ID = RUN_ID
    state.config = config
    state.history = history
    state.predictions = predictions
    state.reference_indices = reference_indices
    state.reference_labels = reference_labels
    state.reference_mask = reference_mask
