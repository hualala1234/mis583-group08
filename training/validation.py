"""驗證最佳與最終權重。"""


def run(state):
    import gc
    import hashlib
    import json
    import numpy as np
    import os
    import pandas as pd
    import torch
    from IPython.display import display
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
    from tqdm.auto import tqdm

    DEVICE = state.DEVICE
    PhaseBModelV2 = state.PhaseBModelV2
    V66_CONFIG = state.V66_CONFIG
    V66_EVAL_DIR = state.V66_EVAL_DIR
    V66_EXT_CKPT = state.V66_EXT_CKPT
    V66_EXT_ID = state.V66_EXT_ID
    V66_MODELS = state.V66_MODELS
    V66_PARENT_CKPT = state.V66_PARENT_CKPT
    V66_PARENT_ID = state.V66_PARENT_ID
    V66_PARENT_RESULT = state.V66_PARENT_RESULT
    V66_PRED_DIR = state.V66_PRED_DIR
    make_loader = state.make_loader
    move_batch = state.move_batch
    phase_b_base_loss = state.phase_b_base_loss
    v66_best = state.v66_best
    v66_final = state.v66_final
    v66_optimized_history = state.v66_optimized_history
    v66_valid = state.v66_valid

    assert v66_valid['sample_id'].is_unique
    v66_groups = v66_valid['parent_sample_id'].where(
        v66_valid['parent_sample_id'].notna(),
        v66_valid['sample_id']
    ).astype(str)
    v66_single_swap = (v66_valid['altered'].astype(bool) & (v66_valid['num_swaps'] == 1)).to_numpy()
    assert v66_single_swap.sum() == 2366
    v66_validation_index = pd.DataFrame({
        'outfit_index': np.arange(len(v66_valid)),
        'sample_id': v66_valid['sample_id'].astype(str),
        'parent_group': v66_groups,
        'single_swap': v66_single_swap
    })
    v66_validation_index.to_csv(V66_EVAL_DIR / 'validation_index.csv', index=False)
    print('Validation outfits:', len(v66_validation_index))
    print('Parent groups:', v66_groups.nunique())
    print('Single swaps:', v66_single_swap.sum())
    V66_OLD_CACHE = V66_PARENT_RESULT / 'error_analysis' / 'predictions'
    v66_param_ids = v66_optimized_history[['model', 'parameter_id']].drop_duplicates().set_index('model')['parameter_id'].to_dict()

    def v66_checkpoint_path(model, kind):
        if model.startswith('PL-T'):
            return V66_EXT_CKPT / v66_param_ids[model] / f'{kind}.pt'
        return V66_PARENT_CKPT / model / f'{kind}.pt'

    def v66_file_sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()

    def v66_atomic_save_npz(path, arrays):
        temp = path.with_suffix('.tmp')
        with open(temp, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(temp, path)

    def v66_check_cache(path, expected):
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data['metadata'].item())
                for key, value in expected.items():
                    if metadata.get(key) != value:
                        return False
                if not np.array_equal(data['outfit_indices'], np.arange(11537)):
                    return False
                for key in ['mid_prob', 'mid_logits', 'mid_target', 'valid_mask']:
                    if data[key].shape != (11537, 19):
                        return False
                for key in ['reg_pred', 'reg_target']:
                    if data[key].shape != (11537,):
                        return False
                if not np.isfinite(data['mid_prob']).all():
                    return False
            return True
        except Exception:
            return False

    # 驗證集推論與預測結果快取
    @torch.inference_mode()
    def v66_inference(model_name, kind, path, expected_epoch):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        ckpt_config = checkpoint['config']
        if model_name.startswith('PL-T'):
            assert ckpt_config['hpo_run_id'] == V66_EXT_ID
            assert ckpt_config['parameter_id'] == v66_param_ids[model_name]
        else:
            assert ckpt_config['run_id'] == V66_PARENT_ID
            assert ckpt_config['model'] == model_name
        if kind == 'best':
            actual_epoch = int(checkpoint['epoch_number'])
        else:
            assert checkpoint['completed']
            actual_epoch = int(checkpoint['next_epoch'])
        assert actual_epoch == expected_epoch
        model = PhaseBModelV2(
            model_config=V66_CONFIG['model_config'],
            device=DEVICE,
            use_relation=model_name != 'M0-E2E'
        )
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model = model.to(DEVICE)
        model.eval()
        del checkpoint
        gc.collect()
        collected = {
            'outfit_indices': [],
            'mid_logits': [],
            'mid_prob': [],
            'mid_target': [],
            'valid_mask': [],
            'reg_pred': [],
            'reg_target': []
        }
        loss_sum = np.zeros(3, dtype=np.float64)
        n_samples = 0
        loader, _ = make_loader('valid', epoch=0)
        for batch in tqdm(loader, desc=f'{model_name} | {kind}'):
            indices, x, y_reg, y_mid, pad = move_batch(batch)
            outputs = model(x, pad)
            base, mse, bce = phase_b_base_loss(outputs, y_reg, y_mid, alpha=V66_CONFIG['mid_alpha'])
            logits = outputs['pred_mid']
            batch_arrays = {
                'outfit_indices': indices.cpu().numpy().reshape(-1),
                'mid_logits': logits.cpu().numpy(),
                'mid_prob': torch.sigmoid(logits).cpu().numpy(),
                'mid_target': y_mid.cpu().numpy(),
                'valid_mask': outputs['valid_mask'].bool().cpu().numpy(),
                'reg_pred': outputs['pred_reg'].cpu().numpy().reshape(-1),
                'reg_target': y_reg.cpu().numpy().reshape(-1)
            }
            for key, value in batch_arrays.items():
                collected[key].append(value)
            loss_sum += np.array([base.item(), mse.item(), bce.item()]) * len(x)
            n_samples += len(x)
        arrays = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
        order = np.argsort(arrays['outfit_indices'])
        arrays = {key: value[order] for key, value in arrays.items()}
        assert n_samples == 11537
        assert np.array_equal(arrays['outfit_indices'], np.arange(11537))
        metrics = {
            'val_base_loss': float(loss_sum[0] / n_samples),
            'val_mse': float(loss_sum[1] / n_samples),
            'val_mid_bce': float(loss_sum[2] / n_samples)
        }
        arrays['inference_metrics'] = np.array(json.dumps(metrics))
        del model, outputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return arrays

    def v66_prediction_metrics(path):
        with np.load(path, allow_pickle=False) as data:
            mask = data['valid_mask'].astype(bool)
            target = data['mid_target']
            prob = data['mid_prob']
            y_true = target[mask]
            y_prob = prob[mask]
            assert np.isin(y_true, [0, 1]).all()
            assert np.isfinite(y_prob).all()
            pred_position = np.where(mask, prob, -np.inf).argmax(axis=1)
            true_position = target.argmax(axis=1)
            metrics = json.loads(data['inference_metrics'].item())
            metrics.update({
                'val_mid_ap': float(average_precision_score(y_true, y_prob)),
                'val_mid_f1': float(f1_score(y_true, np.round(y_prob).astype(int), zero_division=0)),
                'val_localization': float((pred_position[v66_single_swap] == true_position[v66_single_swap]).mean())
            })
        return metrics

    v66_cache_rows = []
    for model in V66_MODELS:
        for kind in ['best', 'last']:
            print(f'\n========== {model} | {kind} ==========')
            table = v66_best if kind == 'best' else v66_final
            row = table[table['model'] == model].iloc[0]
            epoch = int(row['epoch'])
            checkpoint_path = v66_checkpoint_path(model, kind)
            assert checkpoint_path.exists()
            metadata = {
                'run_id': V66_EXT_ID if model.startswith('PL-T') else V66_PARENT_ID,
                'model': model,
                'checkpoint': kind,
                'epoch': epoch,
                'split': 'valid',
                'checkpoint_sha256': v66_file_sha256(checkpoint_path),
                'feature_cache_key': V66_CONFIG['feature_cache_key'],
                'misfit_cache_key': V66_CONFIG['misfit_cache_key']
            }
            old_path = V66_OLD_CACHE / f'{model}_{kind}.npz'
            new_path = V66_PRED_DIR / f'{model}_{kind}.npz'
            if v66_check_cache(new_path, metadata):
                cache_path = new_path
                print('[SKIP] 新版快取已存在。')
            elif v66_check_cache(old_path, metadata):
                cache_path = old_path
            else:
                arrays = v66_inference(model, kind, checkpoint_path, epoch)
                arrays['metadata'] = np.array(json.dumps(metadata))
                v66_atomic_save_npz(new_path, arrays)
                cache_path = new_path
                del arrays
                print('[SAVED]', cache_path.name)
            metrics = v66_prediction_metrics(cache_path)
            for metric in ['val_base_loss', 'val_mse', 'val_mid_ap', 'val_mid_f1', 'val_localization']:
                assert np.isclose(
                    metrics[metric],
                    row[metric],
                    rtol=0,
                    atol=2e-05
                ), f'{model}/{kind}: {metric} 不一致。 Cache={metrics[metric]}, History={row[metric]}'
            v66_cache_rows.append({
                'model': model,
                'checkpoint': kind,
                'epoch': epoch,
                **metrics,
                'cache_path': str(cache_path)
            })

    v66_cache_summary = pd.DataFrame(v66_cache_rows)
    assert len(v66_cache_summary) == 12
    v66_cache_summary.to_csv(V66_EVAL_DIR / 'prediction_cache_summary.csv', index=False)
    display(v66_cache_summary.drop(columns=['cache_path']).round(6))
    v66_cache_summary = pd.read_csv(V66_EVAL_DIR / 'prediction_cache_summary.csv')
    v66_validation_index = pd.read_csv(V66_EVAL_DIR / 'validation_index.csv')
    v66_single_swap = v66_validation_index['single_swap'].astype(bool).to_numpy()
    assert v66_single_swap.sum() == 2366
    v66_predictions = {}
    reference_mask = None
    reference_target = None
    for _, row in v66_cache_summary.iterrows():
        model = row['model']
        kind = row['checkpoint']
        with np.load(row['cache_path'], allow_pickle=False) as data:
            metadata = json.loads(data['metadata'].item())
            assert metadata['model'] == model
            assert metadata['checkpoint'] == kind
            assert metadata['epoch'] == int(row['epoch'])
            assert metadata['split'] == 'valid'
            mask = data['valid_mask'].astype(bool)
            target = data['mid_target']
            prob = data['mid_prob']
            assert np.array_equal(data['outfit_indices'], v66_validation_index['outfit_index'].to_numpy())
            if reference_mask is None:
                reference_mask = mask.copy()
                reference_target = target.copy()
            else:
                assert np.array_equal(reference_mask, mask)
                assert np.array_equal(reference_target[mask], target[mask])
            y_true = target[mask].astype(int)
            y_prob = prob[mask]
            pred_position = np.where(mask, prob, -np.inf).argmax(axis=1)
            true_position = target.argmax(axis=1)
            v66_predictions[model, kind] = {
                'epoch': int(row['epoch']),
                'y_true': y_true,
                'y_prob': y_prob,
                'mask': mask,
                'localization_correct': (pred_position[v66_single_swap] == true_position[v66_single_swap]).astype(int)
            }

    assert len(v66_predictions) == 12
    print('有效商品數：', reference_mask.sum())
    print('實際不相容標籤比例：', reference_target[reference_mask].mean())

    def v66_threshold_metrics(y_true, y_prob, threshold, original_round=False):
        if original_round:
            y_pred = np.round(y_prob).astype(int)
        else:
            y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        return {
            'threshold': float(threshold),
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predicted_positive_rate': y_pred.mean(),
            'false_positive_rate': fp / max(fp + tn, 1),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp)
        }

    state.reference_mask = reference_mask
    state.reference_target = reference_target
    state.v66_predictions = v66_predictions
    state.v66_single_swap = v66_single_swap
    state.v66_threshold_metrics = v66_threshold_metrics
    state.v66_validation_index = v66_validation_index
