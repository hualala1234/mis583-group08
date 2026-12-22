"""訓練參考模型M0。"""


def run(state):
    import config as cfg
    import gc
    import hashlib
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import random
    import shutil
    import torch
    import torch.nn.functional as F
    from mis583_runtime import (
        DatasetIterator_VICTOR,
        PROJECT_ROOT,
        VICTOR,
        VICTOR_COMMIT,
        fetch_features,
    )
    from IPython.display import display
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from torch.utils.data import DataLoader, Subset
    from tqdm.auto import tqdm

    FEATURE_CACHE_KEY = state.FEATURE_CACHE_KEY
    FLIP_RUN_ID = state.FLIP_RUN_ID
    IMAGE_CACHE_KEY = state.IMAGE_CACHE_KEY

    atomic_torch_save = state.atomic_torch_save
    atomic_write = state.atomic_write

    file_sha256 = state.file_sha256

    SPLITS = ['train', 'valid', 'test']
    IMAGE_MODEL = 'vit_base_patch32_224'
    PRETRAINING_METHOD = 'FLIP'
    MAX_ITEMS = 19
    M = 2
    VF_DIM = 512
    TF_DIM = 512
    EMB_DIM = VF_DIM + TF_DIM
    flip_config = json.loads((PROJECT_ROOT / 'checkpoints' / 'flip' / FLIP_RUN_ID / 'config.json').read_text())

    # 載入 VICTOR 訓練資料
    MISFIT_CACHE_KEY = flip_config['data_version']
    MISFIT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'misfits' / MISFIT_CACHE_KEY
    MERGED_FEATURE_DIR = PROJECT_ROOT / 'features' / 'flip' / FEATURE_CACHE_KEY / 'merged'
    LOCAL_POLYVORE_DIR = (cfg.LOCAL_ROOT / f'data/polyvore_clean_{IMAGE_CACHE_KEY}')
    LOCAL_FEATURE_DIR = LOCAL_POLYVORE_DIR / 'features'
    LOCAL_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    VICTOR_DATA_PATH = str(LOCAL_POLYVORE_DIR) + '/'
    misfit_dfs = {split: pd.read_pickle(MISFIT_DIR / f'disjoint_gen{M}_{MAX_ITEMS}_{split}.pkl') for split in SPLITS}
    train_df = misfit_dfs['train']
    valid_df = misfit_dfs['valid']
    test_df = misfit_dfs['test']
    manifest = json.loads((MERGED_FEATURE_DIR / 'complete.json').read_text())
    assert manifest['feature_cache_key'] == FEATURE_CACHE_KEY
    assert manifest['flip_run_id'] == FLIP_RUN_ID
    for filename, record in manifest['files'].items():
        source = MERGED_FEATURE_DIR / filename
        destination = LOCAL_FEATURE_DIR / filename
        valid_local = destination.is_file() and destination.stat().st_size == record['size'] and (file_sha256(destination) == record['sha256'])
        if not valid_local:
            temp = destination.with_suffix(destination.suffix + '.tmp')
            shutil.copyfile(source, temp)
            assert file_sha256(temp) == record['sha256']
            temp.replace(destination)
            print('[RESTORE]', filename)
        else:
            print('[SKIP]', filename)

    vf_df, tf_df = fetch_features(
        data_path=VICTOR_DATA_PATH,
        choose_image_model=IMAGE_MODEL,
        pretraining_method=PRETRAINING_METHOD
    )
    assert vf_df.shape == (VF_DIM, 135299)
    assert tf_df.shape == (TF_DIM, 135299)
    assert vf_df.columns.equals(tf_df.columns)
    assert vf_df.columns.is_unique

    def build_victor_dataset(df):
        return DatasetIterator_VICTOR(
            input_data=df,
            data_path=VICTOR_DATA_PATH,
            vf_df=vf_df,
            tf_df=tf_df,
            vf_shape=VF_DIM,
            tf_shape=TF_DIM,
            limit_items=MAX_ITEMS,
            use_misfits=True,
            use_features=['images', 'texts'],
            fine_tune_vf=False
        )

    train_dataset = build_victor_dataset(train_df)
    valid_dataset = build_victor_dataset(valid_df)
    test_dataset = build_victor_dataset(test_df)
    x, (y_reg, y_mid), pad = train_dataset[0]
    assert x.shape == (MAX_ITEMS, EMB_DIM)
    assert y_mid.shape == (MAX_ITEMS,)
    assert np.all(x[:int(pad)] == 0)
    print('\n========== VICTOR Dataset ==========')
    print('Train samples:', len(train_dataset))
    print('Valid samples:', len(valid_dataset))
    print('Test samples :', len(test_dataset))
    print('\n========== Sample Shapes ==========')
    print('Input features:', x.shape)
    print('Compatibility target:', y_reg)
    print('MID targets:', y_mid.shape)
    print('Padding count:', pad)
    print('Valid items:', MAX_ITEMS - int(pad))

    M0_CONFIG = {
        'emb_dim': 1024,
        'tf_layers': 8,
        'tf_head': 16,
        'tf_dim': 64,
        'activation': 'gelu',
        'dropout': 0.2,
        'limit_items': 19,
        'use_OCr': True,
        'use_MID': True,
        'use_misfits': True,
        'fine_tune_vf': False,
        'choose_cv_model': 'vit_base_patch32_224',
        'use_cls_token': True,
        'use_extra_attention': False
    }
    M0_SEED = cfg.SEED
    M0_LR = cfg.M0_LR
    M0_EPOCHS = cfg.M0_EPOCHS
    MID_ALPHA = cfg.MID_ALPHA
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert DEVICE.type == 'cuda', 'GPU is required.'

    def build_m0():
        return VICTOR(device=DEVICE, **M0_CONFIG).to(DEVICE)

    # VICTOR 模型初始化
    def valid_item_mask(pad_positions, max_items=19):
        positions = torch.arange(max_items, device=pad_positions.device)
        return positions.unsqueeze(0) >= pad_positions.long().reshape(-1, 1)

    def masked_mid_bce(logits, targets, pad_positions):
        logits = logits.reshape_as(targets)
        mask = valid_item_mask(pad_positions, targets.shape[1])
        per_item_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        per_outfit_loss = (per_item_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return per_outfit_loss.mean()

    def victor_loss(outputs, y_reg, y_mid, pad_positions):
        pred_reg, pred_mid = outputs
        loss_reg = F.mse_loss(pred_reg.reshape_as(y_reg), y_reg)
        loss_mid = masked_mid_bce(pred_mid, y_mid, pad_positions)
        total_loss = loss_reg + MID_ALPHA * loss_mid
        return (total_loss, loss_reg, loss_mid)


    M0_BATCH_SIZE = cfg.M0_BATCH_SIZE
    EARLY_STOP_EPOCHS = 10
    NUM_WORKERS = 0
    DEVICE = torch.device('cuda')
    assert torch.cuda.is_available()
    m0_train_config = {
        'model': M0_CONFIG,
        'seed': M0_SEED,
        'batch_size': M0_BATCH_SIZE,
        'learning_rate': M0_LR,
        'epochs': M0_EPOCHS,
        'mid_alpha': MID_ALPHA,
        'optimizer': 'Adam',
        'scheduler': 'StepLR',
        'step_size': 10,
        'gamma': 0.1,
        'early_stop_epochs': EARLY_STOP_EPOCHS,
        'selection': 'TOPSIS_MAE_ExactMatch',
        'mid_reduction': 'per_outfit_mean',
        'feature_cache_key': FEATURE_CACHE_KEY,
        'misfit_cache_key': MISFIT_CACHE_KEY,
        'victor_commit': VICTOR_COMMIT,
        'torch_version': str(torch.__version__),
        'training_version': 'm0_resume_v1'
    }

    # M0 模型訓練
    M0_RUN_ID = hashlib.sha256(json.dumps(m0_train_config, sort_keys=True).encode()).hexdigest()[:16]
    M0_RUN_DIR = PROJECT_ROOT / 'checkpoints' / 'phase_a' / M0_RUN_ID
    M0_EPOCH_DIR = M0_RUN_DIR / 'epochs'
    M0_EPOCH_DIR.mkdir(parents=True, exist_ok=True)
    M0_BEST_PATH = M0_RUN_DIR / 'best.pt'
    M0_HISTORY_PATH = M0_RUN_DIR / 'history.csv'
    atomic_write(M0_RUN_DIR / 'config.json', json.dumps(m0_train_config, indent=4))
    print('M0 Run ID:', M0_RUN_ID)
    print('Checkpoint directory:', M0_RUN_DIR)

    def select_best_topsis(history):
        matrix = np.asarray(
            [[round(row['val_mae'], 4), 1 - row['val_exact_match']] for row in history],
            dtype=np.float64
        )
        norms = np.linalg.norm(matrix, axis=0)
        norms = np.where(norms == 0, 1.0, norms)
        weighted = matrix / norms * 0.5
        ideal_best = weighted.min(axis=0)
        ideal_worst = weighted.max(axis=0)
        d_best = np.linalg.norm(weighted - ideal_best, axis=1)
        d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)
        denominator = d_best + d_worst
        scores = np.divide(d_worst, denominator, out=np.full_like(d_worst, 0.5), where=denominator > 0)
        best_idx = max(range(len(scores)), key=lambda i: (scores[i], i))
        return (history[best_idx]['epoch'], scores)


    @torch.no_grad()
    def evaluate_m0(model, loader, input_df):
        model.eval()
        all_reg = []
        all_reg_targets = []
        all_mid = []
        all_mid_targets = []
        all_masks = []
        loss_sums = np.zeros(3, dtype=np.float64)
        sample_count = 0
        for x, (y_reg, y_mid), pad in tqdm(loader, desc='Validation', leave=False):
            x = x.to(DEVICE, non_blocking=True)
            y_reg = y_reg.to(DEVICE, non_blocking=True)
            y_mid = y_mid.to(DEVICE, non_blocking=True)
            pad = pad.to(DEVICE, non_blocking=True)
            outputs = model(x, pad)
            pred_reg = outputs[0].reshape_as(y_reg)
            pred_mid = outputs[1].reshape_as(y_mid)
            losses = victor_loss(outputs, y_reg, y_mid, pad)
            assert all((torch.isfinite(loss).item() for loss in losses)), 'Non-finite validation loss.'
            batch_size = len(x)
            loss_sums += np.array([loss.item() for loss in losses]) * batch_size
            sample_count += batch_size
            all_reg.append(pred_reg.cpu().numpy())
            all_reg_targets.append(y_reg.cpu().numpy())
            all_mid.append(torch.sigmoid(pred_mid).cpu().numpy())
            all_mid_targets.append(y_mid.cpu().numpy())
            all_masks.append(valid_item_mask(pad, y_mid.shape[1]).cpu().numpy())
        pred_reg = np.concatenate(all_reg)
        y_reg = np.concatenate(all_reg_targets)
        pred_mid = np.concatenate(all_mid)
        y_mid = np.concatenate(all_mid_targets)
        mask = np.concatenate(all_masks)
        mid_binary = np.round(pred_mid).astype(int)
        mae = np.abs(pred_reg - y_reg).mean()
        mse = np.square(pred_reg - y_reg).mean()
        accuracy = (mid_binary[mask] == y_mid[mask]).mean()
        exact_match = ((mid_binary == y_mid) | ~mask).all(axis=1).mean()
        mid_ap = average_precision_score(y_mid[mask], pred_mid[mask])
        mid_f1 = f1_score(y_mid[mask], mid_binary[mask], zero_division=0)
        single_swap = (input_df['altered'] & (input_df['num_swaps'] == 1)).to_numpy()
        masked_scores = np.where(mask, pred_mid, -np.inf)
        predicted_positions = masked_scores.argmax(axis=1)
        true_positions = y_mid.argmax(axis=1)
        localization = (predicted_positions[single_swap] == true_positions[single_swap]).mean()
        original = (~input_df['altered']).to_numpy()
        auc = roc_auc_score(y_reg[original], pred_reg[original])
        avg_losses = loss_sums / sample_count
        return {
            'val_loss': float(avg_losses[0]),
            'val_mae': float(mae),
            'val_mse': float(mse),
            'val_mid_bce': float(avg_losses[2]),
            'val_auc': float(auc),
            'val_mid_accuracy': float(accuracy),
            'val_exact_match': float(exact_match),
            'val_mid_ap': float(mid_ap),
            'val_mid_f1': float(mid_f1),
            'val_localization': float(localization)
        }

    def save_history(history):
        atomic_write(M0_HISTORY_PATH, pd.DataFrame(history).to_csv(index=False))

    def finalize_m0(history):
        best_epoch, scores = select_best_topsis(history)
        best_source = M0_EPOCH_DIR / f'epoch_{best_epoch:03d}.pt'
        assert best_source.is_file()
        temp = M0_BEST_PATH.with_suffix('.pt.tmp')
        shutil.copyfile(best_source, temp)
        temp.replace(M0_BEST_PATH)
        result_df = pd.DataFrame(history)
        result_df['topsis_score'] = scores
        atomic_write(M0_HISTORY_PATH, result_df.to_csv(index=False))
        print('\n========== M0 Training Completed ==========')
        print('Best Epoch:', best_epoch)
        print('Best checkpoint:', M0_BEST_PATH)
        display(result_df[result_df['epoch'] == best_epoch])
        return result_df

    def fit_m0():
        assert str(torch.__version__) == m0_train_config['torch_version']
        random.seed(M0_SEED)
        np.random.seed(M0_SEED)
        torch.manual_seed(M0_SEED)
        torch.cuda.manual_seed_all(M0_SEED)
        gc.collect()
        torch.cuda.empty_cache()
        model = build_m0()
        optimizer = torch.optim.Adam(model.parameters(), lr=M0_LR)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=M0_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            generator=torch.Generator().manual_seed(M0_SEED)
        )
        batches_per_epoch = (len(train_dataset) + M0_BATCH_SIZE - 1) // M0_BATCH_SIZE
        running_losses = [0.0, 0.0, 0.0]
        history = []
        no_improvement = 0
        for epoch in range(M0_EPOCHS):
            model.train()
            running_losses = [0.0, 0.0, 0.0]
            generator = torch.Generator().manual_seed(M0_SEED + epoch)
            indices = torch.randperm(len(train_dataset), generator=generator).tolist()
            train_loader = DataLoader(
                Subset(train_dataset, indices),
                batch_size=M0_BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True,
                generator=torch.Generator().manual_seed(M0_SEED + epoch)
            )
            progress = tqdm(
                train_loader,
                total=batches_per_epoch,
                initial=0,
                desc=f'M0 Epoch {epoch + 1}/{M0_EPOCHS}'
            )
            epoch_lr = optimizer.param_groups[0]['lr']
            for batch_idx, (x, (y_reg, y_mid), pad) in enumerate(progress):
                x = x.to(DEVICE, non_blocking=True)
                y_reg = y_reg.to(DEVICE, non_blocking=True)
                y_mid = y_mid.to(DEVICE, non_blocking=True)
                pad = pad.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(x, pad)
                losses = victor_loss(outputs, y_reg, y_mid, pad)
                loss = losses[0]
                assert torch.isfinite(loss), 'Non-finite loss.'
                loss.backward()
                optimizer.step()
                for i, value in enumerate(losses):
                    running_losses[i] += value.item()
                completed_batches = batch_idx + 1
                progress.set_postfix(
                    loss=f'{running_losses[0] / completed_batches:.4f}',
                    mse=f'{running_losses[1] / completed_batches:.4f}',
                    bce=f'{running_losses[2] / completed_batches:.4f}'
                )
            val_metrics = evaluate_m0(model, valid_loader, valid_df)
            result = {
                'epoch': epoch + 1,
                'train_loss': running_losses[0] / batches_per_epoch,
                'train_mse': running_losses[1] / batches_per_epoch,
                'train_mid_bce': running_losses[2] / batches_per_epoch,
                'learning_rate': epoch_lr,
                **val_metrics
            }
            history.append(result)
            best_epoch, scores = select_best_topsis(history)
            print(f"Epoch {epoch + 1}: Val MAE={result['val_mae']:.4f}, MSE={result['val_mse']:.4f}, Exact Match={result['val_exact_match']:.4f}, MID AP={result['val_mid_ap']:.4f}, Localization={result['val_localization']:.4f}")
            print('Current TOPSIS best epoch:', best_epoch)
            atomic_torch_save(
                {
                    'config': m0_train_config,
                    'epoch': epoch,
                    'epoch_number': epoch + 1,
                    'metrics': result,
                    'model_state_dict': model.state_dict()
                },
                M0_EPOCH_DIR / f'epoch_{epoch + 1:03d}.pt'
            )
            if best_epoch == epoch + 1:
                no_improvement = 0
                print('[BEST] New TOPSIS best epoch.')
            else:
                no_improvement += 1
            scheduler.step()
            early_stop = no_improvement >= EARLY_STOP_EPOCHS

            save_history(history)
            if early_stop:
                print('[STOP] Early stopping triggered.')
                break
        return finalize_m0(history)

    done = M0_RUN_DIR / 'completed'
    if done.exists() and (M0_RUN_DIR / 'best.pt').exists() and (M0_RUN_DIR / 'history.csv').exists():
        m0_history_df = pd.read_csv(M0_RUN_DIR / 'history.csv')
    else:
        m0_history_df = fit_m0()
        done.touch()
    gc.collect()
    torch.cuda.empty_cache()
    display(m0_history_df)
    M0_RUN_DIR = PROJECT_ROOT / 'checkpoints' / 'phase_a' / M0_RUN_ID
    M0_BEST_PATH = M0_RUN_DIR / 'best.pt'
    M0_RESULT_DIR = PROJECT_ROOT / 'results' / 'phase_a' / M0_RUN_ID
    M0_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(M0_RUN_DIR / 'history.csv')
    best_row = history.loc[history['topsis_score'].idxmax()]
    best_epoch = int(best_row['epoch'])
    assert M0_BEST_PATH.exists()
    print('Best epoch:', best_epoch)
    print('Actual epochs:', len(history))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.plot(history['epoch'], history['train_loss'], marker='o', label='Train Loss')
    ax.plot(history['epoch'], history['val_loss'], marker='o', label='Validation Loss')
    ax.set_title('Training and Validation Loss')
    ax.legend()
    ax = axes[0, 1]
    ax.plot(history['epoch'], history['val_auc'], marker='o', label='Compatibility AUC')

    # M0 訓練結果與分析
    ax.set_title('Compatibility Prediction')
    ax.legend()
    ax = axes[1, 0]
    for column, label in [('val_mid_ap', 'MID AP'), ('val_mid_f1', 'MID F1'), ('val_localization', 'Localization')]:
        ax.plot(history['epoch'], history[column], marker='o', label=label)

    ax.set_title('Mismatching Item Detection')
    ax.legend()
    ax = axes[1, 1]
    ax.plot(history['epoch'], history['topsis_score'], marker='o', label='TOPSIS')
    ax.set_title('Final TOPSIS Scores')
    ax.legend()
    for ax in axes.flat:
        ax.axvline(best_epoch, color='gray', linestyle='--', alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(M0_RESULT_DIR / 'training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    comparison = pd.DataFrame({
        'Metric': [
            'MAE',
            'MSE',
            'Compatibility AUC',
            'MID Accuracy',
            'Exact Match',
            'MID AP',
            'MID F1',
            'Localization'
        ],
        'Official VICTOR (Table 3)': [0.23, np.nan, 0.93, 0.7329, 0.398, np.nan, np.nan, np.nan],
        'Official Polyvore-D (Table 4)': [np.nan, np.nan, 0.9, np.nan, np.nan, np.nan, np.nan, np.nan],
        'M0 (Cleaned Disjoint Val)': [
            best_row['val_mae'],
            best_row['val_mse'],
            best_row['val_auc'],
            best_row['val_mid_accuracy'],
            best_row['val_exact_match'],
            best_row['val_mid_ap'],
            best_row['val_mid_f1'],
            best_row['val_localization']
        ]
    })
    display(comparison.round(4))
    comparison.to_csv(M0_RESULT_DIR / 'official_comparison.csv', index=False)
    single_indices = np.flatnonzero((valid_df['altered'] & (valid_df['num_swaps'] == 1)).to_numpy())
    item_counts = []
    for idx in single_indices:
        _, (_, y_mid), pad = valid_dataset[int(idx)]
        n_items = MAX_ITEMS - int(pad)
        assert n_items > 0
        assert float(y_mid[int(pad):].sum()) == 1
        item_counts.append(n_items)

    item_counts = np.asarray(item_counts)
    random_localization = np.mean(1.0 / item_counts)
    m0_localization = float(best_row['val_localization'])
    localization_gain = m0_localization - random_localization
    localization_df = pd.DataFrame({
        'Model': ['Random', 'M0'],
        'Localization': [random_localization, m0_localization]
    })
    display(localization_df.round(4))
    print('Single-swap samples:', len(single_indices))
    print('Average outfit size:', item_counts.mean())
    print('M0 improvement over Random:', f'{localization_gain * 100:.2f} pp')
    localization_df.to_csv(M0_RESULT_DIR / 'localization_baseline.csv', index=False)
    summary = {
        'model': 'M0',
        'run_id': M0_RUN_ID,
        'best_epoch': best_epoch,
        'actual_epochs': len(history),
        'checkpoint': str(M0_BEST_PATH),
        'evaluation_split': 'cleaned_disjoint_validation',
        'metrics': {key: float(value) for key, value in best_row.items()},
        'single_swap_samples': len(single_indices),
        'random_localization': float(random_localization),
        'localization_gain_pp': float(localization_gain * 100)
    }
    with open(M0_RESULT_DIR / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=4)

    print('\nResults saved to:', M0_RESULT_DIR)

    state.DEVICE = DEVICE
    state.M0_BEST_PATH = M0_BEST_PATH
    state.M0_CONFIG = M0_CONFIG
    state.MID_ALPHA = MID_ALPHA
    state.MISFIT_CACHE_KEY = MISFIT_CACHE_KEY
    state.MISFIT_DIR = MISFIT_DIR
    state.train_dataset = train_dataset
    state.train_df = train_df
    state.valid_dataset = valid_dataset
    state.valid_df = valid_df
