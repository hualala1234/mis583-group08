"""建立配對與關係模型。"""


def run(state):
    import config as cfg
    import json
    import numpy as np
    import pandas as pd
    import random
    import sys
    import torch
    from mis583_runtime import PROJECT_ROOT
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from training.pair_index import save_pairs

    BASE = state.BASE
    DEVICE = state.DEVICE
    FEATURE_CACHE_KEY = state.FEATURE_CACHE_KEY
    M0_BEST_PATH = state.M0_BEST_PATH
    MID_ALPHA = state.MID_ALPHA
    MISFIT_CACHE_KEY = state.MISFIT_CACHE_KEY
    MISFIT_DIR = state.MISFIT_DIR

    atomic_write = state.atomic_write
    file_sha256 = state.file_sha256
    train_dataset = state.train_dataset
    train_df = state.train_df
    valid_dataset = state.valid_dataset
    valid_df = state.valid_df

    SRC_DIR = PROJECT_ROOT / 'src'
    SRC_DIR.mkdir(parents=True, exist_ok=True)

    def install_model_source(path):
        # Keep the local copy byte-compatible with the recorded experiment.
        source = (BASE / 'models_src' / path.name).read_text(encoding='utf-8')
        if path.exists():
            assert path.read_text(encoding='utf-8') == source, f'Source changed: {path}'
        else:
            atomic_write(path, source)



    PAIR_INDEX_DIR = PROJECT_ROOT / 'data' / 'processed' / 'phase_b' / MISFIT_CACHE_KEY / 'pair_index_v1'
    save_pairs(PAIR_INDEX_DIR, MISFIT_DIR, MISFIT_CACHE_KEY, FEATURE_CACHE_KEY, file_sha256)
    for path in sorted((BASE / 'models_src').glob('phase_b_*.py')):
        install_model_source(SRC_DIR / path.name)

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from phase_b_sampler_v1 import CommonGroupBatchSampler, IndexedDataset, BatchPairIndex
    from phase_b_local_loss_v1 import swap_local_relation_loss
    from phase_b_model_v1 import phase_b_base_loss
    SEED = cfg.SEED
    BATCH_SIZE = cfg.E2E_BATCH_SIZE
    UPDATES = (len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE
    REL_MARGIN = cfg.E2E_MARGIN
    source_hashes = {p.name: file_sha256(p) for p in (BASE / 'models_src').glob('phase_b_*.py')}

    datasets = {'train': IndexedDataset(train_dataset), 'valid': IndexedDataset(valid_dataset)}
    dataframes = {'train': train_df, 'valid': valid_df}
    groups = {}
    pair_lookups = {}
    for split in ['train', 'valid']:
        groups[split] = json.loads((PAIR_INDEX_DIR / f'{split}_groups.json').read_text())
        pair_lookups[split] = BatchPairIndex(pd.read_pickle(PAIR_INDEX_DIR / f'{split}_pairs.pkl'))

    def make_loader(split, epoch=0):
        sampler = CommonGroupBatchSampler(
            groups=groups[split],
            n_samples=len(datasets[split]),
            batch_size=BATCH_SIZE,
            seed=SEED,
            epoch=epoch,
        )
        loader = DataLoader(
            datasets[split],
            batch_sampler=sampler,
            num_workers=0,
            pin_memory=True,
            generator=torch.Generator().manual_seed(SEED)
        )
        return (loader, len(sampler.batches))

    def reset_seed():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    m0_checkpoint = torch.load(M0_BEST_PATH, map_location='cpu', weights_only=False)
    M0_STATE_DICT = m0_checkpoint['model_state_dict']
    del m0_checkpoint

    def move_batch(batch):
        indices, x, (y_reg, y_mid), pad = batch
        return (indices, x.to(DEVICE), y_reg.to(DEVICE), y_mid.to(DEVICE), pad.to(DEVICE))

    def calculate_local(outputs, indices, split, kind):
        pairs = pair_lookups[split].get_pairs(indices)
        p = pairs['parent_pos'].to(DEVICE)
        s = pairs['swapped_pos'].to(DEVICE)
        i = pairs['padded_swap_idx'].to(DEVICE)
        assert torch.equal(outputs['valid_mask'][p], outputs['valid_mask'][s])
        return swap_local_relation_loss(
            original_r=outputs['relations'][p],
            swapped_r=outputs['relations'][s],
            padded_swap_idx=i,
            valid_mask=outputs['valid_mask'][p],
            kind=kind,
            margin=REL_MARGIN
        )


    @torch.no_grad()
    def evaluate_base(model):
        model.eval()
        loader, _ = make_loader('valid')
        all_indices = []
        all_reg = []
        all_reg_targets = []
        all_mid = []
        all_mid_targets = []
        all_masks = []
        base_loss_sum = 0.0
        n_samples = 0
        relation_sums = {
            'D_swap': 0.0,
            'D_other': 0.0,
            'relative_gap': 0.0,
            'other_drift': 0.0,
            'absolute_hinge_active': 0.0,
            'relative_hinge_active': 0.0
        }
        n_pairs = 0
        for batch in tqdm(loader, desc='Validation', leave=False):
            indices, x, y_reg, y_mid, pad = move_batch(batch)
            outputs = model(x, pad)
            base_loss, _, _ = phase_b_base_loss(outputs, y_reg, y_mid, alpha=MID_ALPHA)
            assert torch.isfinite(base_loss)
            base_loss_sum += base_loss.item() * len(x)
            n_samples += len(x)
            all_indices.append(indices.numpy())
            all_reg.append(outputs['pred_reg'].cpu().numpy().reshape(-1))
            all_reg_targets.append(y_reg.cpu().numpy().reshape(-1))
            all_mid.append(torch.sigmoid(outputs['pred_mid']).cpu().numpy())
            all_mid_targets.append(y_mid.cpu().numpy())
            all_masks.append(outputs['valid_mask'].cpu().numpy())
            local = calculate_local(outputs, indices, 'valid', 'relative')
            eligible = local['eligible_relative']
            n_pairs += int(eligible.sum())
            for key in ['D_swap', 'D_other', 'relative_gap', 'other_drift']:
                relation_sums[key] += local[key][eligible].sum().item()
            relation_sums['absolute_hinge_active'] += (local['D_swap'][eligible] < REL_MARGIN).sum().item()
            relation_sums['relative_hinge_active'] += local['hinge_active'][eligible].sum().item()
        assert n_samples == 11537
        assert n_pairs == 2366
        order = np.argsort(np.concatenate(all_indices))
        assert np.array_equal(np.concatenate(all_indices)[order], np.arange(n_samples))
        pred_reg = np.concatenate(all_reg)[order]
        y_reg = np.concatenate(all_reg_targets)[order]
        pred_mid = np.concatenate(all_mid)[order]
        y_mid = np.concatenate(all_mid_targets)[order]
        mask = np.concatenate(all_masks)[order]
        mid_binary = np.round(pred_mid).astype(int)
        original = (~valid_df['altered'].astype(bool)).to_numpy()
        single_swap = (valid_df['altered'].astype(bool) & (valid_df['num_swaps'] == 1)).to_numpy()
        scores = np.where(mask, pred_mid, -np.inf)
        predicted_positions = scores.argmax(axis=1)
        true_positions = y_mid.argmax(axis=1)
        metrics = {
            'val_base_loss': base_loss_sum / n_samples,
            'val_mae': float(np.abs(pred_reg - y_reg).mean()),
            'val_mse': float(np.square(pred_reg - y_reg).mean()),
            'val_auc': float(roc_auc_score(y_reg[original], pred_reg[original])),
            'val_mid_accuracy': float((mid_binary[mask] == y_mid[mask]).mean()),
            'val_exact_match': float(((mid_binary == y_mid) | ~mask).all(axis=1).mean()),
            'val_mid_ap': float(average_precision_score(y_mid[mask], pred_mid[mask])),
            'val_mid_f1': float(f1_score(y_mid[mask], mid_binary[mask], zero_division=0)),
            'val_localization': float((predicted_positions[single_swap] == true_positions[single_swap]).mean())
        }
        metrics.update({f'val_{key}': value / n_pairs for key, value in relation_sums.items()})
        return metrics

    def get_rng_state():
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all()
        }

    def restore_rng_state(state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        torch.cuda.set_rng_state_all(state['cuda'])

    from phase_b_model_v2 import PhaseBModelV2
    def evaluate_relations(model):
        score_chunks = []

        def collect_scores(module, inputs, output):
            relations, pair_mask = output
            upper_mask = torch.triu(pair_mask, diagonal=1)
            scores = relations[upper_mask]
            score_chunks.append(scores.detach().float().cpu().numpy())
        hook = model.relation_network.register_forward_hook(collect_scores)
        try:
            metrics = evaluate_base(model)
        finally:
            hook.remove()
        scores = np.concatenate(score_chunks).astype(np.float64)
        assert len(scores) > 0
        assert np.isfinite(scores).all()
        metrics.update({
            'val_relation_count': int(len(scores)),
            'val_score_mean': float(scores.mean()),
            'val_score_std': float(scores.std()),
            'val_score_min': float(scores.min()),
            'val_score_max': float(scores.max()),
            'val_score_q05': float(np.quantile(scores, 0.05)),
            'val_score_median': float(np.quantile(scores, 0.5)),
            'val_score_q95': float(np.quantile(scores, 0.95)),
            'val_near_zero_rate': float((scores < 0.0001).mean()),
            'val_near_one_rate': float((scores > 1 - 0.0001).mean()),
            'val_score_below_001': float((scores < 0.01).mean()),
            'val_score_above_099': float((scores > 0.99).mean()),
            'val_mean_sigmoid_derivative': float((scores * (1 - scores)).mean())
        })
        return metrics


    assert torch.cuda.is_available()
    assert len(train_dataset) == 36860
    assert len(valid_dataset) == 11537

    E2E_EPOCHS = cfg.E2E_EPOCHS
    E2E_LR = cfg.E2E_LR
    E2E_STEP_SIZE = cfg.E2E_STEP_SIZE
    E2E_GAMMA = cfg.E2E_GAMMA
    E2E_MARGIN = cfg.E2E_MARGIN
    E2E_LAMBDA = cfg.E2E_LAMBDA
    E2E_EXPERIMENTS = [
        ('M0-E2E', None, 0.0),
        ('M1-P-E2E', None, 0.0),
        ('M1-PA-E2E', 'absolute', E2E_LAMBDA),
        ('M1-PL-E2E', 'relative', E2E_LAMBDA)
    ]

    state.BATCH_SIZE = BATCH_SIZE
    state.E2E_EPOCHS = E2E_EPOCHS
    state.E2E_EXPERIMENTS = E2E_EXPERIMENTS
    state.E2E_GAMMA = E2E_GAMMA
    state.E2E_LAMBDA = E2E_LAMBDA
    state.E2E_LR = E2E_LR
    state.E2E_MARGIN = E2E_MARGIN
    state.E2E_STEP_SIZE = E2E_STEP_SIZE
    state.M0_STATE_DICT = M0_STATE_DICT
    state.PAIR_INDEX_DIR = PAIR_INDEX_DIR
    state.PhaseBModelV2 = PhaseBModelV2
    state.REL_MARGIN = REL_MARGIN
    state.SEED = SEED
    state.UPDATES = UPDATES
    state.calculate_local = calculate_local
    state.evaluate_relations = evaluate_relations
    state.get_rng_state = get_rng_state
    state.make_loader = make_loader
    state.move_batch = move_batch
    state.phase_b_base_loss = phase_b_base_loss
    state.reset_seed = reset_seed
    state.restore_rng_state = restore_rng_state
    state.source_hashes = source_hashes
