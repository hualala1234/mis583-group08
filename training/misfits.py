"""建立與檢查MISFITs。"""


def run(state):
    import config as cfg
    import hashlib
    import importlib.util
    import json
    import numpy as np
    import pandas as pd
    import shutil
    from mis583_runtime import (
        MANIFEST_DIR,
        PROCESSED_DATA_DIR,
        SRC_DIR,
        VICTOR_COMMIT,
        VICTOR_REPO_DIR,
        set_seed,
    )
    from IPython.display import display
    from tqdm.auto import tqdm

    DATASET_REVISION = state.DATASET_REVISION
    LOCAL_POLYVORE_DIR = state.LOCAL_POLYVORE_DIR

    SPLITS = state.SPLITS

    VICTOR_DATA_PATH = state.VICTOR_DATA_PATH

    atomic_write = state.atomic_write
    clean_item_ids = state.clean_item_ids

    # 修改官方 Generator
    source = (VICTOR_REPO_DIR / 'prepare_polyvore.py').read_text(encoding='utf-8')

    def replace_once(old, new):
        nonlocal source
        assert source.count(old) == 1, f'Patch mismatch: {old[:80]}'
        source = source.replace(old, new, 1)

    replace_once('    polyvore_version,\n):', '    polyvore_version,\n    split,\n):')
    replace_once(
        'with open(data_path + "item_ids", "r") as fp:\n            cols = json.load(fp)',
        'with open(data_path + "split_item_ids.json", "r") as fp:\n            cols = json.load(fp)[input_data]'
    )
    replace_once(
        'actual_item_positions = non_zero_items[np.nonzero(change_these)[0]]',
        'actual_item_positions = np.flatnonzero(\n                current_outfit != "0"\n            )[np.nonzero(change_these)[0]]'
    )
    replace_once('current_outfit_df[i][int(item_idxs[i]) - 1]', 'current_outfit_df.iloc[i][int(item_idxs[i]) - 1]')
    replace_once('df.index = df.set_id', 'df.index = df.set_id.astype(str)')
    replace_once('if len(outfit_idxs) == 1:', 'if target == 1:')
    replace_once(
        'for line in tqdm(lines, total=len(lines)):',
        'for line_idx, line in enumerate(tqdm(lines, total=len(lines))):'
    )
    replace_once(
        '"target": target,',
        """"target": target,
                "split": input_data,
                "sample_id": f"{input_data}_{line_idx}",
                "parent_sample_id": (
                    f"{input_data}_{line_idx}" if target == 1 else None
                ),
                "parent_outfit_id": (
                    outfit_idxs[0] if target == 1 else None
                ),
                "num_swaps": 0,
                "swap_indices": [],"""
    )
    replace_once(
        '                for _ in range(generate_per_outfit):',
        '                for gen_idx in range(generate_per_outfit):'
    )
    start = source.index('                        positions_items_to_change = []')
    end = source.index('                        copy_outfit["MID_target"] = mid_array', start)
    source = source[:start] + """                        positions_items_to_change = to_change_list[0]

                        blocked = set(
                            outfit_dict["outfit_items"].tolist()
                        )

                        valid_swap = True

                        for j in positions_items_to_change:

                            current_cat = outfit_dict["item_categories"][j]

                            candidates = category_x_itemID[str(current_cat)]

                            # 排除原始商品及已選取的替換商品
                            available = [
                                x for x in candidates if x not in blocked
                            ]

                            if not available:
                                valid_swap = False
                                break

                            substitute_item = random.choice(available)

                            copy_outfit["outfit_items"][j] = substitute_item
                            mid_array[j] = 1
                            blocked.add(substitute_item)

                        # 無合法替換商品時，不生成錯誤樣本
                        if not valid_swap:
                            continue

                        copy_outfit["sample_id"] = (
                            f"{input_data}_{line_idx}_misfit_{gen_idx}"
                        )

                        copy_outfit["num_swaps"] = int(mid_array.sum())

                        # 保存未 Padding 的位置索引
                        copy_outfit["swap_indices"] = (
                            np.flatnonzero(mid_array)
                            - outfit_dict["PAD0_N"]
                        ).astype(int).tolist()

""" + source[end:]
    source = source[:source.index('\n    if use_misfits:\n')]
    source += '\n    return remap_data(\n        input_data=split,\n        polyvore_version=polyvore_version,\n        limit_items=limit_items,\n        use_desc=use_descriptions,\n        generate_per_outfit=(\n            generate_per_outfit if use_misfits else 0\n        ),\n    )\n'
    ADAPTED_PREPARE_PATH = SRC_DIR / 'prepare_polyvore_adapted.py'
    compile(source, str(ADAPTED_PREPARE_PATH), 'exec')
    ADAPTED_PREPARE_PATH.write_text(source, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('prepare_polyvore_adapted', ADAPTED_PREPARE_PATH)
    prepare_adapted = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_adapted)
    fetch_polyvore_adapted = prepare_adapted.fetch_polyvore
    shutil.copy2(MANIFEST_DIR / 'clean_split_item_ids.json', LOCAL_POLYVORE_DIR / 'split_item_ids.json')
    print('Source:', ADAPTED_PREPARE_PATH)
    M = 2

    # 生成 MISFITs 並永久儲存
    MAX_ITEMS = 19
    MISFIT_SEED = cfg.SEED
    misfit_config = {
        'victor_commit': VICTOR_COMMIT,
        'dataset_revision': DATASET_REVISION,
        'polyvore_version': 'disjoint',
        'generate_per_outfit': M,
        'limit_items': MAX_ITEMS,
        'seed': MISFIT_SEED,
        'replacement_pool': 'split_specific',
        'generator_sha256': hashlib.sha256(ADAPTED_PREPARE_PATH.read_bytes()).hexdigest(),
        'input_sha256': {filename: hashlib.sha256((LOCAL_POLYVORE_DIR / filename).read_bytes()).hexdigest() for filename in [
            'categories.csv',
            'polyvore_item_metadata.json',
            'split_item_ids.json',
            *[f'disjoint/{s}.json' for s in SPLITS],
            *[f'disjoint/compatibility_{s}.txt' for s in SPLITS]
        ]}
    }
    MISFIT_CACHE_KEY = hashlib.sha256(json.dumps(misfit_config, sort_keys=True).encode()).hexdigest()[:16]
    MISFIT_DIR = PROCESSED_DATA_DIR / 'misfits' / MISFIT_CACHE_KEY
    MISFIT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(MISFIT_DIR / 'config.json', json.dumps(misfit_config, indent=4))
    misfit_dfs = {}
    for split_idx, split in enumerate(SPLITS):
        print(f'\n========== {split.upper()} ==========')
        filename = f'disjoint_gen{M}_{MAX_ITEMS}_{split}.pkl'
        save_path = MISFIT_DIR / filename
        if save_path.exists():
            df = pd.read_pickle(save_path)
            print('[SKIP] Loaded cached MISFITs.')
        else:
            set_seed(MISFIT_SEED + split_idx)
            df = fetch_polyvore_adapted(
                data_path=VICTOR_DATA_PATH,
                use_misfits=True,
                generate_per_outfit=M,
                limit_items=MAX_ITEMS,
                use_descriptions=False,
                polyvore_version='disjoint',
                split=split
            )
            if split == 'train':
                df = df.sample(frac=1, random_state=MISFIT_SEED).reset_index(drop=True)
            temp_path = save_path.with_suffix('.pkl.tmp')
            df.to_pickle(temp_path)
            temp_path.replace(save_path)
            print('[SAVED]', save_path)
        misfit_dfs[split] = df
        local_path = LOCAL_POLYVORE_DIR / 'misfits' / filename
        temp_local = local_path.with_suffix('.pkl.tmp')
        shutil.copy2(save_path, temp_local)
        temp_local.replace(local_path)
        print('Total samples:', len(df))

    train_df = misfit_dfs['train']
    valid_df = misfit_dfs['valid']
    test_df = misfit_dfs['test']
    print('\nMISFIT cache directory:', MISFIT_DIR)
    misfit_statistics = []
    swap_distributions = []

    # MISFITs 完整性檢查
    for split, df in misfit_dfs.items():
        print(f'\n========== {split.upper()} ==========')
        positive = df[~df['altered'] & (df['target'] == 1)]
        negative = df[~df['altered'] & (df['target'] == 0)]
        misfits = df[df['altered']]
        single_swap = misfits[misfits['num_swaps'] == 1]
        multi_swap = misfits[misfits['num_swaps'] > 1]
        assert df['sample_id'].is_unique
        parent_lookup = positive.set_index('sample_id')
        for row in tqdm(df.itertuples(index=False), total=len(df), desc='Check samples'):
            items = np.asarray(row.outfit_items)
            pad = int(row.PAD0_N)
            assert len(items) == MAX_ITEMS
            assert len(row.MID_target) == MAX_ITEMS
            assert 0 <= pad < MAX_ITEMS
            assert np.all(items[:pad] == '0')
            assert np.all(items[pad:] != '0')
            assert set(items[pad:]) <= clean_item_ids[split]
        for row in tqdm(misfits.itertuples(index=False), total=len(misfits), desc='Check MISFIT pairs'):
            parent = parent_lookup.loc[row.parent_sample_id]
            original = np.asarray(parent['outfit_items'])
            swapped = np.asarray(row.outfit_items)
            pad = int(row.PAD0_N)
            n = MAX_ITEMS - pad
            k = int(row.num_swaps)
            assert parent['parent_outfit_id'] == row.parent_outfit_id
            assert int(parent['PAD0_N']) == pad
            changed = np.flatnonzero(original != swapped)
            mid_positions = np.flatnonzero(row.MID_target)
            assert np.array_equal(changed, mid_positions)
            assert len(changed) == k
            assert (changed - pad).tolist() == row.swap_indices
            assert 1 <= k <= n - 2
            assert np.isclose(row.target, round(1 - k / n, 4))
            assert np.array_equal(parent['item_categories'], row.item_categories)
        eligible_originals = (MAX_ITEMS - positive['PAD0_N'] > 2).sum()
        expected_misfits = int(eligible_originals * M)
        misfit_statistics.append({
            'split': split,
            'compatible': len(positive),
            'incompatible': len(negative),
            'eligible_originals': int(eligible_originals),
            'expected_misfits': expected_misfits,
            'actual_misfits': len(misfits),
            'failed_generations': expected_misfits - len(misfits),
            'single_swap': len(single_swap),
            'multi_swap': len(multi_swap),
            'single_swap_ratio': round(len(single_swap) / max(len(misfits), 1), 4),
            'total': len(df)
        })
        distribution = misfits['num_swaps'].value_counts()
        for k, count in distribution.items():
            swap_distributions.append({'split': split, 'num_swaps': int(k), 'count': int(count)})

    misfit_statistics_df = pd.DataFrame(misfit_statistics)
    swap_distribution_df = pd.DataFrame(swap_distributions).pivot(
        index='num_swaps',
        columns='split',
        values='count'
    ).fillna(0).astype(int)
    print('\n========== MISFIT Statistics ==========')
    display(misfit_statistics_df)
    print('\n========== Swap Distribution ==========')
    display(swap_distribution_df)
    misfit_statistics_df.to_csv(MISFIT_DIR / 'misfit_statistics.csv', index=False)
    swap_distribution_df.to_csv(MISFIT_DIR / 'swap_distribution.csv')

    state.MISFIT_CACHE_KEY = MISFIT_CACHE_KEY
