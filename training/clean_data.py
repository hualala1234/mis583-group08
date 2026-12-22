"""清理切分與洩漏資料。"""


def run(state):
    import config as cfg
    import json
    import numpy as np
    import os
    import pandas as pd
    import shutil
    from mis583_runtime import (
        CONFIG_DIR,
        DEVICE,
        MANIFEST_DIR,
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
    )
    from IPython.display import display
    from collections import Counter
    from huggingface_hub import HfApi, snapshot_download
    from itertools import combinations

    BASE = cfg.BASE

    # 下載原始資料
    HF_TOKEN = os.getenv('HF_TOKEN')
    HF_DATASET_ID = 'mvasil/polyvore-outfits'
    POLYVORE_DIR = RAW_DATA_DIR / 'polyvore_outfits'
    POLYVORE_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS = ['train', 'valid', 'test']
    required_files = [
        'categories.csv',
        'polyvore_item_metadata.json',
        *[f'disjoint/{s}.json' for s in SPLITS],
        *[f'disjoint/compatibility_{s}.txt' for s in SPLITS]
    ]
    revision_path = CONFIG_DIR / 'polyvore_revision.json'
    if revision_path.exists():
        with open(revision_path, encoding='utf-8') as f:
            DATASET_REVISION = json.load(f)['revision']
    else:
        DATASET_REVISION = HfApi().dataset_info(HF_DATASET_ID, token=HF_TOKEN).sha
        with open(revision_path, 'w', encoding='utf-8') as f:
            json.dump({'dataset': HF_DATASET_ID, 'revision': DATASET_REVISION}, f, indent=4)

    snapshot_download(
        repo_id=HF_DATASET_ID,
        repo_type='dataset',
        revision=DATASET_REVISION,
        token=HF_TOKEN,
        local_dir=str(POLYVORE_DIR),
        allow_patterns=required_files,
        max_workers=4
    )
    for filename in required_files:
        path = POLYVORE_DIR / filename
        assert path.is_file() and path.stat().st_size > 0, f'Missing or empty file: {filename}'
        print(f'[OK] {filename}: {path.stat().st_size / 1024 ** 2:.2f} MB')

    print('\nDataset revision:', DATASET_REVISION)
    print('Dataset directory:', POLYVORE_DIR)

    # 資料檢查與 Data Leakage Audit
    MAX_ITEMS = 19
    with open(POLYVORE_DIR / 'polyvore_item_metadata.json', encoding='utf-8') as f:
        item_metadata = json.load(f)

    metadata_ids = set(item_metadata.keys())
    outfits = {}
    split_item_ids = {}
    split_outfit_ids = {}
    statistics = []
    for split in SPLITS:
        with open(POLYVORE_DIR / 'disjoint' / f'{split}.json', encoding='utf-8') as f:
            outfits[split] = json.load(f)
        split_item_ids[split] = {str(item['item_id']) for outfit in outfits[split] for item in outfit['items']}
        split_outfit_ids[split] = {str(outfit['set_id']) for outfit in outfits[split]}
        lengths = [len(outfit['items']) for outfit in outfits[split]]
        label_counts = Counter()
        with open(POLYVORE_DIR / 'disjoint' / f'compatibility_{split}.txt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    label_counts[int(line.split()[0])] += 1
        statistics.append({
            'split': split,
            'outfits': len(outfits[split]),
            'unique_items': len(split_item_ids[split]),
            'min_items': min(lengths),
            'max_items': max(lengths),
            'mean_items': round(np.mean(lengths), 2),
            'over_19_items': sum((n > MAX_ITEMS for n in lengths)),
            'missing_metadata': len(split_item_ids[split] - metadata_ids),
            'compatible': label_counts[1],
            'incompatible': label_counts[0]
        })

    statistics_df = pd.DataFrame(statistics)
    print('========== Dataset Statistics ==========')
    display(statistics_df)
    overlap_statistics = []
    overlap_details = {}
    for split_a, split_b in combinations(SPLITS, 2):
        item_overlap = split_item_ids[split_a] & split_item_ids[split_b]
        outfit_overlap = split_outfit_ids[split_a] & split_outfit_ids[split_b]
        pair_name = f'{split_a}_vs_{split_b}'
        overlap_statistics.append({
            'split_pair': pair_name,
            'item_overlap': len(item_overlap),
            'outfit_overlap': len(outfit_overlap)
        })
        overlap_details[pair_name] = {'item_ids': sorted(item_overlap), 'outfit_ids': sorted(outfit_overlap)}

    overlap_df = pd.DataFrame(overlap_statistics)
    print('\n========== Data Leakage Audit ==========')
    display(overlap_df)
    statistics_df.to_csv(MANIFEST_DIR / 'raw_dataset_statistics.csv', index=False)
    overlap_df.to_csv(MANIFEST_DIR / 'raw_leakage_statistics.csv', index=False)
    with open(MANIFEST_DIR / 'raw_leakage_details.json', 'w', encoding='utf-8') as f:
        json.dump(overlap_details, f, indent=2)

    print('\nTotal metadata items:', len(metadata_ids))
    if overlap_df['item_overlap'].sum() != 0:
        print('[WARNING] Cross-split item overlap detected.')

    print('Audit results saved.')

    # 移除 Data Leakage
    CLEAN_POLYVORE_DIR = PROCESSED_DATA_DIR / 'polyvore_clean'
    CLEAN_SPLIT_DIR = CLEAN_POLYVORE_DIR / 'disjoint'
    CLEAN_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    forbidden_items = {
        'test': set(),
        'valid': split_item_ids['test'],
        'train': split_item_ids['valid'] | split_item_ids['test']
    }
    clean_outfits = {}
    clean_item_ids = {}
    clean_outfit_ids = {}
    removed_outfit_ids = {}
    clean_statistics = []
    for split in SPLITS:
        clean_outfits[split] = [outfit for outfit in outfits[split] if not any((str(item['item_id']) in forbidden_items[split] for item in outfit['items']))]
        clean_outfit_ids[split] = {str(outfit['set_id']) for outfit in clean_outfits[split]}
        clean_item_ids[split] = {str(item['item_id']) for outfit in clean_outfits[split] for item in outfit['items']}
        removed_outfit_ids[split] = sorted(split_outfit_ids[split] - clean_outfit_ids[split])
        clean_statistics.append({
            'split': split,
            'original_outfits': len(outfits[split]),
            'clean_outfits': len(clean_outfits[split]),
            'removed_outfits': len(removed_outfit_ids[split]),
            'original_items': len(split_item_ids[split]),
            'clean_items': len(clean_item_ids[split])
        })

    clean_statistics_df = pd.DataFrame(clean_statistics)
    print('========== Clean Dataset Statistics ==========')
    display(clean_statistics_df)
    clean_compatibility = {}
    compatibility_statistics = []
    for split in SPLITS:
        original_lookup = {str(outfit['set_id']): outfit['items'] for outfit in outfits[split]}
        assert len(original_lookup) == len(outfits[split])
        original_counts = Counter()
        clean_counts = Counter()
        retained_lines = []
        source_path = POLYVORE_DIR / 'disjoint' / f'compatibility_{split}.txt'
        with open(source_path, encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                label = int(parts[0])
                tokens = parts[1:]
                assert label in (0, 1)
                assert tokens
                original_counts[label] += 1
                referenced_outfits = []
                for token in tokens:
                    outfit_id, item_index = token.rsplit('_', 1)
                    item_index = int(item_index)
                    assert outfit_id in original_lookup, f'Unknown outfit: {token}'
                    items = original_lookup[outfit_id]
                    assert 1 <= item_index <= len(items), f'Invalid item index: {token}'
                    if 'index' in items[item_index - 1]:
                        assert int(items[item_index - 1]['index']) == item_index, f'Position mismatch: {token}'
                    referenced_outfits.append(outfit_id)
                if label == 1:
                    assert len(set(referenced_outfits)) == 1
                    assert len(tokens) == len(original_lookup[referenced_outfits[0]])
                if all((outfit_id in clean_outfit_ids[split] for outfit_id in referenced_outfits)):
                    retained_lines.append(line.strip())
                    clean_counts[label] += 1
        clean_compatibility[split] = retained_lines
        compatibility_statistics.append({
            'split': split,
            'original_positive': original_counts[1],
            'clean_positive': clean_counts[1],
            'original_negative': original_counts[0],
            'clean_negative': clean_counts[0],
            'removed_samples': sum(original_counts.values()) - sum(clean_counts.values())
        })

    compatibility_statistics_df = pd.DataFrame(compatibility_statistics)
    print('\n========== Compatibility Statistics ==========')
    display(compatibility_statistics_df)
    clean_overlap_statistics = []
    for split_a, split_b in combinations(SPLITS, 2):
        item_overlap = clean_item_ids[split_a] & clean_item_ids[split_b]
        outfit_overlap = clean_outfit_ids[split_a] & clean_outfit_ids[split_b]
        clean_overlap_statistics.append({
            'split_pair': f'{split_a}_vs_{split_b}',
            'item_overlap': len(item_overlap),
            'outfit_overlap': len(outfit_overlap)
        })
        assert not item_overlap, 'Item leakage detected.'
        assert not outfit_overlap, 'Outfit leakage detected.'

    assert len(clean_outfits['test']) == len(outfits['test'])
    clean_overlap_df = pd.DataFrame(clean_overlap_statistics)
    print('\n========== Clean Data Leakage Audit ==========')
    display(clean_overlap_df)

    def atomic_write(path, content):
        temp_path = path.with_suffix(path.suffix + '.tmp')
        temp_path.write_text(content, encoding='utf-8')
        temp_path.replace(path)

    for split in SPLITS:
        atomic_write(CLEAN_SPLIT_DIR / f'{split}.json', json.dumps(clean_outfits[split], ensure_ascii=False))
        atomic_write(CLEAN_SPLIT_DIR / f'compatibility_{split}.txt', '\n'.join(clean_compatibility[split]) + '\n')

    for filename in ['categories.csv', 'polyvore_item_metadata.json']:
        source = POLYVORE_DIR / filename
        destination = CLEAN_POLYVORE_DIR / filename
        if not destination.exists() or destination.stat().st_size != source.stat().st_size:
            temp_path = destination.with_suffix(destination.suffix + '.tmp')
            shutil.copy2(source, temp_path)
            temp_path.replace(destination)

    clean_statistics_df.to_csv(MANIFEST_DIR / 'clean_dataset_statistics.csv', index=False)
    compatibility_statistics_df.to_csv(MANIFEST_DIR / 'clean_compatibility_statistics.csv', index=False)
    clean_overlap_df.to_csv(MANIFEST_DIR / 'clean_leakage_statistics.csv', index=False)
    atomic_write(MANIFEST_DIR / 'removed_outfit_ids.json', json.dumps(removed_outfit_ids, indent=2))
    atomic_write(
        MANIFEST_DIR / 'clean_split_item_ids.json',
        json.dumps({split: sorted(ids) for split, ids in clean_item_ids.items()})
    )
    print('Clean dataset saved to:', CLEAN_POLYVORE_DIR)

    state.BASE = BASE
    state.DATASET_REVISION = DATASET_REVISION
    state.DEVICE = DEVICE
    state.HF_DATASET_ID = HF_DATASET_ID
    state.HF_TOKEN = HF_TOKEN
    state.atomic_write = atomic_write
