"""下載圖片與整理快取。"""


def run(state):
    import hashlib
    import io
    import json
    import pandas as pd
    import pyarrow.parquet as pq
    import shutil
    import tarfile
    from mis583_runtime import (
        CACHE_DIR,
        CONFIG_DIR,
        Image,
        LOCAL_DATA_DIR,
        MANIFEST_DIR,
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
    )
    from IPython.display import display
    from collections import Counter
    from huggingface_hub import hf_hub_download
    from pathlib import Path
    from tqdm.auto import tqdm

    DATASET_REVISION = state.DATASET_REVISION
    HF_DATASET_ID = state.HF_DATASET_ID
    HF_TOKEN = state.HF_TOKEN

    atomic_write = state.atomic_write

    # 下載商品圖片資料
    PARQUET_DIR = RAW_DATA_DIR / 'parquet'
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    parquet_files = {
        'train': 'data/disjoint/train.parquet',
        'valid': 'data/disjoint/validation.parquet',
        'test': 'data/disjoint/test.parquet'
    }
    parquet_paths = {}
    for split, filename in parquet_files.items():
        print(f'\n========== {split.upper()} ==========')
        path = hf_hub_download(
            repo_id=HF_DATASET_ID,
            repo_type='dataset',
            filename=filename,
            revision=DATASET_REVISION,
            token=HF_TOKEN,
            local_dir=str(PARQUET_DIR)
        )
        parquet_paths[split] = Path(path)
        parquet_file = pq.ParquetFile(path)
        print('File:', path)
        print('Size:', round(Path(path).stat().st_size / 1024 ** 2, 2), 'MB')
        print('Rows:', parquet_file.metadata.num_rows)
        print('Row groups:', parquet_file.num_row_groups)
        print('Columns:', parquet_file.schema_arrow.names)

    print('\n========== Parquet Schema ==========')
    print(pq.ParquetFile(parquet_paths['train']).schema_arrow)
    print('\nAll Parquet files are ready.')

    # 圖片擷取與快取
    with open(MANIFEST_DIR / 'clean_split_item_ids.json') as f:
        clean_item_ids = {split: set(ids) for split, ids in json.load(f).items()}

    with open(CONFIG_DIR / 'polyvore_revision.json') as f:
        DATASET_REVISION = json.load(f)['revision']

    SPLITS = ['train', 'valid', 'test']
    BATCH_SIZE = 2000
    parquet_paths = {
        split: RAW_DATA_DIR / 'parquet' / 'data' / 'disjoint' / filename for split,
        filename in {'train': 'train.parquet', 'valid': 'validation.parquet', 'test': 'test.parquet'}.items()
    }
    cache_config = {
        'revision': DATASET_REVISION,
        'batch_size': BATCH_SIZE,
        'format': 'rgb_jpeg_v1',
        'item_ids': {s: sorted(clean_item_ids[s]) for s in SPLITS}
    }
    IMAGE_CACHE_KEY = CACHE_KEY = hashlib.sha256(json.dumps(cache_config, sort_keys=True).encode()).hexdigest()[:16]
    IMAGE_CACHE_DIR = CACHE_DIR / 'image_shards' / CACHE_KEY
    LOCAL_POLYVORE_DIR = LOCAL_DATA_DIR / f'polyvore_clean_{CACHE_KEY}'
    IMAGE_DIR = LOCAL_POLYVORE_DIR / 'images'
    RESTORE_DIR = LOCAL_POLYVORE_DIR / '.restored'
    for directory in [IMAGE_CACHE_DIR, IMAGE_DIR, RESTORE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    VICTOR_DATA_PATH = str(LOCAL_POLYVORE_DIR) + '/'
    for split in SPLITS:
        print(f'\n========== {split.upper()} ==========')
        split_cache = IMAGE_CACHE_DIR / split
        split_cache.mkdir(exist_ok=True)
        done_path = split_cache / 'complete.json'
        completed = False
        if done_path.exists():
            shard_records = json.loads(done_path.read_text())
            completed = all(((split_cache / record['name']).is_file() and (split_cache / record['name']).stat().st_size == record['size'] for record in shard_records))
        if completed:
            print('[SKIP] 圖片快取已完成')
            continue
        parquet = pq.ParquetFile(parquet_paths[split])
        shard_records = []
        batches = parquet.iter_batches(batch_size=BATCH_SIZE, columns=['item_id', 'image'])
        for batch_idx, batch in enumerate(tqdm(batches, desc=f'Convert {split}')):
            tar_path = split_cache / f'batch_{batch_idx:05d}.tar'
            if not tar_path.exists():
                temp_path = tar_path.with_suffix('.tar.tmp')
                with tarfile.open(temp_path, 'w') as tar:
                    for row in batch.to_pylist():
                        item_id = str(row['item_id'])
                        if item_id not in clean_item_ids[split]:
                            continue
                        assert item_id.isascii() and item_id.isdigit()
                        image_bytes = row['image']['bytes']
                        if not image_bytes:
                            raise ValueError(f'Missing image: {item_id}')
                        try:
                            with Image.open(io.BytesIO(image_bytes)) as img:
                                img.load()
                                if img.format != 'JPEG' or img.mode != 'RGB':
                                    buffer = io.BytesIO()
                                    img.convert('RGB').save(buffer, format='JPEG', quality=95)
                                    image_bytes = buffer.getvalue()
                        except Exception as e:
                            raise RuntimeError(f'Invalid image: {item_id}') from e
                        info = tarfile.TarInfo(f'{item_id}.jpg')
                        info.size = len(image_bytes)
                        info.mode = 420
                        tar.addfile(info, io.BytesIO(image_bytes))
                temp_path.replace(tar_path)
            shard_records.append({'name': tar_path.name, 'size': tar_path.stat().st_size})
        temp_done = done_path.with_suffix('.json.tmp')
        temp_done.write_text(json.dumps(shard_records, indent=2))
        temp_done.replace(done_path)
        print(f'[DONE] {split}: {len(shard_records)} shards')

    for split in SPLITS:
        split_cache = IMAGE_CACHE_DIR / split
        shard_records = json.loads((split_cache / 'complete.json').read_text())
        for record in tqdm(shard_records, desc=f'Restore {split}'):
            tar_path = split_cache / record['name']
            marker = RESTORE_DIR / f'{split}_{tar_path.stem}.done'
            if marker.exists():
                continue
            with tarfile.open(tar_path, 'r') as tar:
                tar.extractall(IMAGE_DIR, filter='data')
            marker.touch()

    available_image_ids = {path.stem for path in IMAGE_DIR.glob('*.jpg') if path.stat().st_size > 0}
    image_statistics = []
    for split in SPLITS:
        expected = clean_item_ids[split]
        available = expected & available_image_ids
        missing = expected - available_image_ids
        image_statistics.append({
            'split': split,
            'expected_images': len(expected),
            'available_images': len(available),
            'missing_images': len(missing)
        })
        if missing:
            print(f'[WARNING] {split} missing:', sorted(missing)[:10])

    image_statistics_df = pd.DataFrame(image_statistics)
    display(image_statistics_df)
    image_statistics_df.to_csv(MANIFEST_DIR / 'image_statistics.csv', index=False)
    assert image_statistics_df['missing_images'].sum() == 0, 'Missing images detected.'
    assert available_image_ids == set().union(*clean_item_ids.values()), 'Unexpected images detected.'
    print('Total images:', len(available_image_ids))
    print('Image directory:', IMAGE_DIR)
    print('VICTOR data path:', VICTOR_DATA_PATH)

    # 恢復未洩漏的原始負樣本
    POLYVORE_DIR = RAW_DATA_DIR / 'polyvore_outfits'
    CLEAN_POLYVORE_DIR = PROCESSED_DATA_DIR / 'polyvore_clean'
    RECOVERED_DIR = MANIFEST_DIR / 'recovered_compatibility'
    RECOVERED_DIR.mkdir(parents=True, exist_ok=True)
    recovery_statistics = []

    def read_json(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    for split in SPLITS:
        raw_outfits = read_json(POLYVORE_DIR / 'disjoint' / f'{split}.json')
        cleaned = read_json(CLEAN_POLYVORE_DIR / 'disjoint' / f'{split}.json')
        raw_lookup = {str(o['set_id']): o['items'] for o in raw_outfits}
        clean_lookup = {str(o['set_id']): o['items'] for o in cleaned}
        item_to_token = {}
        for outfit_id, items in clean_lookup.items():
            for idx, item in enumerate(items, start=1):
                item_id = str(item['item_id'])
                item_to_token.setdefault(item_id, f'{outfit_id}_{idx}')

        def resolve_token(token, lookup):
            outfit_id, idx = token.rsplit('_', 1)
            return str(lookup[outfit_id][int(idx) - 1]['item_id'])
        strict_path = CLEAN_POLYVORE_DIR / 'disjoint' / f'compatibility_{split}.txt'
        strict_lines = [line.strip() for line in strict_path.read_text().splitlines() if line.strip()]
        strict_counts = Counter((int(line.split()[0]) for line in strict_lines))
        raw_path = POLYVORE_DIR / 'disjoint' / f'compatibility_{split}.txt'
        recovered_lines = []
        recovered_counts = Counter()
        remapped_negatives = 0
        for line in raw_path.read_text().splitlines():
            if not line.strip():
                continue
            label, *tokens = line.split()
            label = int(label)
            source_outfit_ids = [token.rsplit('_', 1)[0] for token in tokens]
            if label == 1:
                if all((oid in clean_lookup for oid in source_outfit_ids)):
                    recovered_lines.append(line.strip())
                    recovered_counts[1] += 1
                continue
            assert label == 0
            item_ids = [resolve_token(token, raw_lookup) for token in tokens]
            if not all((item_id in item_to_token for item_id in item_ids)):
                continue
            new_tokens = [
                token if oid in clean_lookup else item_to_token[item_id] for token,
                oid,
                item_id in zip(tokens, source_outfit_ids, item_ids)
            ]
            assert [resolve_token(token, clean_lookup) for token in new_tokens] == item_ids
            if new_tokens != tokens:
                remapped_negatives += 1
            recovered_lines.append('0 ' + ' '.join(new_tokens))
            recovered_counts[0] += 1

        def sample_signature(line):
            label, *tokens = line.split()
            item_ids = tuple((resolve_token(token, clean_lookup) for token in tokens))
            return (int(label), item_ids)
        strict_counter = Counter((sample_signature(line) for line in strict_lines))
        recovered_counter = Counter((sample_signature(line) for line in recovered_lines))
        missing_samples = strict_counter - recovered_counter
        print(f'[{split}] Missing original samples:', sum(missing_samples.values()))
        assert not missing_samples, f'{split}: Original samples missing. Examples: {list(missing_samples.items())[:3]}'
        assert recovered_counts[1] == strict_counts[1]
        atomic_write(RECOVERED_DIR / f'compatibility_{split}.txt', '\n'.join(recovered_lines) + '\n')
        recovery_statistics.append({
            'split': split,
            'positive': recovered_counts[1],
            'previous_negative': strict_counts[0],
            'recovered_negative': recovered_counts[0],
            'additional_negative': recovered_counts[0] - strict_counts[0],
            'remapped_negative': remapped_negatives
        })

    recovery_df = pd.DataFrame(recovery_statistics)
    display(recovery_df)
    recovery_df.to_csv(MANIFEST_DIR / 'compatibility_recovery_statistics.csv', index=False)
    local_split_dir = LOCAL_POLYVORE_DIR / 'disjoint'
    local_split_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        shutil.copy2(CLEAN_POLYVORE_DIR / 'disjoint' / f'{split}.json', local_split_dir / f'{split}.json')
        shutil.copy2(RECOVERED_DIR / f'compatibility_{split}.txt', local_split_dir / f'compatibility_{split}.txt')

    for filename in ['categories.csv', 'polyvore_item_metadata.json']:
        shutil.copy2(CLEAN_POLYVORE_DIR / filename, LOCAL_POLYVORE_DIR / filename)

    (LOCAL_POLYVORE_DIR / 'misfits').mkdir(exist_ok=True)
    VICTOR_DATA_PATH = str(LOCAL_POLYVORE_DIR) + '/'
    print('VICTOR data path:', VICTOR_DATA_PATH)

    state.DATASET_REVISION = DATASET_REVISION
    state.IMAGE_CACHE_KEY = IMAGE_CACHE_KEY
    state.LOCAL_POLYVORE_DIR = LOCAL_POLYVORE_DIR
    state.SPLITS = SPLITS
    state.VICTOR_DATA_PATH = VICTOR_DATA_PATH
    state.clean_item_ids = clean_item_ids
    state.read_json = read_json
