"""把每個單件替換樣本和原穿搭放在同一個 batch，讓模型能比較替換前後的關係。"""
import json
import numpy as np
import pandas as pd


def build_pairs(frame):
    frame = frame.reset_index(drop=True)
    assert frame.sample_id.is_unique
    positions = dict(zip(frame.sample_id, frame.index))
    children = {}
    records = []
    for row in frame[frame.altered.astype(bool) & frame.num_swaps.eq(1)].itertuples():
        parent = positions[row.parent_sample_id]
        before = frame.at[parent, 'outfit_items']
        after = row.outfit_items
        pos, = np.flatnonzero(np.asarray(before) != np.asarray(after)).tolist()
        pad = int(row.PAD0_N)
        assert pos >= pad and np.flatnonzero(row.MID_target).tolist() == [pos]
        children.setdefault(parent, []).append(row.Index)
        records.append(dict(parent_idx=parent, swapped_idx=row.Index,
                            parent_sample_id=row.parent_sample_id, swapped_sample_id=row.sample_id,
                            pad=pad, n_items=len(after)-pad, padded_swap_idx=pos, swap_idx=pos-pad,
                            original_item_id=before[pos], replacement_item_id=after[pos]))
    paired = {r['swapped_idx'] for r in records}
    groups = [[i, *children.get(i, [])] for i in frame.index if i not in paired]
    assert sorted(i for group in groups for i in group) == list(frame.index)
    return pd.DataFrame(records), groups


def save_pairs(directory, misfits, misfit_key, feature_key, sha256):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(misfit_cache_key=misfit_key, feature_cache_key=feature_key,
                    data_sha256={}, pair_index_sha256={})
    for split, count in [('train', 9233), ('valid', 2366)]:
        source = misfits / f'disjoint_gen2_19_{split}.pkl'
        pairs, groups = build_pairs(pd.read_pickle(source))
        assert len(pairs) == count
        path = directory / f'{split}_pairs.pkl'
        pairs.to_pickle(path)
        (directory / f'{split}_groups.json').write_text(json.dumps(groups))
        manifest['data_sha256'][split] = sha256(source)
        manifest['pair_index_sha256'][split] = sha256(path)
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2))
