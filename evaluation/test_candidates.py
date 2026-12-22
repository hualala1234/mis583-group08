"""建立測試集候選。"""


def run(state):
    from collections import defaultdict
    from IPython.display import display
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import torch
    from tqdm.auto import tqdm

    CATEGORY_PATH = state.CATEGORY_PATH
    FINAL_TEST_DIR = state.FINAL_TEST_DIR
    FINAL_TEST_RUN_ID = state.FINAL_TEST_RUN_ID
    MAX_ITEMS_REPAIR = state.MAX_ITEMS_REPAIR
    N_CANDIDATES = state.N_CANDIDATES
    PROJECT_ROOT = state.PROJECT_ROOT
    REPAIR_SEED = state.REPAIR_SEED
    TEST_FEATURE_IDS_PATH = state.TEST_FEATURE_IDS_PATH
    build_repair_candidates = state.build_repair_candidates
    final_test_df = state.final_test_df
    final_test_pairs = state.final_test_pairs
    split_sets = state.split_sets
    test_feature_ids = state.test_feature_ids
    test_read_json = state.test_read_json
    test_save_json = state.test_save_json
    test_sha256 = state.test_sha256

    TEST_RUN_ID = FINAL_TEST_RUN_ID
    TEST_REPAIR_SPLIT = 'test'
    N_TEST_CANDIDATES = N_CANDIDATES
    MAX_TEST_REPAIR_ITEMS = MAX_ITEMS_REPAIR
    test_repair_df = final_test_df
    test_repair_pairs = final_test_pairs
    expected_single_swap_indices = set(final_test_pairs['swapped_idx'])
    test_repair_ids = set(map(str, split_sets['test']))
    catalog_path = CATEGORY_PATH.with_name('FLIP_disjoint_test.pkl')
    catalog = pd.read_pickle(catalog_path).astype(str)
    test_item_category = dict(zip(catalog.item_id, catalog.category_id))
    test_category_name = dict(zip(catalog.category_id, catalog.category_name))
    test_pools = defaultdict(list)
    for item in sorted(test_repair_ids):
        test_pools[test_item_category[item]].append(item)

    test_repair_sha = test_sha256
    test_repair_read_json = test_read_json
    test_repair_save_json = test_save_json
    test_candidate_config = dict(
        version='reconstructed_test_v1',
        split='test',
        seed=REPAIR_SEED,
        n_candidates=N_TEST_CANDIDATES,
        catalog_sha256=test_sha256(catalog_path),
        source_sha256={'feature_ids': test_sha256(TEST_FEATURE_IDS_PATH)},
        test_run_id=TEST_RUN_ID,
        numpy_version=np.__version__
    )


    # Test Candidate Pool Construction
    test_candidate_config = {
        **test_candidate_config,
        'eligibility_policy': 'exclude_queries_whose_original_item_already_exists_in_swapped_outfit'
    }
    TEST_CANDIDATE_RUN_ID = hashlib.sha256(json.dumps(
        test_candidate_config,
        sort_keys=True
    ).encode()).hexdigest()[:16]
    TEST_CANDIDATE_DIR = FINAL_TEST_DIR / 'repair' / TEST_CANDIDATE_RUN_ID
    TEST_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    candidate_path = TEST_CANDIDATE_DIR / 'test_candidates.pkl'
    manifest_path = TEST_CANDIDATE_DIR / 'manifest.json'
    if manifest_path.exists():
        saved_manifest = test_repair_read_json(manifest_path)
        assert saved_manifest['config'] == test_candidate_config
        assert test_repair_sha(candidate_path) == saved_manifest['candidate_sha256']
        test_repair_candidates = pd.read_pickle(candidate_path)
    else:
        rows = []
        for pair in tqdm(
            test_repair_pairs.itertuples(index=False),
            total=len(test_repair_pairs),
            desc='Building Test Repair Candidates'
        ):
            parent_idx = int(pair.parent_idx)
            swapped_idx = int(pair.swapped_idx)
            parent = test_repair_df.iloc[parent_idx]
            swapped = test_repair_df.iloc[swapped_idx]
            parent_sample_id = str(parent['sample_id'])
            query_id = str(swapped['sample_id'])
            assert str(swapped['parent_sample_id']) == parent_sample_id
            assert not bool(parent['altered'])
            assert bool(swapped['altered'])
            assert int(swapped['num_swaps']) == 1
            original_items = list(map(str, parent['outfit_items']))
            swapped_items = list(map(str, swapped['outfit_items']))
            pos = int(pair.padded_swap_idx)
            pad = int(swapped['PAD0_N'])
            assert len(original_items) == len(swapped_items) == MAX_TEST_REPAIR_ITEMS
            assert int(parent['PAD0_N']) == pad
            assert 0 <= pad <= pos < MAX_TEST_REPAIR_ITEMS
            assert all((item == '0' for item in original_items[:pad] + swapped_items[:pad]))
            assert all((item in test_repair_ids for item in original_items[pad:] + swapped_items[pad:]))
            changed = [i for i in range(MAX_TEST_REPAIR_ITEMS) if original_items[i] != swapped_items[i]]
            assert changed == [pos]
            assert np.flatnonzero(swapped['MID_target']).tolist() == [pos]
            original_item = original_items[pos]
            current_item = swapped_items[pos]
            category = test_item_category[current_item]
            assert test_item_category[original_item] == category
            if original_item in swapped_items:
                candidates = []
                available_decoys = None
                target_candidate_idx = -1
                rank_evaluable = False
                exclusion_reason = 'original_item_already_in_outfit'
            else:
                candidates, available_decoys = build_repair_candidates(
                    split="test",
                    catalog=(test_item_category, test_pools, test_repair_ids),
                    swapped_items=swapped_items,
                    padded_pos=pos,
                    query_id=query_id,
                    target_id=original_item
                )
                target_candidate_idx = candidates.index(original_item)
                rank_evaluable = len(candidates) >= 2
                exclusion_reason = '' if rank_evaluable else 'singleton_candidate_pool'
            rows.append({
                'split': TEST_REPAIR_SPLIT,
                'query_id': query_id,
                'parent_idx': parent_idx,
                'swapped_idx': swapped_idx,
                'parent_sample_id': parent_sample_id,
                'swapped_sample_id': query_id,
                'n_items': MAX_TEST_REPAIR_ITEMS - pad,
                'pad': pad,
                'swap_idx': pos - pad,
                'padded_swap_idx': pos,
                'original_item_id': original_item,
                'replacement_item_id': current_item,
                'category_id': category,
                'category_name': test_category_name[category],
                'query_items': swapped_items,
                'candidate_item_ids': candidates,
                'target_candidate_idx': target_candidate_idx,
                'n_candidates': len(candidates),
                'available_decoys': available_decoys,
                'rank_evaluable': rank_evaluable,
                'exclusion_reason': exclusion_reason
            })
        test_repair_candidates = pd.DataFrame(rows)

    assert len(test_repair_candidates) == 12735
    assert test_repair_candidates['query_id'].is_unique
    assert set(test_repair_candidates['swapped_idx']) == expected_single_swap_indices
    for row in tqdm(
        test_repair_candidates.itertuples(index=False),
        total=len(test_repair_candidates),
        desc='Verifying Test Candidates'
    ):
        candidates = row.candidate_item_ids
        assert len(candidates) == row.n_candidates
        if row.exclusion_reason == 'original_item_already_in_outfit':
            assert row.original_item_id in row.query_items
            assert not row.rank_evaluable
            assert row.n_candidates == 0
            assert row.target_candidate_idx == -1
            continue
        assert 1 <= row.n_candidates <= N_TEST_CANDIDATES
        assert row.n_candidates == min(N_TEST_CANDIDATES, int(row.available_decoys) + 1)
        assert len(candidates) == len(set(candidates))
        assert candidates.count(row.original_item_id) == 1
        assert candidates[row.target_candidate_idx] == row.original_item_id
        assert not set(candidates) & set(row.query_items)
        assert set(candidates) <= test_repair_ids
        assert set(candidates) <= test_feature_ids
        assert all((test_item_category[item] == row.category_id for item in candidates))
        assert row.rank_evaluable == (row.n_candidates >= 2)

    test_rankable_candidates = test_repair_candidates[test_repair_candidates['rank_evaluable']].copy()
    test_excluded_candidates = test_repair_candidates[~test_repair_candidates['rank_evaluable']].copy()
    assert len(test_rankable_candidates) + len(test_excluded_candidates) == len(test_repair_candidates)
    candidate_sizes = test_rankable_candidates['n_candidates'].to_numpy(dtype=int)
    assert len(candidate_sizes) > 0
    print('\n========== Exclusion Reasons ==========')
    display(test_excluded_candidates['exclusion_reason'].value_counts().to_frame('count'))
    print('\n========== Excluded Queries ==========')
    display(test_excluded_candidates[[
        'query_id',
        'original_item_id',
        'replacement_item_id',
        'category_name',
        'n_candidates',
        'exclusion_reason'
    ]])
    candidate_summary = {
        'queries': len(test_repair_candidates),
        'rank_evaluable_queries': len(test_rankable_candidates),
        'excluded_queries': len(test_excluded_candidates),
        'duplicate_original_queries': int(test_repair_candidates['exclusion_reason'].eq('original_item_already_in_outfit').sum()),
        'singleton_queries': int(test_repair_candidates['n_candidates'].eq(1).sum()),
        'full_pool_queries': int(test_repair_candidates['n_candidates'].eq(N_TEST_CANDIDATES).sum()),
        'short_pool_queries': int(test_repair_candidates['n_candidates'].between(1, N_TEST_CANDIDATES - 1).sum()),
        'total_candidates': int(test_repair_candidates['n_candidates'].sum()),
        'evaluated_candidates': int(candidate_sizes.sum()),
        'mean_candidates': float(candidate_sizes.mean()),
        'unique_categories': int(test_rankable_candidates['category_id'].nunique()),
        'ranking_coverage': len(test_rankable_candidates) / len(test_repair_candidates)
    }
    print('\n========== Test Candidate Statistics ==========')
    display(pd.Series(candidate_summary).to_frame('value'))
    print('\n========== Candidate Size Distribution ==========')
    display(test_repair_candidates['n_candidates'].value_counts().sort_index().to_frame('queries'))
    random_stats = {'n_evaluated': len(candidate_sizes)}
    for k in [1, 5, 10]:
        random_stats[f'random_R@{k}'] = float(np.mean(np.minimum(k, candidate_sizes) / candidate_sizes))

    random_stats['random_MRR'] = float(np.mean([np.sum(1 / np.arange(1, n + 1)) / n for n in candidate_sizes]))
    print('\n========== Random Ranking Baseline ==========')
    display(pd.Series(random_stats).to_frame('value').round(6))
    if not manifest_path.exists():
        temp_path = candidate_path.with_suffix('.pkl.tmp')
        test_repair_candidates.to_pickle(temp_path)
        temp_path.replace(candidate_path)
        test_repair_save_json(
            manifest_path,
            {
                'run_id': TEST_CANDIDATE_RUN_ID,
                'config': test_candidate_config,
                'candidate_sha256': test_repair_sha(candidate_path),
                'n_queries': len(test_repair_candidates),
                'n_rankable': len(test_rankable_candidates),
                'n_excluded': len(test_excluded_candidates)
            }
        )

    test_repair_candidates.to_csv(TEST_CANDIDATE_DIR / 'test_candidates.csv', index=False)
    test_excluded_candidates.to_csv(TEST_CANDIDATE_DIR / 'excluded_queries.csv', index=False)
    test_repair_save_json(TEST_CANDIDATE_DIR / 'statistics.json', {**candidate_summary, **random_stats})
    print('\n========== Completed ==========')
    print('Test Run ID:', TEST_RUN_ID)
    print('Candidate Run ID:', TEST_CANDIDATE_RUN_ID)
    print('Total queries:', len(test_repair_candidates))
    print('Rankable queries:', len(test_rankable_candidates))
    print('Excluded queries:', len(test_excluded_candidates))
    print('Ranking coverage:', f"{candidate_summary['ranking_coverage']:.4%}")
    print('Output:', TEST_CANDIDATE_DIR)
    TEST_RUN_ID = FINAL_TEST_RUN_ID
    FINAL_TEST_DIR = PROJECT_ROOT / 'results/final_test' / TEST_RUN_ID
    TEST_CANDIDATE_DIR = FINAL_TEST_DIR / 'repair' / TEST_CANDIDATE_RUN_ID
    assert torch.cuda.is_available(), '請使用 GPU Runtime'

    state.FINAL_TEST_DIR = FINAL_TEST_DIR
    state.TEST_CANDIDATE_DIR = TEST_CANDIDATE_DIR
    state.TEST_CANDIDATE_RUN_ID = TEST_CANDIDATE_RUN_ID
    state.TEST_RUN_ID = TEST_RUN_ID
