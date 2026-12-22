"""排序與替換候選。"""


def run(state):
    from PIL import Image
    from pathlib import Path
    import copy
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import time

    DEMO_INFERENCE_BATCH_SIZE = state.DEMO_INFERENCE_BATCH_SIZE
    DEMO_MID_THRESHOLD = state.DEMO_MID_THRESHOLD
    DEMO_RANKING_WEIGHTS = state.DEMO_RANKING_WEIGHTS
    DEMO_RUN_DIR = state.DEMO_RUN_DIR
    demo_catalog = state.demo_catalog
    demo_catalog_feature_lookup = state.demo_catalog_feature_lookup
    demo_catalog_features = state.demo_catalog_features
    demo_catalog_lookup = state.demo_catalog_lookup
    demo_catalog_tf_normalized = state.demo_catalog_tf_normalized
    demo_catalog_vf_normalized = state.demo_catalog_vf_normalized
    demo_category_indices = state.demo_category_indices
    demo_current_outfit = state.demo_current_outfit
    demo_diagnosis = state.demo_diagnosis
    demo_l2_normalize = state.demo_l2_normalize
    demo_predict_outfit_batch = state.demo_predict_outfit_batch
    display = state.display
    figure_numbers = state.figure_numbers
    get_demo_catalog_image = state.get_demo_catalog_image

    # Relation-Guided Outfit Repair
    assert demo_current_outfit['outfit_id'] == demo_diagnosis['outfit_id']
    assert DEMO_RANKING_WEIGHTS == {'compatibility': 1.0, 'mid': 1.0, 'relation': 1.0}

    def select_demo_repair_target(outfit, diagnosis, mode='suggested', manual_target_slot=None):
        assert mode in ['automatic', 'suggested', 'manual']
        assert outfit['outfit_id'] == diagnosis['outfit_id']
        records = outfit['records']
        if mode == 'automatic':
            target_index = diagnosis['target_index']
        elif mode == 'suggested':
            target_index = diagnosis['highest_risk_index']
        else:
            valid_slots = {record['slot']: i for i, record in enumerate(records)}
            assert manual_target_slot in valid_slots, f'Invalid slot: {manual_target_slot}'
            target_index = valid_slots[manual_target_slot]
        if target_index is None:
            return None
        target_record = records[target_index]
        target_mid = float(diagnosis['mid_scores'][target_index])
        return {
            'mode': mode,
            'target_index': target_index,
            'target_slot': target_record['slot'],
            'category_name': target_record['category_name'],
            'category_id': target_record['category_id'],
            'target_mid': target_mid,
            'threshold_flagged': bool(target_mid >= DEMO_MID_THRESHOLD),
            'target_record': target_record
        }

    def retrieve_demo_candidates(outfit, target, max_candidates=100):
        assert max_candidates is None or max_candidates > 0
        target_index = target['target_index']
        category_name = target['category_name']
        category_id = target['category_id']
        pool_indices = np.asarray(demo_category_indices.get(category_name, []), dtype=np.int64)
        if len(pool_indices) == 0:
            return pd.DataFrame()
        if target['target_record']['input_source'] == 'catalog':
            category_ids = pd.to_numeric(demo_catalog.iloc[pool_indices]['category_id'], errors='coerce').to_numpy()
            pool_indices = pool_indices[category_ids == category_id]
        existing_item_ids = {str(record['source_item_id']) for record in outfit['records'] if record['source_item_id'] is not None}
        pool_ids = demo_catalog.iloc[pool_indices]['item_id'].astype(str).to_numpy()
        eligible_mask = np.asarray([item_id not in existing_item_ids for item_id in pool_ids], dtype=bool)
        pool_indices = pool_indices[eligible_mask]
        if len(pool_indices) == 0:
            return pd.DataFrame()
        target_vf = outfit['visual_features'][target_index]
        target_tf = outfit['text_features'][target_index]
        target_vf = demo_l2_normalize(target_vf)
        target_tf = demo_l2_normalize(target_tf)
        visual_similarity = demo_catalog_vf_normalized[pool_indices] @ target_vf
        text_similarity = demo_catalog_tf_normalized[pool_indices] @ target_tf
        flip_similarity = (visual_similarity + text_similarity) / 2
        candidate_df = demo_catalog.iloc[pool_indices].copy().reset_index(drop=True)
        candidate_df['catalog_index'] = pool_indices
        candidate_df['visual_similarity'] = visual_similarity
        candidate_df['text_similarity'] = text_similarity
        candidate_df['flip_similarity'] = flip_similarity
        candidate_df = candidate_df.sort_values(
            ['flip_similarity', 'item_id'],
            ascending=[False, True],
            kind='stable'
        )
        if max_candidates is not None:
            candidate_df = candidate_df.head(max_candidates)
        candidate_df = candidate_df.reset_index(drop=True)
        candidate_df['retrieval_rank'] = np.arange(len(candidate_df)) + 1
        assert candidate_df['item_id'].is_unique
        assert candidate_df['category_name'].eq(category_name).all()
        assert set(candidate_df['item_id'].astype(str)).isdisjoint(existing_item_ids)
        return candidate_df

    def rank_demo_candidates(outfit, diagnosis, target, candidate_df):
        if candidate_df.empty:
            return (candidate_df.copy(), {})
        target_index = target['target_index']
        n_candidates = len(candidate_df)
        n_items = outfit['n_items']
        before_features = np.asarray(outfit['features'], dtype=np.float32)
        assert before_features.shape == (n_items, 1024)
        candidate_features = np.repeat(before_features[None, :, :], n_candidates, axis=0)
        catalog_indices = candidate_df['catalog_index'].to_numpy(dtype=np.int64)
        candidate_features[:, target_index, :] = demo_catalog_features[catalog_indices]
        unchanged_mask = np.ones(n_items, dtype=bool)
        unchanged_mask[target_index] = False
        assert np.array_equal(
            candidate_features[:, unchanged_mask, :],
            np.broadcast_to(before_features[None, unchanged_mask, :], (n_candidates, n_items - 1, 1024))
        )
        predictions = demo_predict_outfit_batch(candidate_features, batch_size=DEMO_INFERENCE_BATCH_SIZE)
        compatibility_before = float(diagnosis['compatibility'])
        compatibility_after = predictions['compatibility']
        delta_compat = compatibility_after - compatibility_before
        mid_before = float(diagnosis['mid_scores'][target_index])
        mid_after = predictions['mid_scores'][:, target_index]
        delta_mid = mid_before - mid_after
        before_relations = np.asarray(diagnosis['relation_matrix'], dtype=np.float32)
        after_relations = predictions['relations']
        relation_before = float(before_relations[target_index, unchanged_mask].mean())
        relation_after = after_relations[:, target_index, :][:, unchanged_mask].mean(axis=1)
        delta_relation = relation_after - relation_before
        pl_cmr_score = DEMO_RANKING_WEIGHTS['compatibility'] * delta_compat + DEMO_RANKING_WEIGHTS['mid'] * delta_mid + DEMO_RANKING_WEIGHTS['relation'] * delta_relation
        ranking_df = candidate_df.copy()
        ranking_df['compat_before'] = compatibility_before
        ranking_df['compat_after'] = compatibility_after
        ranking_df['delta_compat'] = delta_compat
        ranking_df['mid_before'] = mid_before
        ranking_df['mid_after'] = mid_after
        ranking_df['delta_mid'] = delta_mid
        ranking_df['relation_before'] = relation_before
        ranking_df['relation_after'] = relation_after
        ranking_df['delta_relation'] = delta_relation
        ranking_df['PL-CM'] = delta_compat + delta_mid
        ranking_df['PL-R'] = delta_relation
        ranking_df['PL-CMR'] = pl_cmr_score
        ranking_df['positive_gain'] = ranking_df['PL-CMR'] > 1e-06
        ranking_df['all_components_improved'] = (ranking_df['delta_compat'] > 1e-06) & (ranking_df['delta_mid'] > 1e-06) & (ranking_df['delta_relation'] > 1e-06)
        ranking_df['target_flagged_after'] = ranking_df['mid_after'] >= DEMO_MID_THRESHOLD
        assert np.isfinite(ranking_df[['delta_compat', 'delta_mid', 'delta_relation', 'PL-CMR']].to_numpy()).all()
        candidate_outputs = {}
        for i, row in candidate_df.iterrows():
            item_id = str(row['item_id'])
            candidate_outputs[item_id] = {
                'compatibility': float(compatibility_after[i]),
                'mid_scores': predictions['mid_scores'][i].tolist(),
                'relation_matrix': after_relations[i].tolist()
            }
        ranking_df = ranking_df.sort_values(
            ['PL-CMR', 'item_id'],
            ascending=[False, True],
            kind='stable'
        ).reset_index(drop=True)
        ranking_df['rank'] = np.arange(len(ranking_df)) + 1
        return (ranking_df, candidate_outputs)

    def repair_demo_outfit(
        outfit,
        diagnosis,
        mode='suggested',
        manual_target_slot=None,
        max_candidates=100,
        top_k=5
    ):
        start = time.perf_counter()
        target = select_demo_repair_target(
            outfit=outfit,
            diagnosis=diagnosis,
            mode=mode,
            manual_target_slot=manual_target_slot
        )
        if target is None:
            return {
                'status': 'no_target',
                'target': None,
                'ranking_df': pd.DataFrame(),
                'top_candidates': pd.DataFrame(),
                'candidate_outputs': {}
            }
        candidate_df = retrieve_demo_candidates(outfit=outfit, target=target, max_candidates=max_candidates)
        if candidate_df.empty:
            return {
                'status': 'no_candidates',
                'target': target,
                'ranking_df': pd.DataFrame(),
                'top_candidates': pd.DataFrame(),
                'candidate_outputs': {}
            }
        ranking_df, candidate_outputs = rank_demo_candidates(
            outfit=outfit,
            diagnosis=diagnosis,
            target=target,
            candidate_df=candidate_df
        )
        positive_candidates = ranking_df[ranking_df['positive_gain']]
        status = 'positive_composite_gain' if not positive_candidates.empty else 'no_positive_gain'
        return {
            'status': status,
            'outfit_id': outfit['outfit_id'],
            'target': target,
            'ranking_df': ranking_df,
            'top_candidates': ranking_df.head(top_k),
            'candidate_outputs': candidate_outputs,
            'n_candidates': len(ranking_df),
            'n_positive_candidates': len(positive_candidates),
            'elapsed_seconds': time.perf_counter() - start
        }

    REPAIR_MODE = 'suggested'
    MANUAL_TARGET_SLOT = 'S4'
    MAX_RETRIEVAL_CANDIDATES = 100
    TOP_K = 5
    demo_selected_candidate = None
    demo_repaired_outfit = None
    demo_relation_changes_df = pd.DataFrame()
    demo_repair_result = repair_demo_outfit(
        outfit=demo_current_outfit,
        diagnosis=demo_diagnosis,
        mode=REPAIR_MODE,
        manual_target_slot=MANUAL_TARGET_SLOT,
        max_candidates=MAX_RETRIEVAL_CANDIDATES,
        top_k=TOP_K
    )
    demo_ranking_df = demo_repair_result['ranking_df']
    demo_top_candidates = demo_repair_result['top_candidates']
    print('\n========== Repair Configuration ==========')
    print('Mode:', REPAIR_MODE)
    print('Status:', demo_repair_result['status'])
    if demo_repair_result['target'] is not None:
        demo_repair_target = demo_repair_result['target']
        target_index = demo_repair_target['target_index']
        print('\n========== Repair Target ==========')
        display(pd.DataFrame([{
            'slot': demo_repair_target['target_slot'],
            'category': demo_repair_target['category_name'],
            'MID': demo_repair_target['target_mid'],
            'threshold_flagged': demo_repair_target['threshold_flagged'],
            'selection_mode': REPAIR_MODE
        }]).round(4))
        if not demo_repair_target['threshold_flagged']:
            print('此單品未超過 MID 門檻，本次屬於探索性穿搭改善建議。')
        with Image.open(demo_repair_target['target_record']['image_path']) as image:
            image = image.copy()
            image.thumbnail((250, 250))
            display(image)

    if demo_ranking_df.empty:
        print('\n沒有可進行排序的候選商品。')
        return False
    else:
        print('\n========== Candidate Ranking ==========')
        print('Evaluated candidates:', demo_repair_result['n_candidates'])
        print('Positive-gain candidates:', demo_repair_result['n_positive_candidates'])
        print('Elapsed seconds:', round(demo_repair_result['elapsed_seconds'], 3))
        display(demo_top_candidates[[
            'rank',
            'item_id',
            'category_name',
            'flip_similarity',
            'compat_after',
            'mid_after',
            'relation_after',
            'delta_compat',
            'delta_mid',
            'delta_relation',
            'PL-CMR',
            'positive_gain',
            'all_components_improved'
        ]].round(4))
        n_top = len(demo_top_candidates)
        fig, axes = plt.subplots(1, n_top, figsize=(n_top * 3.2, 4.2), squeeze=False)
        for ax, row in zip(axes.flat, demo_top_candidates.itertuples(index=False)):
            candidate_id = str(row.item_id)
            image_path = get_demo_catalog_image(candidate_id)
            with Image.open(image_path) as image:
                ax.imshow(image)
            score = float(demo_ranking_df.loc[
                demo_ranking_df['item_id'].astype(str).eq(candidate_id),
                'PL-CMR'
            ].iloc[0])
            ax.set_title(f'Rank {row.rank}\nPL-CMR: {score:+.3f}', fontsize=12)
            ax.axis('off')
        fig.suptitle('Top-K Outfit Repair Candidates', fontsize=16, fontweight='bold')
        plt.tight_layout()
        fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
        plt.close(fig)
        demo_selected_candidate = demo_ranking_df.iloc[0].to_dict()
        selected_candidate_id = str(demo_selected_candidate['item_id'])
        selected_output = demo_repair_result['candidate_outputs'][selected_candidate_id]
        selected_metadata = demo_catalog_lookup[selected_candidate_id]
        demo_repaired_outfit = copy.deepcopy(demo_current_outfit)
        demo_repaired_outfit['outfit_id'] = demo_current_outfit['outfit_id'] + f'_repair_{selected_candidate_id}'
        demo_repaired_outfit['records'][target_index].update({
            'item_id': selected_candidate_id,
            'source_item_id': selected_candidate_id,
            'input_source': 'recommended_catalog',
            'category_name': selected_metadata['category_name'],
            'category_id': int(selected_metadata['category_id']),
            'description': selected_metadata['text'],
            'processed_text': selected_metadata['text'],
            'image_path': str(get_demo_catalog_image(selected_candidate_id))
        })
        replacement_feature = demo_catalog_feature_lookup[selected_candidate_id]
        demo_repaired_outfit['features'][target_index] = replacement_feature
        demo_repaired_outfit['visual_features'][target_index] = replacement_feature[:512]
        demo_repaired_outfit['text_features'][target_index] = replacement_feature[512:]
        print('\n========== Before and After Outfits ==========')
        n_items = demo_current_outfit['n_items']
        fig, axes = plt.subplots(2, n_items, figsize=(max(8, n_items * 3), 6.5), squeeze=False)
        for row_idx, outfit in enumerate([demo_current_outfit, demo_repaired_outfit]):
            for i, record in enumerate(outfit['records']):
                ax = axes[row_idx, i]
                with Image.open(record['image_path']) as image:
                    ax.imshow(image)
                ax.set_title(record['slot'] + ' - ' + record['category_name'], fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(i == target_index)
                    spine.set_color('#C94E4E' if row_idx == 0 else '#009E73')
                    spine.set_linewidth(2.5)
        axes[0, 0].set_ylabel('Before', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('After', fontsize=14, fontweight='bold')
        fig.suptitle('Relation-Guided Outfit Repair', fontsize=17, fontweight='bold')
        plt.tight_layout()
        fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
        plt.close(fig)
        print('\n========== Before-After Comparison ==========')
        demo_comparison_df = pd.DataFrame([
            {
                'metric': 'Compatibility',
                'before': demo_selected_candidate['compat_before'],
                'after': demo_selected_candidate['compat_after'],
                'improvement': demo_selected_candidate['delta_compat']
            },
            {
                'metric': 'Target MID',
                'before': demo_selected_candidate['mid_before'],
                'after': demo_selected_candidate['mid_after'],
                'improvement': demo_selected_candidate['delta_mid']
            },
            {
                'metric': 'Target Mean Relation',
                'before': demo_selected_candidate['relation_before'],
                'after': demo_selected_candidate['relation_after'],
                'improvement': demo_selected_candidate['delta_relation']
            }
        ])
        display(demo_comparison_df.round(4))
        print('PL-CMR score:', round(demo_selected_candidate['PL-CMR'], 4))
        if demo_selected_candidate['PL-CMR'] <= 1e-06:
            print('目前沒有候選商品取得正向綜合改善分數。建議保留原穿搭。')
        elif demo_selected_candidate['all_components_improved']:
            print('候選單品在三項模型指標上皆呈現正向改善。')
        else:
            print('候選單品具有正向綜合改善分數，但部分指標可能未改善。')
        before_relations = np.asarray(demo_diagnosis['relation_matrix'])
        after_relations = np.asarray(selected_output['relation_matrix'])
        relation_changes = []
        for j, record in enumerate(demo_current_outfit['records']):
            if j == target_index:
                continue
            before = float(before_relations[target_index, j])
            after = float(after_relations[target_index, j])
            gain = after - before
            if gain > 1e-06:
                direction = 'stronger'
            elif gain < -1e-06:
                direction = 'weaker'
            else:
                direction = 'similar'
            relation_changes.append({
                'target_slot': demo_repair_target['target_slot'],
                'partner_slot': record['slot'],
                'partner_category': record['category_name'],
                'relation_before': before,
                'relation_after': after,
                'relation_gain': gain,
                'model_direction': direction
            })
        demo_relation_changes_df = pd.DataFrame(relation_changes).sort_values('relation_gain', ascending=False).reset_index(drop=True)
        print('\n========== Target Relation Changes ==========')
        display(demo_relation_changes_df.round(4))
        plot_df = demo_relation_changes_df.copy()
        labels = [f'{row.partner_slot}\n{row.partner_category}' for row in plot_df.itertuples(index=False)]
        x = np.arange(len(plot_df))
        fig, ax = plt.subplots(figsize=(max(7, len(plot_df) * 2), 4.5))
        width = 0.35
        ax.bar(x - width / 2, plot_df['relation_before'], width, label='Before', color='#4678B5')
        ax.bar(x + width / 2, plot_df['relation_after'], width, label='After', color='#009E73')
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Relation Score')
        ax.set_title('Target Item Relation Changes')
        ax.legend()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
        plt.close(fig)
        DEMO_REPAIR_DIR = Path(demo_current_outfit['outfit_dir']) / 'repair' / f"{REPAIR_MODE}_{demo_repair_target['target_slot']}"
        DEMO_REPAIR_DIR.mkdir(parents=True, exist_ok=True)
        demo_ranking_df.to_csv(DEMO_REPAIR_DIR / 'candidate_ranking.csv', index=False)
        demo_top_candidates.to_csv(DEMO_REPAIR_DIR / 'top_candidates.csv', index=False)
        demo_comparison_df.to_csv(DEMO_REPAIR_DIR / 'before_after_comparison.csv', index=False)
        demo_relation_changes_df.to_csv(DEMO_REPAIR_DIR / 'target_relation_changes.csv', index=False)
        repair_evidence = {
            'outfit_id': demo_current_outfit['outfit_id'],
            'method': 'PL-CMR',
            'selection_mode': REPAIR_MODE,
            'target': demo_repair_target,
            'candidate_item_id': selected_candidate_id,
            'original_diagnosis': demo_diagnosis,
            'after_predictions': selected_output,
            'ranking_score': float(demo_selected_candidate['PL-CMR']),
            'positive_gain': bool(demo_selected_candidate['positive_gain']),
            'relation_changes': demo_relation_changes_df.to_dict(orient='records'),
            'before_items': demo_current_outfit['records'],
            'after_items': demo_repaired_outfit['records']
        }
        (DEMO_REPAIR_DIR / 'repair_evidence.json').write_text(
            json.dumps(repair_evidence, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print('\n========== Repair Summary ==========')
        print('Method: PL-CMR')
        print('Mode:', REPAIR_MODE)
        print('Target:', demo_repair_target['target_slot'])
        print('Candidate item:', selected_candidate_id)
        print('Positive-gain candidates:', demo_repair_result['n_positive_candidates'])
        print('Output:', DEMO_REPAIR_DIR)

    state.DEMO_REPAIR_DIR = DEMO_REPAIR_DIR
    state.demo_relation_changes_df = demo_relation_changes_df
    state.demo_repair_result = demo_repair_result
    state.demo_repaired_outfit = demo_repaired_outfit
    state.demo_selected_candidate = demo_selected_candidate
