"""診斷不協調單品。"""


def run(state):
    from PIL import Image
    from pathlib import Path
    from matplotlib.patches import Rectangle
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch

    DEMO_DEVICE = state.DEMO_DEVICE
    DEMO_MAX_ITEMS = state.DEMO_MAX_ITEMS
    DEMO_MID_THRESHOLD = state.DEMO_MID_THRESHOLD
    DEMO_RUN_DIR = state.DEMO_RUN_DIR
    PL_MODEL = state.PL_MODEL
    demo_current_outfit = state.demo_current_outfit
    demo_pl_model = state.demo_pl_model
    display = state.display
    display_demo_outfit = state.display_demo_outfit
    figure_numbers = state.figure_numbers

    # Outfit Diagnosis
    DEMO_INFERENCE_BATCH_SIZE = 32

    def demo_encode_padded_outfits(features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 2:
            features = features[None, ...]
        assert features.ndim == 3
        batch_size, n_items, feature_dim = features.shape
        assert feature_dim == 1024
        assert 2 <= n_items <= DEMO_MAX_ITEMS
        assert np.isfinite(features).all()
        n_padding = DEMO_MAX_ITEMS - n_items
        padded_features = np.zeros((batch_size, DEMO_MAX_ITEMS, feature_dim), dtype=np.float32)
        padded_features[:, n_padding:, :] = features
        pads = np.full(batch_size, n_padding, dtype=np.int64)
        assert np.array_equal(padded_features[:, n_padding:, :], features)
        return (padded_features, pads)


    @torch.inference_mode()
    def demo_predict_outfit_batch(features, batch_size=DEMO_INFERENCE_BATCH_SIZE):
        padded_features, pads = demo_encode_padded_outfits(features)
        n_samples = len(padded_features)
        n_padding = int(pads[0])
        n_items = DEMO_MAX_ITEMS - n_padding
        demo_pl_model.eval()
        compatibility_list = []
        mid_list = []
        relation_list = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            x = torch.as_tensor(padded_features[start:end], dtype=torch.float32, device=DEMO_DEVICE)
            pad = torch.as_tensor(pads[start:end], dtype=torch.long, device=DEMO_DEVICE)
            outputs = demo_pl_model(x, pad)
            valid_mask = outputs['valid_mask'].bool()
            expected_mask = torch.arange(DEMO_MAX_ITEMS, device=DEMO_DEVICE)[None, :] >= pad[:, None]
            assert torch.equal(valid_mask, expected_mask)
            compatibility = outputs['pred_reg'].reshape(-1)
            mid_scores = torch.sigmoid(outputs['pred_mid'])
            mid_scores = mid_scores[:, n_padding:]
            relations = outputs['relations'][:, n_padding:, n_padding:]
            assert mid_scores.shape == (end - start, n_items)
            assert relations.shape == (end - start, n_items, n_items)
            compatibility_list.append(compatibility.float().cpu().numpy())
            mid_list.append(mid_scores.float().cpu().numpy())
            relation_list.append(relations.float().cpu().numpy())
        compatibility = np.concatenate(compatibility_list, axis=0)
        mid_scores = np.concatenate(mid_list, axis=0)
        relations = np.concatenate(relation_list, axis=0)
        assert np.isfinite(compatibility).all()
        assert np.isfinite(mid_scores).all()
        assert np.isfinite(relations).all()
        assert ((mid_scores >= 0) & (mid_scores <= 1)).all()
        assert ((relations >= 0) & (relations <= 1)).all()
        assert np.allclose(relations, relations.transpose(0, 2, 1), atol=1e-06)
        assert np.allclose(np.diagonal(relations, axis1=1, axis2=2), 0.0, atol=1e-06)
        return {
            'compatibility': compatibility,
            'mid_scores': mid_scores,
            'relations': relations,
            'n_items': n_items,
            'n_padding': n_padding
        }

    def diagnose_demo_outfit(outfit):
        predictions = demo_predict_outfit_batch(outfit['features'])
        compatibility = float(predictions['compatibility'][0])
        mid_scores = predictions['mid_scores'][0]
        relations = predictions['relations'][0]
        n_items = outfit['n_items']
        n_padding = predictions['n_padding']
        records = outfit['records']
        assert len(records) == n_items
        flagged_indices = np.flatnonzero(mid_scores >= DEMO_MID_THRESHOLD).tolist()
        highest_risk_index = int(np.argmax(mid_scores))
        if flagged_indices:
            target_index = highest_risk_index
            diagnosis_status = 'repair_suggested'
        else:
            target_index = None
            diagnosis_status = 'no_item_flagged'
        mean_relations = relations.sum(axis=1) / max(n_items - 1, 1)
        item_results = []
        for i, record in enumerate(records):
            item_results.append({
                'item_index': i,
                'padded_index': n_padding + i,
                'slot': record['slot'],
                'item_id': record['item_id'],
                'source_item_id': record['source_item_id'],
                'category_name': record['category_name'],
                'description': record['description'],
                'mid_score': float(mid_scores[i]),
                'mean_relation': float(mean_relations[i]),
                'flagged': bool(mid_scores[i] >= DEMO_MID_THRESHOLD),
                'is_highest_risk': bool(i == highest_risk_index),
                'is_target': bool(i == target_index)
            })
        relation_results = []
        for i in range(n_items):
            for j in range(i + 1, n_items):
                relation_results.append({
                    'slot_i': records[i]['slot'],
                    'slot_j': records[j]['slot'],
                    'category_i': records[i]['category_name'],
                    'category_j': records[j]['category_name'],
                    'relation_score': float(relations[i, j])
                })
        target_relations = []
        if target_index is not None:
            for j in range(n_items):
                if j == target_index:
                    continue
                target_relations.append({
                    'target_slot': records[target_index]['slot'],
                    'partner_slot': records[j]['slot'],
                    'partner_category': records[j]['category_name'],
                    'relation_score': float(relations[target_index, j])
                })
            target_relations = sorted(target_relations, key=lambda row: row['relation_score'])
        return {
            'outfit_id': outfit['outfit_id'],
            'model': PL_MODEL,
            'compatibility': compatibility,
            'mid_threshold': DEMO_MID_THRESHOLD,
            'n_items': n_items,
            'n_padding': n_padding,
            'diagnosis_status': diagnosis_status,
            'n_flagged_items': len(flagged_indices),
            'flagged_indices': flagged_indices,
            'highest_risk_index': highest_risk_index,
            'target_index': target_index,
            'target_slot': records[target_index]['slot'] if target_index is not None else None,
            'target_padded_index': n_padding + target_index if target_index is not None else None,
            'mid_scores': mid_scores.tolist(),
            'relation_matrix': relations.tolist(),
            'item_results': item_results,
            'relation_results': relation_results,
            'target_relations': target_relations
        }

    demo_diagnosis = diagnose_demo_outfit(demo_current_outfit)
    demo_diagnosis_df = pd.DataFrame(demo_diagnosis['item_results'])
    demo_relation_df = pd.DataFrame(demo_diagnosis['relation_results'])
    demo_target_relation_df = pd.DataFrame(demo_diagnosis['target_relations'])
    demo_relation_matrix = np.asarray(demo_diagnosis['relation_matrix'], dtype=np.float32)
    DEMO_TARGET_INDEX = demo_diagnosis['target_index']
    demo_records = demo_current_outfit['records']
    print('\n========== Input Outfit ==========')
    display_demo_outfit(demo_current_outfit, title='Original Outfit')
    print('\n========== Outfit Compatibility ==========')
    display(pd.DataFrame([{
        'model': PL_MODEL,
        'compatibility_score': demo_diagnosis['compatibility'],
        'n_items': demo_diagnosis['n_items'],
        'n_padding': demo_diagnosis['n_padding'],
        'mid_threshold': demo_diagnosis['mid_threshold'],
        'flagged_items': demo_diagnosis['n_flagged_items']
    }]).round(4))
    print('\n========== Item-Level Diagnosis ==========')
    display(demo_diagnosis_df[[
        'slot',
        'category_name',
        'mid_score',
        'flagged',
        'mean_relation',
        'is_highest_risk',
        'is_target'
    ]].round(4))
    print('\n========== MID Risk Ranking ==========')
    display(demo_diagnosis_df[[
        'slot',
        'category_name',
        'mid_score',
        'flagged'
    ]].sort_values('mid_score', ascending=False).reset_index(drop=True).round(4))
    print('\n========== Selected Target Item ==========')
    if DEMO_TARGET_INDEX is not None:
        demo_target_record = demo_records[DEMO_TARGET_INDEX]
        print('Target:', demo_target_record['slot'])
        print('Category:', demo_target_record['category_name'])
        print('Description:', demo_target_record['description'])
        print('MID score:', round(demo_diagnosis['mid_scores'][DEMO_TARGET_INDEX], 4))
        print('Recommendation: 優先考慮調整此單品。')
        with Image.open(demo_target_record['image_path']) as image:
            image = image.copy()
            image.thumbnail((280, 280))
            display(image)
    else:
        demo_target_record = None
        print('沒有單品達到 MID 風險門檻。')
        print('目前不主動建議替換單品。')

    n_items = demo_diagnosis['n_items']
    labels = [f"{record['slot']}\n{record['category_name']}" for record in demo_records]
    mid_scores = np.asarray(demo_diagnosis['mid_scores'])
    colors = ['#C94E4E' if i == DEMO_TARGET_INDEX else '#E6B34A' if mid_scores[i] >= DEMO_MID_THRESHOLD else '#009E73' for i in range(n_items)]
    fig, ax = plt.subplots(figsize=(max(7, n_items * 1.25), 4.5))
    bars = ax.bar(labels, mid_scores, color=colors, width=0.6)
    ax.axhline(
        DEMO_MID_THRESHOLD,
        color='#666666',
        linestyle='--',
        linewidth=1.5,
        label=f'MID threshold = {DEMO_MID_THRESHOLD:.3f}'
    )
    for bar, score in zip(bars, mid_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f'{score:.3f}',
            ha='center',
            fontsize=10
        )

    ax.set_ylim(0, 1.1)
    ax.set_ylabel('MID Score')
    ax.set_title('Item-level Mismatching Risk', fontsize=15)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
    plt.close(fig)
    print('\n========== Pairwise Relation Matrix ==========')
    slot_labels = [record['slot'] for record in demo_records]
    demo_relation_matrix_df = pd.DataFrame(demo_relation_matrix, index=slot_labels, columns=slot_labels)
    display(demo_relation_matrix_df.round(4))
    plot_relations = demo_relation_matrix.copy()
    np.fill_diagonal(plot_relations, np.nan)
    masked_relations = np.ma.masked_invalid(plot_relations)
    cmap = plt.get_cmap('YlGn').copy()
    cmap.set_bad('#E6E6E6')
    fig, ax = plt.subplots(figsize=(max(6, n_items * 0.8), max(5, n_items * 0.8)))
    heatmap = ax.imshow(masked_relations, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(n_items), labels=labels)
    ax.set_yticks(np.arange(n_items), labels=labels)
    if n_items <= 10:
        for i in range(n_items):
            for j in range(n_items):
                if i == j:
                    ax.text(j, i, '—', ha='center', va='center', color='#777777')
                else:
                    score = plot_relations[i, j]
                    ax.text(
                        j,
                        i,
                        f'{score:.3f}',
                        ha='center',
                        va='center',
                        color='white' if score >= 0.7 else 'black',
                        fontsize=9
                    )

    if DEMO_TARGET_INDEX is not None:
        ax.add_patch(Rectangle(
            (-0.5, DEMO_TARGET_INDEX - 0.5),
            n_items,
            1,
            fill=False,
            edgecolor='#C94E4E',
            linewidth=2
        ))
        ax.add_patch(Rectangle(
            (DEMO_TARGET_INDEX - 0.5, -0.5),
            1,
            n_items,
            fill=False,
            edgecolor='#C94E4E',
            linewidth=2
        ))

    ax.set_title(f'{PL_MODEL} Pairwise Relation Scores', fontsize=15)
    plt.colorbar(heatmap, ax=ax, label='Learned Relation Score')
    plt.tight_layout()
    fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
    plt.close(fig)
    print('\n========== Target Item Relations ==========')
    if DEMO_TARGET_INDEX is not None:
        display(demo_target_relation_df.round(4))
    else:
        print('No target item selected.')

    DEMO_DIAGNOSIS_DIR = Path(demo_current_outfit['outfit_dir']) / 'diagnosis'
    DEMO_DIAGNOSIS_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_DIAGNOSIS_DIR / 'diagnosis.json').write_text(
        json.dumps(demo_diagnosis, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )
    demo_diagnosis_df.to_csv(DEMO_DIAGNOSIS_DIR / 'item_diagnosis.csv', index=False)
    demo_relation_df.to_csv(DEMO_DIAGNOSIS_DIR / 'pairwise_relations.csv', index=False)
    demo_relation_matrix_df.to_csv(DEMO_DIAGNOSIS_DIR / 'relation_matrix.csv')
    if not demo_target_relation_df.empty:
        demo_target_relation_df.to_csv(DEMO_DIAGNOSIS_DIR / 'target_relations.csv', index=False)

    print('\n========== Diagnosis Summary ==========')
    print('Outfit ID:', demo_current_outfit['outfit_id'])
    print(f'Model: {PL_MODEL}')
    print('Compatibility:', round(demo_diagnosis['compatibility'], 4))
    print('Flagged items:', demo_diagnosis['n_flagged_items'])
    print('Selected target:', demo_diagnosis['target_slot'])
    print('Diagnosis status:', demo_diagnosis['diagnosis_status'])
    print('\nOutput:', DEMO_DIAGNOSIS_DIR)
    if DEMO_TARGET_INDEX is None:
        print('[INFO] No automatic replacement recommended.')

    state.DEMO_INFERENCE_BATCH_SIZE = DEMO_INFERENCE_BATCH_SIZE
    state.demo_diagnosis = demo_diagnosis
    state.demo_predict_outfit_batch = demo_predict_outfit_batch
