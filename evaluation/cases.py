"""準備說明案例。"""


def run(state):
    from PIL import Image
    from PIL import ImageDraw
    from PIL import ImageOps
    from pathlib import Path
    import config as cfg
    from IPython.display import display
    import gc
    import hashlib
    import io
    import json
    import numpy as np
    import pandas as pd
    import tarfile
    import torch
    from tqdm.auto import tqdm

    DEVICE = state.DEVICE
    E2E_CONFIG = state.E2E_CONFIG
    E2E_RUN_ID = state.E2E_RUN_ID
    EXT_RUN_ID = state.EXT_RUN_ID
    PL_MODEL = state.PL_MODEL
    PL_PARAMS = state.PL_PARAMS
    PROJECT_ROOT = state.PROJECT_ROOT
    PhaseBModelV2 = state.PhaseBModelV2
    RANKING_DIR = state.RANKING_DIR
    RANKING_RUN_ID = state.RANKING_RUN_ID
    REPAIR_CANDIDATE_RUN_ID = state.REPAIR_CANDIDATE_RUN_ID
    REPAIR_MODEL_PATHS = state.REPAIR_MODEL_PATHS
    REPAIR_OUTPUT_ROOT = state.REPAIR_OUTPUT_ROOT
    atomic_text = state.atomic_text
    encode_repair_outfit = state.encode_repair_outfit
    epochs = state.epochs
    ranking_config = state.ranking_config
    ranking_queries = state.ranking_queries
    repair_sha = state.repair_sha
    training = state.training

    EXPLAIN_SEED = 2026
    N_DEVELOPMENT = 5
    N_HUMAN_EVAL = 20

    # 說明案例、模型證據與圖片
    EXPLAIN_MODEL_NAME = 'Qwen/Qwen3-VL-4B-Instruct'
    ranking_scores = pd.read_pickle(RANKING_DIR / 'ranking_scores.pkl')
    ranking_results = pd.read_pickle(RANKING_DIR / 'ranking_results.pkl')
    assert len(ranking_scores) == 46769
    localization = ranking_scores[[
        'query_id',
        'padded_swap_idx',
        'PL_predicted_position'
    ]].drop_duplicates(subset='query_id')
    localization['correct_localization'] = localization['padded_swap_idx'] == localization['PL_predicted_position']
    top1 = ranking_results[(ranking_results['method'] == 'PL-CMR') & (ranking_results['rank'] == 1)][['query_id', 'candidate_item_id', 'score', 'is_original']].rename(columns={
        'candidate_item_id': 'recommended_item_id',
        'score': 'ranking_score'
    })
    assert top1['query_id'].is_unique
    eligible_cases = ranking_queries.merge(
        localization,
        on=['query_id', 'padded_swap_idx'],
        validate='one_to_one'
    ).merge(top1, on='query_id', validate='one_to_one')
    eligible_cases = eligible_cases[eligible_cases['correct_localization']].sort_values('query_id').reset_index(drop=True)
    assert len(eligible_cases) >= N_DEVELOPMENT + N_HUMAN_EVAL
    rng = np.random.default_rng(EXPLAIN_SEED)
    selected_indices = rng.choice(len(eligible_cases), size=N_DEVELOPMENT + N_HUMAN_EVAL, replace=False)
    selected_cases = eligible_cases.iloc[selected_indices].reset_index(drop=True)
    case_records = []
    for i, row in enumerate(selected_cases.itertuples(index=False)):
        development = i < N_DEVELOPMENT
        split = 'development' if development else 'human_eval'
        case_number = i + 1 if development else i - N_DEVELOPMENT + 1
        case_id = f'dev_{case_number:03d}' if development else f'eval_{case_number:03d}'
        before_items = list(row.query_items)
        after_items = before_items.copy()
        pos = int(row.padded_swap_idx)
        pad = int(row.pad)
        assert before_items[pos] == row.replacement_item_id
        after_items[pos] = str(row.recommended_item_id)
        assert [j for j in range(19) if before_items[j] != after_items[j]] == [pos]
        case_records.append({
            'case_id': case_id,
            'split': split,
            'query_id': str(row.query_id),
            'pad': pad,
            'n_items': int(row.n_items),
            'padded_swap_idx': pos,
            'target_position': pos - pad + 1,
            'before_items': before_items,
            'after_items': after_items,
            'removed_item_id': str(row.replacement_item_id),
            'recommended_item_id': str(row.recommended_item_id),
            'ranking_score': float(row.ranking_score)
        })

    explain_config = {
        'version': 'explanation_evidence_v1',
        'ranking_run_id': RANKING_RUN_ID,
        'candidate_run_id': REPAIR_CANDIDATE_RUN_ID,
        'ranking_sha256': repair_sha(RANKING_DIR / 'ranking_results.pkl'),
        'ranking_scores_sha256': repair_sha(RANKING_DIR / 'ranking_scores.pkl'),
        'model_checkpoint_sha256': ranking_config['checkpoint_sha256'],
        'image_cache_key': training["IMAGE_CACHE_KEY"],
        'seed': EXPLAIN_SEED,
        'selection_rule': 'random_correct_localization_PL_CMR_top1',
        'n_development': N_DEVELOPMENT,
        'n_human_eval': N_HUMAN_EVAL,
        'vlm_model': EXPLAIN_MODEL_NAME
    }
    EXPLAIN_RUN_ID = hashlib.sha256(json.dumps(explain_config, sort_keys=True).encode()).hexdigest()[:16]
    EXPLAIN_DIR = REPAIR_OUTPUT_ROOT / 'results' / 'explanations' / RANKING_RUN_ID / EXPLAIN_RUN_ID
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    case_manifest = {'config': explain_config, 'run_id': EXPLAIN_RUN_ID, 'cases': case_records}
    case_manifest_path = EXPLAIN_DIR / 'case_manifest.json'
    if case_manifest_path.exists():
        assert json.loads(case_manifest_path.read_text()) == case_manifest
    else:
        atomic_text(case_manifest_path, json.dumps(case_manifest, indent=2, ensure_ascii=False))

    explanation_cases = pd.DataFrame(case_records)
    print('========== Explanation Cases ==========')
    print('Eligible cases:', len(eligible_cases))
    print('Development cases:', N_DEVELOPMENT)
    print('Human evaluation cases:', N_HUMAN_EVAL)
    print('Explanation Run ID:', EXPLAIN_RUN_ID)
    display(explanation_cases[[
        'case_id',
        'split',
        'query_id',
        'target_position',
        'removed_item_id',
        'recommended_item_id',
        'ranking_score'
    ]])
    print('Output:', EXPLAIN_DIR)

    def load_explanation_model(name):
        checkpoint = torch.load(REPAIR_MODEL_PATHS[name], map_location='cpu', weights_only=False)
        assert int(checkpoint['epoch_number']) == epochs[name]
        model_cfg = checkpoint['config']
        if name == 'M0-E2E':
            assert model_cfg['model'] == 'M0-E2E'
            assert model_cfg['run_id'] == E2E_RUN_ID
        else:
            assert model_cfg['hpo_run_id'] == EXT_RUN_ID
            assert model_cfg['params'] == PL_PARAMS
        model = PhaseBModelV2(model_config=E2E_CONFIG['model_config'], device=DEVICE, use_relation=name == PL_MODEL)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        return model.to(DEVICE).eval()


    @torch.inference_mode()
    def extract_case_evidence(model, case):
        features = np.stack([encode_repair_outfit(case['before_items']), encode_repair_outfit(case['after_items'])])
        x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
        pad = int(case['pad'])
        pos = int(case['padded_swap_idx'])
        pads = torch.tensor([pad, pad], dtype=torch.long, device=DEVICE)
        outputs = model(x, pads)
        compatibility = outputs['pred_reg'].reshape(-1).cpu().numpy()
        mid = torch.sigmoid(outputs['pred_mid']).cpu().numpy()
        evidence = {
            'compatibility_before': float(compatibility[0]),
            'compatibility_after': float(compatibility[1]),
            'compatibility_gain': float(compatibility[1] - compatibility[0]),
            'target_mid_before': float(mid[0, pos]),
            'target_mid_after': float(mid[1, pos]),
            'mid_improvement': float(mid[0, pos] - mid[1, pos])
        }
        evidence['item_mid_scores'] = [{
            'position': j - pad + 1,
            'before': float(mid[0, j]),
            'after': float(mid[1, j])
        } for j in range(pad, 19)]
        if model.use_relation:
            relations = outputs['relations'].cpu().numpy()
            valid_relations = relations[:, pad:, pad:]
            assert np.isfinite(valid_relations).all()
            assert np.allclose(valid_relations, valid_relations.transpose(0, 2, 1), atol=1e-06)
            relation_rows = []
            other_drift = []
            for j in range(pad, 19):
                if j == pos:
                    continue
                before = float(relations[0, pos, j])
                after = float(relations[1, pos, j])
                relation_rows.append({
                    'target_position': pos - pad + 1,
                    'context_position': j - pad + 1,
                    'context_item_id': case['before_items'][j],
                    'relation_before': before,
                    'relation_after': after,
                    'relation_gain': after - before
                })
            for i in range(pad, 19):
                for j in range(i + 1, 19):
                    if pos in [i, j]:
                        continue
                    drift = abs(float(relations[1, i, j]) - float(relations[0, i, j]))
                    other_drift.append(drift)
            relation_rows.sort(key=lambda r: r['relation_gain'], reverse=True)
            evidence['target_relations'] = relation_rows
            evidence['target_relation_before'] = float(np.mean([r['relation_before'] for r in relation_rows]))
            evidence['target_relation_after'] = float(np.mean([r['relation_after'] for r in relation_rows]))
            evidence['relation_gain'] = float(np.mean([r['relation_gain'] for r in relation_rows]))
            evidence['other_relation_drift'] = float(np.mean(other_drift)) if other_drift else 0.0
            evidence['relation_matrix_before'] = valid_relations[0].tolist()
            evidence['relation_matrix_after'] = valid_relations[1].tolist()
        return evidence

    def verify_explanation_evidence(case, evidence, predictions, name):
        reference = predictions[(predictions['query_id'] == case['query_id']) & (predictions['candidate_item_id'] == case['recommended_item_id'])]
        assert len(reference) == 1
        reference = reference.iloc[0]
        checks = {
            'compatibility_before': 'compat_before',
            'compatibility_after': 'compat_after',
            'target_mid_before': 'mid_before',
            'target_mid_after': 'mid_after'
        }
        if name == PL_MODEL:
            checks.update({
                'target_relation_before': 'relation_before',
                'target_relation_after': 'relation_after',
                'relation_gain': 'delta_relation'
            })
        for new_key, old_key in checks.items():
            assert np.isclose(
                evidence[new_key],
                reference[old_key],
                atol=0.0001,
                rtol=0
            ), f'Evidence mismatch: {name} / {new_key}'

    evidence_by_model = {}
    for name in ['M0-E2E', PL_MODEL]:
        print(f'\n========== {name} ==========')
        model_output_path = EXPLAIN_DIR / f'{name}_evidence.json'
        predictions = pd.read_pickle(RANKING_DIR / name / 'all_predictions.pkl')
        if model_output_path.exists():
            cached = json.loads(model_output_path.read_text())
            assert cached['run_id'] == EXPLAIN_RUN_ID
            assert cached['model'] == name
            assert cached['checkpoint_sha256'] == ranking_config['checkpoint_sha256'][name]
            evidence_records = cached['cases']
            print('[SKIP] Existing evidence loaded.')
        else:
            model = load_explanation_model(name)
            evidence_records = {}
            for case in tqdm(case_records, desc=f'{name} Evidence'):
                evidence = extract_case_evidence(model, case)
                verify_explanation_evidence(case, evidence, predictions, name)
                evidence_records[case['case_id']] = evidence
            atomic_text(
                model_output_path,
                json.dumps(
                    {
                        'run_id': EXPLAIN_RUN_ID,
                        'model': name,
                        'checkpoint_sha256': ranking_config['checkpoint_sha256'][name],
                        'cases': evidence_records
                    },
                    indent=2,
                    allow_nan=False
                )
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert set(evidence_records) == {case['case_id'] for case in case_records}
        for case in case_records:
            verify_explanation_evidence(case, evidence_records[case['case_id']], predictions, name)
        evidence_by_model[name] = evidence_records

    all_explanation_evidence = []
    for case in case_records:
        case_id = case['case_id']
        all_explanation_evidence.append({
            **case,
            'model_evidence': {
                'M0-E2E': evidence_by_model['M0-E2E'][case_id],
                PL_MODEL: evidence_by_model[PL_MODEL][case_id]
            }
        })

    atomic_text(
        EXPLAIN_DIR / 'explanation_evidence.json',
        json.dumps(all_explanation_evidence, indent=2, ensure_ascii=False, allow_nan=False)
    )
    example = all_explanation_evidence[0]
    summary_rows = []
    for name, evidence in example['model_evidence'].items():
        summary_rows.append({
            'model': name,
            'compatibility_before': evidence['compatibility_before'],
            'compatibility_after': evidence['compatibility_after'],
            'compatibility_gain': evidence['compatibility_gain'],
            'mid_before': evidence['target_mid_before'],
            'mid_after': evidence['target_mid_after'],
            'mid_improvement': evidence['mid_improvement'],
            'relation_gain': evidence.get('relation_gain', np.nan)
        })

    print('\n========== Model Evidence Example ==========')
    print('Case ID:', example['case_id'])
    display(pd.DataFrame(summary_rows).round(6))
    print('\n========== Pairwise Relation Evidence ==========')
    display(pd.DataFrame(example['model_evidence'][PL_MODEL]['target_relations']).round(6))
    print('Evidence directory:', EXPLAIN_DIR)

    REPAIR_OUTPUT_ROOT = Path(PROJECT_ROOT)
    case_manifest = json.loads((EXPLAIN_DIR / 'case_manifest.json').read_text())
    case_records = case_manifest['cases']
    assert len(case_records) == 25
    IMAGE_CACHE_KEY = training["IMAGE_CACHE_KEY"]
    LOCAL_IMAGE_DIR = (cfg.LOCAL_ROOT / f'data/polyvore_clean_{IMAGE_CACHE_KEY}/images')
    VALID_IMAGE_SHARDS = PROJECT_ROOT / 'cache' / 'image_shards' / IMAGE_CACHE_KEY / 'valid'
    EXPLAIN_IMAGE_DIR = EXPLAIN_DIR / 'images'
    ITEM_IMAGE_DIR = EXPLAIN_IMAGE_DIR / 'items'
    CASE_IMAGE_DIR = EXPLAIN_IMAGE_DIR / 'cases'
    for directory in [ITEM_IMAGE_DIR, CASE_IMAGE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    required_items = {str(item) for case in case_records for key in ['before_items', 'after_items'] for item in case[key] if str(item) != '0'}
    assert all((item.isascii() and item.isdigit() for item in required_items))
    print('Required unique images:', len(required_items))

    def save_bytes_atomic(path, data):
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_bytes(data)
        temp.replace(path)

    def image_sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def valid_image(path):
        if not path.is_file():
            return False
        try:
            with Image.open(path) as img:
                img.verify()
            return True
        except Exception:
            return False

    restored_local = 0
    for item in sorted(required_items):
        source = LOCAL_IMAGE_DIR / f'{item}.jpg'
        destination = ITEM_IMAGE_DIR / f'{item}.jpg'
        if valid_image(destination):
            continue
        if valid_image(source):
            save_bytes_atomic(destination, source.read_bytes())
            restored_local += 1

    missing_items = {item for item in required_items if not valid_image(ITEM_IMAGE_DIR / f'{item}.jpg')}
    print('Restored from local cache:', restored_local)
    print('Remaining images:', len(missing_items))
    if missing_items:
        shard_records = json.loads((VALID_IMAGE_SHARDS / 'complete.json').read_text())
        for record in tqdm(shard_records, desc='Restoring Validation Images'):
            if not missing_items:
                break
            shard_path = VALID_IMAGE_SHARDS / record['name']
            assert shard_path.is_file()
            assert shard_path.stat().st_size == record['size']
            with tarfile.open(shard_path, 'r') as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    item_id = Path(member.name).stem
                    if item_id not in missing_items:
                        continue
                    extracted = tar.extractfile(member)
                    assert extracted is not None
                    data = extracted.read()
                    destination = ITEM_IMAGE_DIR / f'{item_id}.jpg'
                    save_bytes_atomic(destination, data)
                    assert valid_image(destination)
                    missing_items.remove(item_id)

    assert not missing_items, f'Missing images: {sorted(missing_items)}'

    def render_explanation_outfit(items, target_position, output_path):
        items = [str(item) for item in items if str(item) != '0']
        tile_size = 192
        columns = min(4, len(items))
        rows = (len(items) + columns - 1) // columns
        canvas = Image.new('RGB', (columns * tile_size, rows * tile_size), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, item_id in enumerate(items):
            row, col = divmod(i, columns)
            x = col * tile_size
            y = row * tile_size
            with Image.open(ITEM_IMAGE_DIR / f'{item_id}.jpg') as img:
                item_image = ImageOps.contain(img.convert('RGB'), (tile_size - 20, tile_size - 40))
            canvas.paste(item_image, (x + (tile_size - item_image.width) // 2, y + 8))
            is_target = i + 1 == target_position
            draw.rectangle(
                [x + 1, y + 1, x + tile_size - 2, y + tile_size - 2],
                outline='#EA580C' if is_target else '#D1D5DB',
                width=4 if is_target else 1
            )
            draw.text((x + 10, y + tile_size - 22), f'S{i + 1}', fill='black')
        buffer = io.BytesIO()
        canvas.save(buffer, format='PNG')
        save_bytes_atomic(output_path, buffer.getvalue())

    render_records = []
    for case in tqdm(case_records, desc='Rendering Explanation Cases'):
        case_id = case['case_id']
        case_dir = CASE_IMAGE_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        before_path = case_dir / 'before.png'
        after_path = case_dir / 'after.png'
        render_explanation_outfit(case['before_items'], case['target_position'], before_path)
        render_explanation_outfit(case['after_items'], case['target_position'], after_path)
        render_records.append({
            'case_id': case_id,
            'split': case['split'],
            'target_position': case['target_position'],
            'before_image': str(before_path.relative_to(EXPLAIN_DIR)),
            'after_image': str(after_path.relative_to(EXPLAIN_DIR)),
            'before_sha256': image_sha(before_path),
            'after_sha256': image_sha(after_path)
        })

    render_manifest = {
        'run_id': EXPLAIN_RUN_ID,
        'image_cache_key': IMAGE_CACHE_KEY,
        'item_images': {item: image_sha(ITEM_IMAGE_DIR / f'{item}.jpg') for item in sorted(required_items)},
        'cases': render_records
    }
    save_bytes_atomic(EXPLAIN_DIR / 'image_manifest.json', json.dumps(render_manifest, indent=2).encode())
    example = render_records[0]
    print('\n========== Before Replacement ==========')
    display(Image.open(EXPLAIN_DIR / example['before_image']))
    print('\n========== After Replacement ==========')
    display(Image.open(EXPLAIN_DIR / example['after_image']))
    print('\n========== Image Preparation ==========')
    print('Unique item images:', len(required_items))
    print('Rendered cases:', len(render_records))

    state.EXPLAIN_RUN_ID = EXPLAIN_RUN_ID
    state.explain_config = explain_config
