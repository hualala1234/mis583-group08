"""載入案例與Qwen。"""


def run(state):
    import config as cfg
    evaluation = cfg.read_evaluation()

    from pathlib import Path

    BASE = cfg.BASE

    # 載入固定案例與 Qwen3-VL
    import copy
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    import time
    import torch
    import transformers
    from IPython.display import display
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    training = evaluation['training']
    PL_MODEL = training["selected"]
    PROJECT_ROOT = cfg.PROJECT_ROOT
    SHARED_EXPLAIN_DIR = PROJECT_ROOT / 'results' / 'explanations' / evaluation['ranking'] / evaluation['explanation']
    SHARED_ITEM_IMAGE_DIR = SHARED_EXPLAIN_DIR / 'images' / 'items'

    def shared_sha256(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def shared_read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    shared_case_manifest = shared_read_json(SHARED_EXPLAIN_DIR / 'case_manifest.json')
    shared_cases = sorted(
        shared_read_json(SHARED_EXPLAIN_DIR / 'explanation_evidence.json'),
        key=lambda x: x['case_id']
    )
    shared_render_manifest = shared_read_json(SHARED_EXPLAIN_DIR / 'image_manifest.json')
    assert shared_case_manifest['run_id'] == evaluation['explanation']
    assert shared_render_manifest['run_id'] == evaluation['explanation']
    assert len(shared_cases) == 25
    case_lookup = {case['case_id']: case for case in shared_case_manifest['cases']}
    assert len(case_lookup) == 25
    for case in shared_cases:
        original = case_lookup[case['case_id']]
        assert all((case[key] == value for key, value in original.items()))

    shared_dev_cases = [case for case in shared_cases if case['split'] == 'development']
    shared_eval_cases = [case for case in shared_cases if case['split'] == 'human_eval']
    assert len(shared_dev_cases) == 5
    assert len(shared_eval_cases) == 20
    assert [case['case_id'] for case in shared_dev_cases] == [f'dev_{i:03d}' for i in range(1, 6)]
    assert [case['case_id'] for case in shared_eval_cases] == [f'eval_{i:03d}' for i in range(1, 21)]
    for case in shared_cases:
        evidence = case['model_evidence']
        assert 'M0-E2E' in evidence
        assert PL_MODEL in evidence
        relations = evidence[PL_MODEL]['target_relations']
        assert len(relations) == case['n_items'] - 1
        assert len({relation['context_position'] for relation in relations}) == len(relations)
        for relation in relations:
            assert relation['target_position'] == case['target_position']
            assert np.isclose(relation['relation_gain'], relation['relation_after'] - relation['relation_before'])

    SHARED_ITEM_IDS = sorted({str(item_id) for case in shared_cases for field in ['before_items', 'after_items'] for item_id in case[field] if str(item_id) != '0'})
    shared_image_hashes = {}
    for item_id in SHARED_ITEM_IDS:
        path = SHARED_ITEM_IMAGE_DIR / f'{item_id}.jpg'
        assert path.is_file(), item_id
        expected_sha = shared_render_manifest['item_images'][item_id]
        assert shared_sha256(path) == expected_sha
        shared_image_hashes[item_id] = expected_sha

    shared_case_image_lookup = {record['case_id']: record for record in shared_render_manifest['cases']}
    assert set(shared_case_image_lookup) == set(case_lookup)
    for case_id, record in shared_case_image_lookup.items():
        for side in ['before', 'after']:
            path = SHARED_EXPLAIN_DIR / record[f'{side}_image']
            assert path.is_file(), path
            assert shared_sha256(path) == record[f'{side}_sha256']

    SHARED_MODEL_NAME = 'Qwen/Qwen3-VL-4B-Instruct'
    SHARED_MODEL_REVISION = cfg.QWEN_REVISION
    shared_input = {'cases': shared_cases}

    assert torch.cuda.is_available(), '請切換至 GPU Runtime。'
    SHARED_HF_CACHE_DIR = PROJECT_ROOT / 'cache' / 'huggingface' / 'hub'
    try:
        shared_model_snapshot = snapshot_download(
            repo_id=SHARED_MODEL_NAME,
            revision=SHARED_MODEL_REVISION,
            cache_dir=str(SHARED_HF_CACHE_DIR),
            local_files_only=True
        )
    except Exception:
        shared_model_snapshot = snapshot_download(
            repo_id=SHARED_MODEL_NAME,
            revision=SHARED_MODEL_REVISION,
            cache_dir=str(SHARED_HF_CACHE_DIR)
        )

    assert Path(shared_model_snapshot).name == SHARED_MODEL_REVISION
    shared_model = Qwen3VLForConditionalGeneration.from_pretrained(
        shared_model_snapshot,
        torch_dtype=torch.float16,
        device_map='auto',
        attn_implementation='sdpa'
    ).eval()
    shared_processor = AutoProcessor.from_pretrained(shared_model_snapshot)
    SHARED_LOADED_REVISION = SHARED_MODEL_REVISION

    assert torch.cuda.is_available()
    assert SHARED_MODEL_NAME == 'Qwen/Qwen3-VL-4B-Instruct'
    assert SHARED_LOADED_REVISION == SHARED_MODEL_REVISION
    V8_ROOT = Path(SHARED_EXPLAIN_DIR) / 'v8'
    V8_ROOT.mkdir(parents=True, exist_ok=True)
    V8_INPUT_DIR = V8_ROOT / 'inputs'
    V8_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    def v8_config_hash(config):
        return hashlib.sha256(json.dumps(
            config,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False
        ).encode('utf-8')).hexdigest()[:16]

    def v8_save_json(path, data):
        path = Path(path)
        assert path.resolve().is_relative_to(V8_ROOT.resolve()), f'Invalid V8 output path: {path}'
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix('.tmp')
        temp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temp_path.replace(path)

    v8_cases = copy.deepcopy(shared_cases)
    v8_dev_cases = [case for case in v8_cases if case['case_id'].startswith('dev_')]
    v8_eval_cases = [case for case in v8_cases if case['case_id'].startswith('eval_')]
    v8_case_lookup = {case['case_id']: case for case in v8_cases}
    assert len(v8_cases) == 25
    assert len(v8_dev_cases) == 5
    assert len(v8_eval_cases) == 20
    assert len(v8_case_lookup) == 25
    for case in v8_cases:
        assert 'M0-E2E' in case['model_evidence']
        assert PL_MODEL in case['model_evidence']
        relations = case['model_evidence'][PL_MODEL]['target_relations']
        assert len(relations) == case['n_items'] - 1

    V8_ITEM_IMAGE_DIR = Path(SHARED_ITEM_IMAGE_DIR)
    v8_image_hashes = copy.deepcopy(shared_image_hashes)
    V8_ITEM_IDS = sorted({str(item_id) for case in v8_cases for field in ['before_items', 'after_items'] for item_id in case[field] if str(item_id) != '0'})
    for item_id in V8_ITEM_IDS:
        image_path = V8_ITEM_IMAGE_DIR / f'{item_id}.jpg'
        assert image_path.is_file()
        assert shared_sha256(image_path) == v8_image_hashes[item_id]

    V8_MODEL_NAME = SHARED_MODEL_NAME
    V8_MODEL_REVISION = SHARED_MODEL_REVISION
    v8_model = shared_model
    v8_processor = shared_processor
    v8_model.eval()
    assert v8_model is shared_model
    assert v8_processor is shared_processor


    @torch.inference_mode()
    def v8_generate(prompt, image=None, max_new_tokens=256):
        content = []
        if image is not None:
            content.append({'type': 'image', 'image': image})
        content.append({'type': 'text', 'text': prompt})
        messages = [{'role': 'user', 'content': content}]
        inputs = v8_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt'
        ).to(v8_model.device)
        start = time.perf_counter()
        generated_ids = v8_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed_ids = [
            output_ids[len(input_ids):] for input_ids,
            output_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_text = v8_processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        elapsed = time.perf_counter() - start
        del inputs
        del generated_ids
        del trimmed_ids
        return (raw_text, elapsed)

    V8_CONFIG = {
        'version': 'v8_flexible_evidence_guided',
        'base_model': PL_MODEL,
        'repair_method': 'PL-CMR',
        'vlm_model': V8_MODEL_NAME,
        'vlm_revision': V8_MODEL_REVISION,
        'transformers_version': transformers.__version__,
        'torch_version': str(torch.__version__),
        'do_sample': False,
        'development_cases': [case['case_id'] for case in v8_dev_cases],
        'evaluation_cases': [case['case_id'] for case in v8_eval_cases],
        'source_evidence_sha256': shared_sha256(SHARED_EXPLAIN_DIR / 'explanation_evidence.json'),
        'visual_schema': ['main_colors', 'visual_notes'],
        'relation_coverage': 'all_target_relations',
        'attribute_matching_required': False,
        'model_direction_source': 'frozen_relation_gain',
        'model_training': False
    }
    V8_CONFIG_ID = v8_config_hash(V8_CONFIG)
    V8_CONFIG_PATH = V8_INPUT_DIR / f'config_{V8_CONFIG_ID}.json'
    if V8_CONFIG_PATH.exists():
        assert shared_read_json(V8_CONFIG_PATH) == V8_CONFIG
    else:
        v8_save_json(V8_CONFIG_PATH, V8_CONFIG)

    v8_input = {
        'version': 'v8_input_snapshot',
        'config_id': V8_CONFIG_ID,
        'cases': v8_cases,
        'item_ids': V8_ITEM_IDS,
        'item_images': v8_image_hashes
    }
    V8_INPUT_PATH = V8_INPUT_DIR / f'input_{V8_CONFIG_ID}.json'
    if V8_INPUT_PATH.exists():
        assert shared_read_json(V8_INPUT_PATH) == v8_input
    else:
        v8_save_json(V8_INPUT_PATH, v8_input)

    print('\n========== V8 Runtime Summary ==========')
    summary = {
        'Version': V8_CONFIG['version'],
        'Base Model': PL_MODEL,
        'Repair Method': 'PL-CMR',
        'VLM': V8_MODEL_NAME,
        'Development Cases': len(v8_dev_cases),
        'Evaluation Cases': len(v8_eval_cases),
        'Unique Items': len(V8_ITEM_IDS),
        'Visual Schema': 'main_colors + visual_notes',
        'Relation Coverage': 'All target relations',
        'Attribute Matching Required': False,
        'Config ID': V8_CONFIG_ID,
        'Output': str(V8_ROOT)
    }
    display(pd.DataFrame(list(summary.items()), columns=['Setting', 'Value']))
    print('\n========== Model Evidence Example ==========')
    display(pd.DataFrame(v8_dev_cases[0]['model_evidence'][PL_MODEL]['target_relations']))

    state.BASE = BASE
    state.PL_MODEL = PL_MODEL
    state.PROJECT_ROOT = PROJECT_ROOT
    state.SHARED_EXPLAIN_DIR = SHARED_EXPLAIN_DIR
    state.V8_CONFIG_ID = V8_CONFIG_ID
    state.V8_INPUT_PATH = V8_INPUT_PATH
    state.V8_ITEM_IDS = V8_ITEM_IDS
    state.V8_ITEM_IMAGE_DIR = V8_ITEM_IMAGE_DIR
    state.V8_MODEL_NAME = V8_MODEL_NAME
    state.V8_MODEL_REVISION = V8_MODEL_REVISION
    state.V8_ROOT = V8_ROOT
    state.shared_case_image_lookup = shared_case_image_lookup
    state.shared_read_json = shared_read_json
    state.shared_sha256 = shared_sha256
    state.training = training
    state.v8_cases = v8_cases
    state.v8_config_hash = v8_config_hash
    state.v8_dev_cases = v8_dev_cases
    state.v8_eval_cases = v8_eval_cases
    state.v8_generate = v8_generate
    state.v8_image_hashes = v8_image_hashes
    state.v8_save_json = v8_save_json
