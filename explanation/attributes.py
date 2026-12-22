"""抽取視覺屬性。"""


def run(state):
    from PIL import Image
    from PIL import ImageOps
    from IPython.display import display
    import hashlib
    import json
    import pandas as pd
    import re
    from tqdm.auto import tqdm
    import transformers

    BASE = state.BASE
    V8_CONFIG_ID = state.V8_CONFIG_ID
    V8_INPUT_PATH = state.V8_INPUT_PATH
    V8_ITEM_IMAGE_DIR = state.V8_ITEM_IMAGE_DIR
    V8_MODEL_NAME = state.V8_MODEL_NAME
    V8_MODEL_REVISION = state.V8_MODEL_REVISION
    V8_ROOT = state.V8_ROOT
    shared_read_json = state.shared_read_json
    shared_sha256 = state.shared_sha256
    v8_cases = state.v8_cases
    v8_config_hash = state.v8_config_hash
    v8_dev_cases = state.v8_dev_cases
    v8_generate = state.v8_generate
    v8_image_hashes = state.v8_image_hashes
    v8_save_json = state.v8_save_json

    # Flexible Visual Attribute Extraction
    assert len(v8_dev_cases) == 5
    assert V8_INPUT_PATH.is_file()
    V8_ATTRIBUTE_PROMPT = (BASE / 'prompts' / 'attributes.txt').read_text(encoding='utf-8')
    V8_ATTRIBUTE_MAX_TOKENS = 320
    V8_ATTRIBUTE_IMAGE_SIZE = (448, 448)
    v8_attribute_config = {
        'version': 'v8_flexible_attributes',
        'input_config_id': V8_CONFIG_ID,
        'input_sha256': shared_sha256(V8_INPUT_PATH),
        'model': V8_MODEL_NAME,
        'revision': V8_MODEL_REVISION,
        'transformers_version': transformers.__version__,
        'max_new_tokens': V8_ATTRIBUTE_MAX_TOKENS,
        'image_size': list(V8_ATTRIBUTE_IMAGE_SIZE),
        'do_sample': False,
        'schema': ['main_colors', 'visual_notes'],
        'parser_version': 'flexible_v1',
        'attribute_matching_required': False,
        'prompt_sha256': hashlib.sha256(V8_ATTRIBUTE_PROMPT.encode('utf-8')).hexdigest()
    }
    V8_ATTRIBUTE_RUN_ID = v8_config_hash(v8_attribute_config)
    V8_ATTRIBUTE_DIR = V8_ROOT / 'attributes' / V8_ATTRIBUTE_RUN_ID
    V8_ATTRIBUTE_DIR.mkdir(parents=True, exist_ok=True)
    config_path = V8_ATTRIBUTE_DIR / 'config.json'
    prompt_path = V8_ATTRIBUTE_DIR / 'prompt.txt'
    if config_path.exists():
        assert shared_read_json(config_path) == v8_attribute_config
    else:
        v8_save_json(config_path, v8_attribute_config)

    if prompt_path.exists():
        assert prompt_path.read_text(encoding='utf-8') == V8_ATTRIBUTE_PROMPT
    else:
        prompt_path.write_text(V8_ATTRIBUTE_PROMPT, encoding='utf-8')

    def parse_v8_attributes(raw_text):
        text = raw_text.strip()
        text = re.sub('^```(?:json)?\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('\\s*```$', '', text)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as error:
            return (None, 'invalid', [str(error)])
        if not isinstance(obj, dict):
            return (None, 'invalid', ['Output is not a JSON object.'])
        issues = []
        colors = obj.get('main_colors', [])
        notes = obj.get('visual_notes', '')
        if isinstance(colors, str):
            colors = [colors]
            issues.append('main_colors converted to list')
        if not isinstance(colors, list):
            colors = []
            issues.append('Invalid color format')
        colors = list(dict.fromkeys([color.strip() for color in colors if isinstance(color, str) and color.strip() and (color.strip().lower() not in {
            'unknown',
            'unclear',
            '不明',
            '不確定',
            '無法辨識'
        })]))
        if not isinstance(notes, str):
            notes = ''
            issues.append('Invalid visual_notes format')
        notes = notes.strip()
        attributes = {'main_colors': colors, 'visual_notes': notes}
        if not colors and (not notes):
            return (attributes, 'uncertain', issues)
        return (attributes, 'success', issues)

    def extract_v8_attributes(item_id, retry_invalid=True):
        item_id = str(item_id)
        image_path = V8_ITEM_IMAGE_DIR / f'{item_id}.jpg'
        assert image_path.is_file()
        expected_sha = v8_image_hashes[item_id]
        assert shared_sha256(image_path) == expected_sha
        output_path = V8_ATTRIBUTE_DIR / f'{item_id}.json'
        if output_path.exists():
            saved = shared_read_json(output_path)
            assert saved['run_id'] == V8_ATTRIBUTE_RUN_ID
            assert saved['image_sha256'] == expected_sha
            if saved['status'] != 'invalid' or not retry_invalid:
                return saved
        with Image.open(image_path) as img:
            image = ImageOps.exif_transpose(img).convert('RGB')
        image.thumbnail(V8_ATTRIBUTE_IMAGE_SIZE)
        raw_text, elapsed = v8_generate(
            prompt=V8_ATTRIBUTE_PROMPT,
            image=image,
            max_new_tokens=V8_ATTRIBUTE_MAX_TOKENS
        )
        attributes, status, issues = parse_v8_attributes(raw_text)
        result = {
            'item_id': item_id,
            'run_id': V8_ATTRIBUTE_RUN_ID,
            'image_sha256': expected_sha,
            'status': status,
            'attributes': attributes,
            'validation_issues': issues,
            'raw_response': raw_text,
            'elapsed_seconds': elapsed
        }
        v8_save_json(output_path, result)
        return result

    print('========== V8 Attribute Setup ==========')
    print('Model:', V8_MODEL_NAME)
    print('Attribute Run ID:', V8_ATTRIBUTE_RUN_ID)
    print('Schema: main_colors + visual_notes')
    print('Fixed attribute vocabulary: False')
    print('Attribute matching required: False')
    print('Output:', V8_ATTRIBUTE_DIR)
    V8_ATTRIBUTE_SCOPE = 'all'
    assert V8_ATTRIBUTE_SCOPE in ['development', 'all']
    selected_cases = v8_dev_cases if V8_ATTRIBUTE_SCOPE == 'development' else v8_cases
    selected_item_ids = sorted({str(item_id) for case in selected_cases for field in ['before_items', 'after_items'] for item_id in case[field] if str(item_id) != '0'})
    print('========== Extraction Scope ==========')
    print('Scope:', V8_ATTRIBUTE_SCOPE)
    print('Cases:', len(selected_cases))
    print('Unique items:', len(selected_item_ids))
    v8_attribute_lookup = {}
    for item_id in tqdm(selected_item_ids, desc='V8 Visual Attribute Extraction'):
        result = extract_v8_attributes(item_id)
        v8_attribute_lookup[item_id] = result

    V8_ATTRIBUTE_LOOKUP_PATH = V8_ATTRIBUTE_DIR / f'{V8_ATTRIBUTE_SCOPE}_attribute_lookup.json'
    v8_save_json(V8_ATTRIBUTE_LOOKUP_PATH, v8_attribute_lookup)
    attribute_rows = []
    for item_id, result in v8_attribute_lookup.items():
        attributes = result.get('attributes') or {}
        attribute_rows.append({
            'item_id': item_id,
            'status': result['status'],
            'main_colors': attributes.get('main_colors', []),
            'visual_notes': attributes.get('visual_notes', ''),
            'validation_issues': result.get('validation_issues', []),
            'elapsed_seconds': result['elapsed_seconds']
        })

    v8_attribute_df = pd.DataFrame(attribute_rows)
    print('\n========== Visual Attribute Results ==========')
    display(v8_attribute_df)
    n_items = len(v8_attribute_df)
    n_success = int(v8_attribute_df['status'].eq('success').sum())
    n_uncertain = int(v8_attribute_df['status'].eq('uncertain').sum())
    n_invalid = int(v8_attribute_df['status'].eq('invalid').sum())
    print('\n========== Extraction Summary ==========')
    print('Total items:', n_items)
    print('Successful:', n_success)
    print('Uncertain:', n_uncertain)
    print('Invalid:', n_invalid)
    print('Success rate:', f'{n_success / n_items:.2%}')
    print('Total recorded inference time:', f"{v8_attribute_df['elapsed_seconds'].sum():.2f} seconds")
    print('Output:', V8_ATTRIBUTE_LOOKUP_PATH)

    state.V8_ATTRIBUTE_DIR = V8_ATTRIBUTE_DIR
    state.V8_ATTRIBUTE_LOOKUP_PATH = V8_ATTRIBUTE_LOOKUP_PATH
    state.V8_ATTRIBUTE_RUN_ID = V8_ATTRIBUTE_RUN_ID
