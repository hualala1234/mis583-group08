"""建立提示與生成開發集說明。"""


def run(state):
    from PIL import Image
    from PIL import ImageDraw
    from IPython.display import Markdown
    import copy
    from IPython.display import display
    import hashlib
    import json
    import pandas as pd
    import re
    from tqdm.auto import tqdm

    BASE = state.BASE
    PL_MODEL = state.PL_MODEL
    PROJECT_ROOT = state.PROJECT_ROOT
    SHARED_EXPLAIN_DIR = state.SHARED_EXPLAIN_DIR
    V8_ATTRIBUTE_LOOKUP_PATH = state.V8_ATTRIBUTE_LOOKUP_PATH
    V8_ATTRIBUTE_RUN_ID = state.V8_ATTRIBUTE_RUN_ID
    V8_CONFIG_ID = state.V8_CONFIG_ID
    V8_ITEM_IDS = state.V8_ITEM_IDS
    V8_MODEL_NAME = state.V8_MODEL_NAME
    V8_MODEL_REVISION = state.V8_MODEL_REVISION
    V8_ROOT = state.V8_ROOT
    shared_case_image_lookup = state.shared_case_image_lookup
    shared_read_json = state.shared_read_json
    shared_sha256 = state.shared_sha256
    training = state.training
    v8_config_hash = state.v8_config_hash
    v8_dev_cases = state.v8_dev_cases
    v8_generate = state.v8_generate
    v8_save_json = state.v8_save_json

    # V8.3 類別與視覺證據
    assert V8_ATTRIBUTE_LOOKUP_PATH.is_file()
    v8_attribute_lookup = shared_read_json(V8_ATTRIBUTE_LOOKUP_PATH)
    assert len(v8_attribute_lookup) > 0
    V8_GROUPS = {
        'E0': 'Visual Attributes Only',
        'E1': 'M0 Evidence',
        'E2': f'{PL_MODEL} Without Relation',
        'E3': f'{PL_MODEL} Multi-Relation Evidence'
    }
    V8_RELATION_EPS = 0.0001
    V8_EXPLANATION_MAX_TOKENS = 1536

    def v8_relation_direction(gain):
        gain = float(gain)
        if gain > V8_RELATION_EPS:
            return 'stronger'
        if gain < -V8_RELATION_EPS:
            return 'weaker'
        return 'similar'

    def v8_score_direction(before, after):
        delta = float(after) - float(before)
        if delta > V8_RELATION_EPS:
            return 'increased'
        if delta < -V8_RELATION_EPS:
            return 'decreased'
        return 'unchanged'

    def get_v8_visual_attributes(item_id):
        item_id = str(item_id)
        assert item_id in v8_attribute_lookup, f'Missing visual attributes: {item_id}'
        result = v8_attribute_lookup[item_id]
        attributes = result.get('attributes') or {}
        return {
            'main_colors': attributes.get('main_colors', []),
            'visual_notes': attributes.get('visual_notes', '')
        }

    def build_v8_payload(case, group):
        assert group in V8_GROUPS
        target_position = int(case['target_position'])
        pad = int(case['pad'])
        n_items = int(case['n_items'])
        before_items = case['before_items'][pad:]
        after_items = case['after_items'][pad:]
        assert len(before_items) == n_items
        assert len(after_items) == n_items
        assert 1 <= target_position <= n_items
        target_index = target_position - 1
        changed_positions = [
            i for i,
            (before, after) in enumerate(zip(before_items, after_items)) if str(before) != str(after)
        ]
        assert changed_positions == [target_index]
        attributes = {
            'target': get_v8_visual_attributes(before_items[target_index]),
            'recommended': get_v8_visual_attributes(after_items[target_index]),
            'context': {
                f'S{i}': get_v8_visual_attributes(item_id) for i,
                item_id in enumerate(before_items, start=1) if i != target_position
            }
        }
        context_slots = list(attributes['context'])
        payload = {
            'target_slot': f'S{target_position}',
            'visual_attributes': attributes,
            'model_evidence': [],
            'relations': [{'partner_slot': slot} for slot in context_slots]
        }
        if group != 'E0':
            model_name = 'M0-E2E' if group == 'E1' else PL_MODEL
            evidence = case['model_evidence'][model_name]
            payload['model_evidence'] = [
                {
                    'id': 'C',
                    'metric': 'outfit_compatibility',
                    'observed_change': v8_score_direction(
                        evidence['compatibility_before'],
                        evidence['compatibility_after']
                    ),
                    'interpretation': 'higher is better'
                },
                {
                    'id': 'M',
                    'metric': 'target_item_mismatch',
                    'observed_change': v8_score_direction(
                        evidence['target_mid_before'],
                        evidence['target_mid_after']
                    ),
                    'interpretation': 'lower is better'
                }
            ]
        if group == 'E3':
            relation_evidence = case['model_evidence'][PL_MODEL]['target_relations']
            relation_lookup = {f"S{r['context_position']}": r for r in relation_evidence}
            assert set(relation_lookup) == set(context_slots)
            for relation in payload['relations']:
                slot = relation['partner_slot']
                original = relation_lookup[slot]
                assert int(original['target_position']) == target_position
                relation['evidence_id'] = f'R_{slot}'
                relation['model_direction'] = v8_relation_direction(original['relation_gain'])
        return payload

    def parse_v8_explanation(raw_text, payload):
        text = raw_text.strip()
        text = re.sub('^```(?:json)?\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('\\s*```$', '', text)
        issues = []
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as error:
            return (None, 'invalid', [str(error)])
        if not isinstance(obj, dict):
            return (None, 'invalid', ['Output must be a JSON object.'])
        for field in ['diagnosis', 'recommendation']:
            if not isinstance(obj.get(field), str) or not obj[field].strip():
                issues.append(f'Missing {field}')
        relations = obj.get('pairwise_explanations')
        if not isinstance(relations, list):
            return (obj, 'invalid', ['pairwise_explanations must be a list.'])
        expected_slots = {r['partner_slot'] for r in payload['relations']}
        actual_slots = []
        for relation in relations:
            if not isinstance(relation, dict):
                issues.append('Invalid relation format')
                continue
            slot = relation.get('partner_slot')
            explanation = relation.get('visual_explanation')
            if not isinstance(slot, str):
                issues.append('Invalid partner_slot')
                continue
            actual_slots.append(slot)
            if not isinstance(explanation, str) or not explanation.strip():
                issues.append(f'Missing explanation: {slot}')
        if set(actual_slots) != expected_slots:
            issues.append('Relation coverage mismatch')
        if len(actual_slots) != len(set(actual_slots)):
            issues.append('Duplicate partner slots')
        uncertainty = obj.get('uncertainty', '')
        if not isinstance(uncertainty, str):
            issues.append('Invalid uncertainty field')
        status = 'invalid' if issues else 'success'
        return (obj, status, issues)

    v8_generation_config = {
        'version': 'v8_flexible_multi_relation',
        'input_config_id': V8_CONFIG_ID,
        'attribute_run_id': V8_ATTRIBUTE_RUN_ID,
        'model': V8_MODEL_NAME,
        'revision': V8_MODEL_REVISION,
        'max_new_tokens': V8_EXPLANATION_MAX_TOKENS,
        'do_sample': False,
        'relation_selection': 'all_target_context_pairs',
        'relation_direction_tolerance': V8_RELATION_EPS,
        'numeric_model_evidence': False,
        'attribute_matching_required': False,
        'reason_fields_required': False,
        'parser_version': 'v8_format_and_coverage'
    }
    v8_generation_config.update({
        'version': 'v8_3_category_aware_multimodal',
        'visual_input': 'before_after_comparison_image',
        'image_manifest_sha256': shared_sha256(SHARED_EXPLAIN_DIR / 'image_manifest.json'),
        'comparison_image_size': [1600, 650]
    })
    V8_GENERATION_RUN_ID = v8_config_hash(v8_generation_config)

    def v8_build_comparison_image(case_id):
        record = shared_case_image_lookup[case_id]
        images = []
        for side in ['before', 'after']:
            image_path = SHARED_EXPLAIN_DIR / record[f'{side}_image']
            assert shared_sha256(image_path) == record[f'{side}_sha256']
            with Image.open(image_path) as img:
                image = img.convert('RGB')
            image.thumbnail((1600, 650))
            images.append(image)
        width = max((im.width for im in images))
        height = sum((im.height for im in images)) + 100
        canvas = Image.new('RGB', (width, height), 'white')
        draw = ImageDraw.Draw(canvas)
        y = 0
        for label, image in zip(['BEFORE OUTFIT', 'AFTER OUTFIT'], images):
            draw.text((15, y + 10), label, fill='black')
            y += 35
            canvas.paste(image, ((width - image.width) // 2, y))
            y += image.height + 15
        return canvas

    def generate_v8_explanation(case, group='E3'):
        payload = build_v8_payload(case, group)
        payload_id = v8_config_hash(payload)
        output_path = V8_GENERATION_DIR / group / f"{case['case_id']}_{payload_id}.json"
        if output_path.exists():
            saved = shared_read_json(output_path)
            assert saved['payload'] == payload
            return saved
        prompt = V8_EXPLANATION_PROMPT + '\n\n【輸入資料】\n' + json.dumps(payload, ensure_ascii=False, indent=2)
        comparison_image = v8_build_comparison_image(case['case_id'])
        raw_text, elapsed = v8_generate(
            prompt=prompt,
            image=comparison_image,
            max_new_tokens=V8_EXPLANATION_MAX_TOKENS
        )
        explanation, status, issues = parse_v8_explanation(raw_text, payload)
        structured_relations = []
        if status == 'success':
            explanation_lookup = {r['partner_slot']: r for r in explanation['pairwise_explanations']}
            for relation in payload['relations']:
                slot = relation['partner_slot']
                row = {'partner_slot': slot, 'visual_explanation': explanation_lookup[slot]['visual_explanation']}
                if group == 'E3':
                    row['model_direction'] = relation['model_direction']
                structured_relations.append(row)
        result = {
            'version': 'v8',
            'run_id': V8_GENERATION_RUN_ID,
            'case_id': case['case_id'],
            'group': group,
            'status': status,
            'payload': payload,
            'expected_relations': len(payload['relations']),
            'generated_relations': len(explanation.get('pairwise_explanations', [])) if isinstance(explanation, dict) and isinstance(
                explanation.get('pairwise_explanations'),
                list
            ) else 0,
            'explanation': explanation,
            'structured_relations': structured_relations,
            'validation_issues': issues,
            'raw_response': raw_text,
            'elapsed_seconds': elapsed
        }
        v8_save_json(output_path, result)
        return result

    V83_CATEGORY_PATH = PROJECT_ROOT / 'data' / 'processed' / 'flip' / training["MISFIT_CACHE_KEY"] / 'official_text_v1' / 'FLIP_disjoint_valid.pkl'
    assert V83_CATEGORY_PATH.is_file(), V83_CATEGORY_PATH
    category_df = pd.read_pickle(V83_CATEGORY_PATH)[['item_id', 'category_name']].copy()
    category_df['item_id'] = category_df['item_id'].astype(str)
    category_df = category_df.drop_duplicates().dropna(subset=['category_name'])
    assert category_df['item_id'].is_unique
    v83_category_lookup = category_df.set_index('item_id')['category_name'].astype(str).to_dict()
    missing_categories = [str(item_id) for item_id in V8_ITEM_IDS if str(item_id) not in v83_category_lookup]
    print('Category coverage:', len(V8_ITEM_IDS) - len(missing_categories), '/', len(V8_ITEM_IDS))
    print('Missing categories:', missing_categories)
    if not getattr(build_v8_payload, '_is_v83', False):
        _v83_base_payload_builder = build_v8_payload
        _v83_base_generator = generate_v8_explanation
        _v83_parent_run_id = V8_GENERATION_RUN_ID
        _v83_parent_config = copy.deepcopy(v8_generation_config)

    def v83_visual_available(attributes):
        colors = attributes.get('main_colors') or []
        notes = attributes.get('visual_notes') or ''
        return bool(colors or str(notes).strip())

    def v83_add_category(attributes, item_id):
        attributes = copy.deepcopy(attributes)
        attributes['category'] = v83_category_lookup.get(str(item_id), 'unknown')
        attributes['visual_information_available'] = v83_visual_available(attributes)
        return attributes

    def build_v83_payload(case, group):
        payload = copy.deepcopy(_v83_base_payload_builder(case, group))
        pad = int(case['pad'])
        before_items = [str(item_id) for item_id in case['before_items'][pad:]]
        target_position = int(case['target_position'])
        target_index = target_position - 1
        assert len(before_items) == int(case['n_items'])
        attrs = payload['visual_attributes']
        attrs['target'] = v83_add_category(attrs['target'], before_items[target_index])
        attrs['recommended'] = v83_add_category(attrs['recommended'], case['recommended_item_id'])
        for position, item_id in enumerate(before_items, start=1):
            if position == target_position:
                continue
            slot = f'S{position}'
            attrs['context'][slot] = v83_add_category(attrs['context'][slot], item_id)
        return payload

    build_v83_payload._is_v83 = True
    build_v8_payload = build_v83_payload
    V8_EXPLANATION_PROMPT = (BASE / 'prompts' / 'explanation.txt').read_text(encoding='utf-8')
    v8_generation_config = {
        **_v83_parent_config,
        'version': 'v8_3_category_aware_multimodal',
        'parent_generation_run_id': _v83_parent_run_id,
        'prompt_sha256': hashlib.sha256(V8_EXPLANATION_PROMPT.encode('utf-8')).hexdigest(),
        'category_source': 'original_validation_catalog',
        'category_source_sha256': shared_sha256(V83_CATEGORY_PATH),
        'visual_input': 'before_after_comparison_image',
        'missing_visual_policy': 'conservative_fallback',
        'model_visual_separation': True,
        'attribute_matching_required': False,
        'relation_coverage': 'all_target_relations'
    }
    V8_GENERATION_RUN_ID = v8_config_hash(v8_generation_config)
    V8_GENERATION_DIR = V8_ROOT / 'generations' / V8_GENERATION_RUN_ID
    V8_GENERATION_DIR.mkdir(parents=True, exist_ok=True)
    v8_save_json(V8_GENERATION_DIR / 'config.json', v8_generation_config)
    (V8_GENERATION_DIR / 'explanation_prompt.txt').write_text(V8_EXPLANATION_PROMPT, encoding='utf-8')

    def v83_apply_visual_fallback(result):
        result = copy.deepcopy(result)
        result['version'] = 'v8.3'
        result['visual_fallbacks'] = []
        if result['status'] != 'success':
            return result
        attrs = result['payload']['visual_attributes']
        target_available = attrs['target']['visual_information_available']
        recommended_available = attrs['recommended']['visual_information_available']
        explanation = result['explanation']
        if not target_available:
            explanation['diagnosis'] = '目前無法確認原始單品的完整外觀，因此暫時無法提供可靠的視覺穿搭分析。'
            result['visual_fallbacks'].append('diagnosis')
        if not recommended_available:
            explanation['recommendation'] = '目前無法可靠確認推薦單品的外觀，因此暫時無法提供具體的視覺替換理由。'
            result['visual_fallbacks'].append('recommendation')
        relation_map = {relation['partner_slot']: relation for relation in result['structured_relations']}
        for relation in explanation['pairwise_explanations']:
            slot = relation['partner_slot']
            context_available = attrs['context'][slot]['visual_information_available']
            if not all([target_available, recommended_available, context_available]):
                fallback_text = '目前的單品外觀資訊不足，無法可靠比較替換前後的視覺搭配差異。'
                relation['visual_explanation'] = fallback_text
                relation_map[slot]['visual_explanation'] = fallback_text
                result['visual_fallbacks'].append(slot)
        if result['visual_fallbacks']:
            explanation['uncertainty'] = '部分單品缺少可靠的視覺資訊，因此不對其實際搭配效果作進一步推測。'
        return result

    def generate_v83_explanation(case, group='E3'):
        raw_result = _v83_base_generator(case, group)
        result = v83_apply_visual_fallback(raw_result)
        payload_id = v8_config_hash(result['payload'])
        output_path = V8_GENERATION_DIR / 'processed' / group / f"{case['case_id']}_{payload_id}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        v8_save_json(output_path, result)
        return result

    generate_v8_explanation = generate_v83_explanation

    v8_development_results = []
    for case in tqdm(v8_dev_cases, desc='V8.3 Development Evaluation'):
        result = generate_v8_explanation(case, group='E3')
        v8_development_results.append(result)

    summary_rows = []
    for result in v8_development_results:
        summary_rows.append({
            'case_id': result['case_id'],
            'status': result['status'],
            'expected_relations': result['expected_relations'],
            'generated_relations': result['generated_relations'],
            'visual_fallbacks': result.get('visual_fallbacks', []),
            'validation_issues': result['validation_issues'],
            'elapsed_seconds': result['elapsed_seconds']
        })

    v8_development_df = pd.DataFrame(summary_rows)
    display(v8_development_df)
    valid_rate = v8_development_df['status'].eq('success').mean()
    print(f'Valid output rate: {valid_rate:.2%}')
    v8_save_json(V8_GENERATION_DIR / 'development_e3_results.json', v8_development_results)
    direction_labels = {'stronger': '搭配關係可能改善', 'weaker': '搭配關係可能減弱', 'similar': '搭配關係變化不明顯'}
    for result in v8_development_results:
        display(Markdown(f"# {result['case_id']}"))
        if result['status'] != 'success':
            print('Invalid output:', result['validation_issues'])
            continue
        explanation = result['explanation']
        attrs = result['payload']['visual_attributes']
        display(Markdown('### 原始穿搭分析\n\n' + explanation['diagnosis']))
        display(Markdown('### 替換推薦理由\n\n' + explanation['recommendation']))
        display(Markdown('### 詳細搭配關係'))
        for relation in result['structured_relations']:
            slot = relation['partner_slot']
            category = attrs['context'][slot]['category']
            direction = relation.get('model_direction')
            display(Markdown(f'**{slot} — {category}**'))
            if direction in direction_labels:
                display(Markdown('**模型預測：** ' + direction_labels[direction]))
            display(Markdown('**視覺觀察：** ' + relation['visual_explanation']))
        uncertainty = explanation.get('uncertainty', '')
        if uncertainty:
            display(Markdown('**注意事項：** ' + uncertainty))
        display(Markdown('---'))

    state.V8_EXPLANATION_PROMPT = V8_EXPLANATION_PROMPT
    state.V8_GENERATION_DIR = V8_GENERATION_DIR
    state.V8_GENERATION_RUN_ID = V8_GENERATION_RUN_ID
    state.build_v8_payload = build_v8_payload
    state.generate_v8_explanation = generate_v8_explanation
    state.v8_attribute_lookup = v8_attribute_lookup
    state.v8_generation_config = v8_generation_config
