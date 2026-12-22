"""產生圖文說明。"""


def run(state):
    from transformers import AutoProcessor
    from PIL import Image
    from PIL import ImageDraw
    from PIL import ImageFont
    from PIL import ImageOps
    from pathlib import Path
    from transformers import Qwen3VLForConditionalGeneration
    import config as cfg
    import gc
    import hashlib
    import json
    import pandas as pd
    import psutil
    import re
    import time
    import torch
    from tqdm.auto import tqdm

    BASE = state.BASE
    DEMO_EXPLANATION_ID = state.DEMO_EXPLANATION_ID
    DEMO_REPAIR_DIR = state.DEMO_REPAIR_DIR
    DEMO_ROOT = state.DEMO_ROOT
    PL_MODEL = state.PL_MODEL
    demo_current_outfit = state.demo_current_outfit
    demo_relation_changes_df = state.demo_relation_changes_df
    demo_repair_result = state.demo_repair_result
    demo_repaired_outfit = state.demo_repaired_outfit
    demo_selected_candidate = state.demo_selected_candidate
    display = state.display

    DEMO_V83_RUNTIME_READY = False
    assert demo_current_outfit is not None
    assert demo_selected_candidate is not None
    assert demo_repaired_outfit is not None

    # V8.3 Evidence-Guided Explanation Generation
    assert demo_repair_result is not None
    assert not demo_relation_changes_df.empty

    def demo_v83_read_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    DEMO_PROJECT_ROOT = DEMO_ROOT
    DEMO_V83_ATTRIBUTE_RUN_ID = hashlib.sha256((BASE / 'prompts/attributes.txt').read_bytes()).hexdigest()[:16]
    DEMO_V83_GENERATION_RUN_ID = DEMO_EXPLANATION_ID
    DEMO_V83_ATTRIBUTE_MAX_TOKENS = 320
    DEMO_V83_EXPLANATION_MAX_TOKENS = 1536
    DEMO_V83_ATTRIBUTE_PROMPT = (BASE / 'prompts' / 'attributes.txt').read_text(encoding='utf-8')
    DEMO_V83_EXPLANATION_PROMPT = (BASE / 'prompts' / 'explanation.txt').read_text(encoding='utf-8')
    DEMO_V83_MODE = 'vlm'
    DEMO_V83_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    DEMO_V83_DTYPE = torch.float16 if DEMO_V83_DEVICE.type == 'cuda' else torch.bfloat16
    gc.collect()
    available_ram = psutil.virtual_memory().available / 1024 ** 3
    try:
        memory_limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if memory_limit != 'max':
            memory_used = int(Path('/sys/fs/cgroup/memory.current').read_text().strip())
            available_ram = min(available_ram, (int(memory_limit) - memory_used) / 1024 ** 3)
    except (OSError, ValueError):
        pass

    print('\n========== Runtime Configuration ==========')
    print('Device:', DEMO_V83_DEVICE)
    print('Available RAM:', round(available_ram, 2), 'GB')
    print('Inference dtype:', DEMO_V83_DTYPE)
    print('Explanation mode:', DEMO_V83_MODE)
    DEMO_V83_QWEN_REVISION = cfg.QWEN_REVISION
    DEMO_V83_QWEN_SNAPSHOT = DEMO_PROJECT_ROOT / 'cache/huggingface/hub' / 'models--Qwen--Qwen3-VL-4B-Instruct' / 'snapshots' / DEMO_V83_QWEN_REVISION
    assert DEMO_V83_QWEN_SNAPSHOT.is_dir()
    if DEMO_V83_DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
        free_gpu, total_gpu = torch.cuda.mem_get_info()
        free_gpu_gb = free_gpu / 1024 ** 3
        print('Free GPU memory:', round(free_gpu_gb, 2), 'GB')
        if free_gpu_gb < 9:
            raise RuntimeError('GPU 記憶體不足以載入 Qwen3-VL-4B，請釋放不必要的模型或更換 GPU Runtime。')
    elif available_ram < 12:
        raise RuntimeError('CPU 可用記憶體不足，請使用 GPU 或高 RAM Runtime。')
    print('\n[LOADING] Qwen3-VL-4B-Instruct')
    demo_v83_processor = AutoProcessor.from_pretrained(str(DEMO_V83_QWEN_SNAPSHOT), local_files_only=True)
    demo_v83_model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(DEMO_V83_QWEN_SNAPSHOT),
        torch_dtype=DEMO_V83_DTYPE,
        device_map={'': 0 if DEMO_V83_DEVICE.type == 'cuda' else 'cpu'},
        low_cpu_mem_usage=True,
        attn_implementation='sdpa',
        local_files_only=True
    ).eval()
    demo_v83_model.requires_grad_(False)


    @torch.inference_mode()
    def demo_v83_generate(prompt, image=None, max_new_tokens=256):
        assert DEMO_V83_RUNTIME_READY, 'VLM runtime has not been initialized.'
        content = []
        if image is not None:
            content.append({'type': 'image', 'image': image})
        content.append({'type': 'text', 'text': prompt})
        messages = [{'role': 'user', 'content': content}]
        inputs = demo_v83_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt'
        ).to(demo_v83_model.device)
        start = time.perf_counter()
        generated_ids = demo_v83_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed_ids = [
            output_ids[len(input_ids):] for input_ids,
            output_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_text = demo_v83_processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        elapsed = time.perf_counter() - start
        del inputs
        del generated_ids
        del trimmed_ids
        return (raw_text, elapsed)

    DEMO_V83_RUNTIME_READY = True
    display(pd.DataFrame(
        [
            ['Version', 'V8.3'],
            ['Base Model', PL_MODEL],
            ['Repair Method', 'PL-CMR'],
            ['VLM', 'Qwen3-VL-4B-Instruct'],
            ['Device', str(DEMO_V83_DEVICE)],
            ['Precision', str(DEMO_V83_DTYPE)],
            ['Explanation Mode', 'VLM'],
            ['Available RAM', f'{available_ram:.2f} GB'],
            ['Attribute Run ID', DEMO_V83_ATTRIBUTE_RUN_ID],
            ['Generation Run ID', DEMO_V83_GENERATION_RUN_ID],
            ['Relation Coverage', 'All target relations']
        ],
        columns=['Setting', 'Value']
    ))

    DEMO_V83_EPS = 0.0001
    DEMO_V83_OUTPUT_DIR = Path(DEMO_REPAIR_DIR) / 'explanation' / 'v8_3'
    DEMO_V83_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_V83_ATTRIBUTE_CACHE = DEMO_V83_OUTPUT_DIR / 'attribute_cache'
    DEMO_V83_ATTRIBUTE_CACHE.mkdir(parents=True, exist_ok=True)

    def demo_v83_save_json(path, obj):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)

    def demo_v83_file_sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def demo_v83_hash(obj):
        return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()[:16]

    def demo_v83_parse_json(raw):
        text = raw.strip()
        text = re.sub('^```(?:json)?\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('\\s*```$', '', text)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError('Expected JSON object.')
        return parsed

    before_lookup = {record['slot']: record for record in demo_current_outfit['records']}
    after_lookup = {record['slot']: record for record in demo_repaired_outfit['records']}
    target_slot = demo_repair_result['target']['target_slot']
    assert set(before_lookup) == set(after_lookup)
    assert target_slot in before_lookup
    slots = sorted(before_lookup, key=lambda s: int(s[1:]))
    for slot in slots:
        if slot != target_slot:
            assert before_lookup[slot]['item_id'] == after_lookup[slot]['item_id']

    def demo_v83_build_comparison_image():
        n_items = len(slots)
        tile_width = min(240, 1600 // n_items)
        tile_height = 250
        width = n_items * tile_width
        row_height = tile_height + 65
        canvas = Image.new('RGB', (width, row_height * 2), 'white')
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
        except OSError:
            font = ImageFont.load_default()
        for row, (label, lookup) in enumerate([('BEFORE OUTFIT', before_lookup), ('AFTER OUTFIT', after_lookup)]):
            y = row * row_height
            draw.text((10, y + 5), label, fill='black', font=font)
            for col, slot in enumerate(slots):
                record = lookup[slot]
                x = col * tile_width
                draw.text((x + 8, y + 32), slot, fill='black', font=font)
                with Image.open(record['image_path']) as source:
                    image = ImageOps.contain(source.convert('RGB'), (tile_width - 12, tile_height - 12))
                canvas.paste(
                    image,
                    (x + (tile_width - image.width) // 2, y + 58 + (tile_height - image.height) // 2)
                )
        return canvas

    demo_v83_comparison_image = demo_v83_build_comparison_image()
    comparison_file = DEMO_V83_OUTPUT_DIR / 'comparison.png'
    demo_v83_comparison_image.save(comparison_file)
    print('Comparison:', comparison_file)

    def demo_v83_empty_attributes(record):
        return {
            'main_colors': [],
            'visual_notes': '',
            'category': str(record['category_name']),
            'visual_information_available': False
        }

    def demo_v83_extract_attributes(record):
        if DEMO_V83_MODE != 'vlm':
            return {
                'attributes': demo_v83_empty_attributes(record),
                'status': 'not_extracted',
                'source': 'model_only',
                'raw_response': '',
                'elapsed_seconds': 0.0
            }
        image_path = Path(record['image_path'])
        image_sha = demo_v83_file_sha(image_path)
        cache_id = demo_v83_hash({
            'image_sha256': image_sha,
            'category': str(record['category_name']),
            'attribute_run_id': DEMO_V83_ATTRIBUTE_RUN_ID,
            'device': str(DEMO_V83_DEVICE),
            'dtype': str(DEMO_V83_DTYPE)
        })
        cache_path = DEMO_V83_ATTRIBUTE_CACHE / f'{cache_id}.json'
        if cache_path.is_file():
            cached = demo_v83_read_json(cache_path)
            cached['source'] = 'cache'
            return cached
        with Image.open(image_path) as source:
            image = source.convert('RGB')
            image.thumbnail((448, 448))
        raw, elapsed = demo_v83_generate(
            prompt=DEMO_V83_ATTRIBUTE_PROMPT,
            image=image,
            max_new_tokens=DEMO_V83_ATTRIBUTE_MAX_TOKENS
        )
        attributes = demo_v83_empty_attributes(record)
        issues = []
        try:
            parsed = demo_v83_parse_json(raw)
            colors = parsed.get('main_colors', [])
            notes = parsed.get('visual_notes', '')
            if not isinstance(colors, list):
                raise ValueError('main_colors must be a list.')
            if not all((isinstance(color, str) for color in colors)):
                raise ValueError('Invalid color values.')
            if not isinstance(notes, str):
                raise ValueError('visual_notes must be a string.')
            colors = [color.strip() for color in colors if color.strip()]
            notes = notes.strip()
            attributes['main_colors'] = colors
            attributes['visual_notes'] = notes
            attributes['visual_information_available'] = bool(colors or notes)
            status = 'success' if attributes['visual_information_available'] else 'uncertain'
        except (ValueError, TypeError) as error:
            status = 'invalid'
            issues.append(str(error))
        result = {
            'attributes': attributes,
            'image_sha256': image_sha,
            'status': status,
            'source': 'new_vlm_inference',
            'validation_issues': issues,
            'raw_response': raw,
            'elapsed_seconds': elapsed
        }
        demo_v83_save_json(cache_path, result)
        return result

    attribute_results = {}
    for slot in tqdm(slots, desc='V8.3 Visual Attribute Extraction'):
        attribute_results[slot] = demo_v83_extract_attributes(before_lookup[slot])

    recommended_attribute_result = demo_v83_extract_attributes(after_lookup[target_slot])
    visual_attributes = {
        'target': attribute_results[target_slot]['attributes'],
        'recommended': recommended_attribute_result['attributes'],
        'context': {slot: result['attributes'] for slot, result in attribute_results.items() if slot != target_slot}
    }
    candidate = dict(demo_selected_candidate)

    def score_direction(before, after):
        difference = float(after) - float(before)
        if abs(difference) <= DEMO_V83_EPS:
            return 'unchanged'
        return 'increased' if difference > 0 else 'decreased'

    def relation_direction(gain):
        if gain > DEMO_V83_EPS:
            return 'stronger'
        if gain < -DEMO_V83_EPS:
            return 'weaker'
        return 'similar'

    model_evidence = [
        {
            'id': 'C',
            'metric': 'outfit_compatibility',
            'observed_change': score_direction(candidate['compat_before'], candidate['compat_after']),
            'interpretation': 'higher is better'
        },
        {
            'id': 'M',
            'metric': 'target_item_mismatch',
            'observed_change': score_direction(candidate['mid_before'], candidate['mid_after']),
            'interpretation': 'lower is better'
        }
    ]
    relations = []
    relation_numeric_evidence = []
    for row in demo_relation_changes_df.to_dict(orient='records'):
        slot = row['partner_slot']
        gain = float(row['relation_after']) - float(row['relation_before'])
        direction = relation_direction(gain)
        relations.append({'partner_slot': slot, 'evidence_id': f'R_{slot}', 'model_direction': direction})
        relation_numeric_evidence.append({
            'partner_slot': slot,
            'category': before_lookup[slot]['category_name'],
            'relation_before': float(row['relation_before']),
            'relation_after': float(row['relation_after']),
            'relation_gain': gain,
            'model_direction': direction
        })

    relations.sort(key=lambda r: int(r['partner_slot'][1:]))
    expected_slots = [slot for slot in slots if slot != target_slot]
    assert [relation['partner_slot'] for relation in relations] == expected_slots
    demo_v83_payload = {
        'target_slot': target_slot,
        'visual_attributes': visual_attributes,
        'model_evidence': model_evidence,
        'relations': relations
    }
    raw_response = ''
    elapsed_seconds = 0.0
    validation_issues = []
    visual_fallbacks = []
    explanation = None
    generation_status = 'model_only'
    if DEMO_V83_MODE == 'vlm':
        prompt = DEMO_V83_EXPLANATION_PROMPT + '\n\n【輸入資料】\n' + json.dumps(
            demo_v83_payload,
            ensure_ascii=False,
            indent=2
        )
        raw_response, elapsed_seconds = demo_v83_generate(
            prompt=prompt,
            image=demo_v83_comparison_image,
            max_new_tokens=DEMO_V83_EXPLANATION_MAX_TOKENS
        )
        try:
            parsed = demo_v83_parse_json(raw_response)
            for field in ['diagnosis', 'recommendation']:
                value = parsed.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f'Invalid field: {field}')
            pairwise = parsed.get('pairwise_explanations')
            if not isinstance(pairwise, list):
                raise ValueError('Invalid pairwise explanations.')
            generated_slots = []
            for relation in pairwise:
                slot = relation['partner_slot']
                text = relation['visual_explanation']
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f'Empty explanation: {slot}')
                generated_slots.append(slot)
            if sorted(generated_slots) != sorted(expected_slots):
                raise ValueError('Pairwise relation coverage mismatch.')
            if not isinstance(parsed.get('uncertainty', ''), str):
                raise ValueError('Invalid uncertainty field.')
            explanation = parsed
            generation_status = 'success'
        except (ValueError, TypeError, KeyError) as error:
            validation_issues.append(str(error))
            generation_status = 'invalid'

    if generation_status == 'success':
        target_available = visual_attributes['target']['visual_information_available']
        recommended_available = visual_attributes['recommended']['visual_information_available']
        if not target_available:
            explanation['diagnosis'] = '目前無法確認原始單品的完整外觀，因此暫時無法提供可靠的視覺穿搭分析。'
            visual_fallbacks.append('diagnosis')
        if not recommended_available:
            explanation['recommendation'] = '目前無法可靠確認推薦單品的外觀，因此暫時無法提供具體的視覺替換理由。'
            visual_fallbacks.append('recommendation')
        for relation in explanation['pairwise_explanations']:
            slot = relation['partner_slot']
            context_available = visual_attributes['context'][slot]['visual_information_available']
            if not all([target_available, recommended_available, context_available]):
                relation['visual_explanation'] = '目前的單品外觀資訊不足，無法可靠比較替換前後的視覺搭配差異。'
                visual_fallbacks.append(slot)
        if visual_fallbacks:
            explanation['uncertainty'] = '部分單品缺少可靠的視覺資訊，因此不對其實際搭配效果作進一步推測。'

    visual_relation_lookup = {}
    if generation_status == 'success':
        visual_relation_lookup = {relation['partner_slot']: relation['visual_explanation'] for relation in explanation['pairwise_explanations']}

    structured_relations = []
    for relation in relation_numeric_evidence:
        slot = relation['partner_slot']
        structured_relations.append({
            **relation,
            'visual_explanation': visual_relation_lookup.get(slot),
            'visual_fallback': slot in visual_fallbacks
        })

    structured_relations.sort(key=lambda r: int(r['partner_slot'][1:]))
    CATEGORY_ZH = {
        'bag': '包款',
        'purse': '包款',
        'tote': '托特包',
        'backpack': '後背包',
        'clutch': '手拿包',
        'heels': '高跟鞋',
        'sandals': '涼鞋',
        'flats': '平底鞋',
        'booties': '短靴',
        'boots': '靴子',
        'closed shoes': '包鞋',
        'top': '上衣',
        'tank': '無袖上衣',
        'tshirt': 'T 恤',
        'shirt': '襯衫',
        'sweater': '毛衣',
        'turtleneck sweater': '高領毛衣',
        'skirt': '裙子',
        'dress': '連衣裙',
        'pant': '褲子',
        'pants': '褲子',
        'jeans': '牛仔褲',
        'shorts': '短褲',
        'sweatpants': '休閒褲',
        'parka': '外套',
        'jacket': '夾克',
        'coat': '大衣',
        'bracelet': '手環',
        'earrings': '耳環',
        'necklace': '項鍊',
        'belt': '腰帶',
        'scarf': '絲巾',
        'sunglasses': '太陽眼鏡'
    }
    DIRECTION_ZH = {'stronger': '搭配關係可能改善', 'weaker': '搭配關係可能減弱', 'similar': '搭配關係變化不明顯'}

    def demo_category_zh(category):
        return CATEGORY_ZH.get(str(category).lower(), str(category))

    def demo_describe_item(attributes):
        colors = attributes.get('main_colors', [])
        category = demo_category_zh(attributes['category'])
        return '與'.join(colors) + category

    print(str('# 穿搭改善建議'))
    print(str('**原本單品：** ' + demo_describe_item(visual_attributes['target']) + '\n\n**推薦替換：** ' + demo_describe_item(visual_attributes['recommended'])))
    if generation_status == 'success':
        print(str('### 原始穿搭分析\n\n' + explanation['diagnosis']))
        print(str('### 替換推薦理由\n\n' + explanation['recommendation']))
    else:
        print(str('> 目前僅提供模型預測結果，未取得有效的 VLM 視覺分析。'))

    print(str('### 預測改善情況'))
    prediction_df = pd.DataFrame([
        {'指標': '整體相容性', '替換前': float(candidate['compat_before']), '替換後': float(candidate['compat_after'])},
        {'指標': '目標單品不相容風險', '替換前': float(candidate['mid_before']), '替換後': float(candidate['mid_after'])},
        {'指標': '目標單品平均局部關係', '替換前': float(candidate['relation_before']), '替換後': float(candidate['relation_after'])}
    ])
    display(prediction_df.round(4))
    print(str('### 詳細搭配關係'))
    for relation in structured_relations:
        category = demo_category_zh(relation['category'])
        slot = relation['partner_slot']
        print(str(f'**與{category}的搭配（{slot}）**'))
        print(str('**模型預測：** ' + DIRECTION_ZH[relation['model_direction']]))
        if relation['visual_explanation']:
            print(str('**視覺觀察：** ' + relation['visual_explanation']))

    if generation_status == 'success':
        uncertainty = explanation.get('uncertainty', '')
        if uncertainty:
            print(str('**注意事項：** ' + uncertainty))

    print(str('*以上為模型預測及可用的視覺分析，不代表客觀審美判斷，實際搭配效果仍取決於個人偏好。*'))
    demo_v83_application_result = {
        'version': 'v8.3_application',
        'generation_run_id': DEMO_V83_GENERATION_RUN_ID,
        'attribute_run_id': DEMO_V83_ATTRIBUTE_RUN_ID,
        'device': str(DEMO_V83_DEVICE),
        'dtype': str(DEMO_V83_DTYPE),
        'mode': DEMO_V83_MODE,
        'generation_status': generation_status,
        'payload': demo_v83_payload,
        'explanation': explanation,
        'structured_relations': structured_relations,
        'prediction_summary': prediction_df.to_dict(orient='records'),
        'visual_fallbacks': visual_fallbacks,
        'validation_issues': validation_issues,
        'attribute_results': attribute_results,
        'recommended_attribute_result': recommended_attribute_result,
        'raw_response': raw_response,
        'elapsed_seconds': elapsed_seconds
    }
    application_id = demo_v83_hash({
        'payload': demo_v83_payload,
        'relations': structured_relations,
        'mode': DEMO_V83_MODE,
        'device': str(DEMO_V83_DEVICE),
        'dtype': str(DEMO_V83_DTYPE),
        'raw_response': raw_response
    })
    output_path = DEMO_V83_OUTPUT_DIR / f'v83_application_{application_id}.json'
    demo_v83_save_json(output_path, demo_v83_application_result)
    print('\n========== V8.3 Application Summary ==========')
    print('Mode:', DEMO_V83_MODE)
    print('Device:', DEMO_V83_DEVICE)
    print('Generation status:', generation_status)
    print('Expected relations:', len(expected_slots))
    print('Generated visual relations:', len(visual_relation_lookup))
    print('Visual fallbacks:', visual_fallbacks)
    print('Validation issues:', validation_issues)
    print('Explanation inference time:', round(elapsed_seconds, 2), 'seconds')
    print('Output:', output_path)

