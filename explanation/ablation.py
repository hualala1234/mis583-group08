"""比較E0至E3。"""


def run(state):
    from IPython.display import display
    import hashlib
    import pandas as pd
    from tqdm.auto import tqdm

    V8_ATTRIBUTE_DIR = state.V8_ATTRIBUTE_DIR
    V8_EXPLANATION_PROMPT = state.V8_EXPLANATION_PROMPT
    V8_GENERATION_DIR = state.V8_GENERATION_DIR
    V8_GENERATION_RUN_ID = state.V8_GENERATION_RUN_ID
    V8_ITEM_IDS = state.V8_ITEM_IDS
    build_v8_payload = state.build_v8_payload
    generate_v8_explanation = state.generate_v8_explanation
    shared_read_json = state.shared_read_json
    shared_sha256 = state.shared_sha256
    v8_attribute_lookup = state.v8_attribute_lookup
    v8_config_hash = state.v8_config_hash
    v8_dev_cases = state.v8_dev_cases
    v8_eval_cases = state.v8_eval_cases
    v8_generation_config = state.v8_generation_config
    v8_save_json = state.v8_save_json

    # Evidence Ablation
    assert v8_generation_config['version'] == 'v8_3_category_aware_multimodal'
    assert getattr(build_v8_payload, '_is_v83', False)
    assert v8_config_hash(v8_generation_config) == V8_GENERATION_RUN_ID
    assert hashlib.sha256(V8_EXPLANATION_PROMPT.encode('utf-8')).hexdigest() == v8_generation_config['prompt_sha256']
    assert len(v8_dev_cases) == 5
    assert len(v8_eval_cases) == 20
    required_item_ids = {str(item_id) for item_id in V8_ITEM_IDS}
    assert required_item_ids.issubset(set(v8_attribute_lookup.keys()))
    assert required_item_ids
    V8_ATTRIBUTE_SCOPE = 'all'
    V8_ATTRIBUTE_LOOKUP_PATH = V8_ATTRIBUTE_DIR / 'all_attribute_lookup.json'
    if V8_ATTRIBUTE_LOOKUP_PATH.exists():
        assert shared_read_json(V8_ATTRIBUTE_LOOKUP_PATH) == v8_attribute_lookup
    else:
        v8_save_json(V8_ATTRIBUTE_LOOKUP_PATH, v8_attribute_lookup)

    V8_EVAL_GROUPS = ['E0', 'E1', 'E2', 'E3']
    V8_FORMAL_DIR = V8_GENERATION_DIR / 'formal_evaluation'
    V8_FORMAL_DIR.mkdir(parents=True, exist_ok=True)
    payload_manifest = []
    identical_e1_e2 = 0
    for case in v8_eval_cases:
        payloads = {group: build_v8_payload(case, group) for group in V8_EVAL_GROUPS}
        reference = payloads['E0']
        expected_slots = [relation['partner_slot'] for relation in reference['relations']]
        for group, payload in payloads.items():
            assert payload['visual_attributes'] == reference['visual_attributes']
            assert payload['target_slot'] == reference['target_slot']
            assert [relation['partner_slot'] for relation in payload['relations']] == expected_slots
            evidence_ids = {evidence['id'] for evidence in payload.get('model_evidence', [])}
            if group == 'E0':
                assert not evidence_ids
            else:
                assert evidence_ids == {'C', 'M'}
            for relation in payload['relations']:
                if group == 'E3':
                    assert 'model_direction' in relation
                    assert 'evidence_id' in relation
                else:
                    assert 'model_direction' not in relation
                    assert 'evidence_id' not in relation
            payload_manifest.append({
                'case_id': case['case_id'],
                'group': group,
                'payload_id': v8_config_hash(payload),
                'expected_relations': len(expected_slots)
            })
        if payloads['E1']['model_evidence'] == payloads['E2']['model_evidence']:
            identical_e1_e2 += 1

    assert len(payload_manifest) == 80
    formal_config = {
        'version': 'v8.3',
        'generation_run_id': V8_GENERATION_RUN_ID,
        'evaluation_scope': 'validation',
        'n_cases': len(v8_eval_cases),
        'groups': V8_EVAL_GROUPS,
        'expected_generations': 80,
        'attribute_lookup_sha256': shared_sha256(V8_ATTRIBUTE_LOOKUP_PATH),
        'case_ids': [case['case_id'] for case in v8_eval_cases],
        'payload_manifest': payload_manifest
    }
    formal_config_path = V8_FORMAL_DIR / 'formal_config.json'
    if formal_config_path.exists():
        assert shared_read_json(formal_config_path) == formal_config
    else:
        v8_save_json(formal_config_path, formal_config)

    display(pd.DataFrame(
        [
            ['E0', True, False, False, False],
            ['E1', True, True, True, False],
            ['E2', True, True, True, False],
            ['E3', True, True, True, True]
        ],
        columns=['Group', 'Visual Information', 'Compatibility', 'MID', 'Pairwise Relation']
    ))
    print('\n========== Formal Evaluation Setup ==========')
    print('Version: V8.3')
    print('Evaluation cases:', len(v8_eval_cases))
    print('Total generations:', len(payload_manifest))
    print('Generation Run ID:', V8_GENERATION_RUN_ID)
    print('Identical E1/E2 qualitative evidence:', f'{identical_e1_e2}/20')
    print('Output:', V8_FORMAL_DIR)
    formal_config = shared_read_json(V8_FORMAL_DIR / 'formal_config.json')
    assert formal_config['generation_run_id'] == V8_GENERATION_RUN_ID
    expected_payload_ids = {(record['case_id'], record['group']): record['payload_id'] for record in formal_config['payload_manifest']}
    v8_formal_results = []
    tasks = [(case, group) for case in v8_eval_cases for group in V8_EVAL_GROUPS]
    assert len(tasks) == 80
    for case, group in tqdm(tasks, desc='V8.3 Evidence Ablation'):
        payload = build_v8_payload(case, group)
        assert v8_config_hash(payload) == expected_payload_ids[case['case_id'], group]
        result = generate_v8_explanation(case, group=group)
        assert v8_config_hash(result['payload']) == expected_payload_ids[case['case_id'], group]
        v8_formal_results.append(result)

    assert len(v8_formal_results) == 80
    v8_save_json(V8_FORMAL_DIR / 'formal_results.json', v8_formal_results)
    rows = []
    for result in v8_formal_results:
        success = result['status'] == 'success'
        fallbacks = result.get('visual_fallbacks', [])
        relation_fallbacks = [slot for slot in fallbacks if slot.startswith('S')]
        rows.append({
            'case_id': result['case_id'],
            'group': result['group'],
            'status': result['status'],
            'valid': success,
            'expected_relations': result['expected_relations'],
            'generated_relations': result['generated_relations'],
            'visual_fallback_relations': len(relation_fallbacks),
            'nonfallback_relations': result['expected_relations'] - len(relation_fallbacks) if success else 0,
            'validation_issues': result['validation_issues'],
            'elapsed_seconds': result['elapsed_seconds']
        })

    v8_formal_df = pd.DataFrame(rows)
    v8_formal_df.to_csv(V8_FORMAL_DIR / 'formal_generation_summary.csv', index=False, encoding='utf-8-sig')
    v8_ablation_summary = v8_formal_df.groupby('group').agg(
        cases=('case_id', 'count'),
        valid_outputs=('valid', 'sum'),
        valid_output_rate=('valid', 'mean'),
        expected_relations=('expected_relations', 'sum'),
        generated_relations=('generated_relations', 'sum'),
        visual_fallback_relations=('visual_fallback_relations', 'sum'),
        nonfallback_relations=('nonfallback_relations', 'sum'),
        mean_inference_seconds=('elapsed_seconds', 'mean')
    ).reset_index()
    v8_ablation_summary['relation_coverage'] = v8_ablation_summary['generated_relations'] / v8_ablation_summary['expected_relations']
    v8_ablation_summary['nonfallback_coverage'] = v8_ablation_summary['nonfallback_relations'] / v8_ablation_summary['expected_relations']
    display(v8_ablation_summary.round(4))
    v8_ablation_summary.to_csv(V8_FORMAL_DIR / 'ablation_summary.csv', index=False)
    print('\n========== Formal Evaluation Completed ==========')
    print('Total results:', len(v8_formal_results))
    print('Output:', V8_FORMAL_DIR)

