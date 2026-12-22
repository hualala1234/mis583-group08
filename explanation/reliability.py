"""分析生成可靠度。"""


def run(state):
    from IPython.display import display
    import json
    import pandas as pd

    V8_GENERATION_DIR = state.V8_GENERATION_DIR

    # Generation Reliability Analysis
    V8_FORMAL_DIR = V8_GENERATION_DIR / 'formal_evaluation'
    RESULT_PATH = V8_FORMAL_DIR / 'formal_results.json'

    v8_formal_results = json.loads(RESULT_PATH.read_text(encoding='utf-8'))
    assert len(v8_formal_results) == 80
    groups = ['E0', 'E1', 'E2', 'E3']
    result_lookup = {(result['case_id'], result['group']): result for result in v8_formal_results}
    assert len(result_lookup) == 80
    case_ids = sorted({result['case_id'] for result in v8_formal_results})
    assert len(case_ids) == 20
    assert set(result_lookup) == {(case_id, group) for case_id in case_ids for group in groups}
    reliability_rows = []
    for result in v8_formal_results:
        fallbacks = result.get('visual_fallbacks', [])
        expected_slots = {relation['partner_slot'] for relation in result['payload']['relations']}
        success = result['status'] == 'success'
        actual_slots = {relation['partner_slot'] for relation in result.get('structured_relations', []) if relation.get('visual_explanation', '').strip()} if success else set()
        valid_slots = actual_slots & expected_slots
        fallback_slots = valid_slots & set(fallbacks)
        reliability_rows.append({
            'case_id': result['case_id'],
            'group': result['group'],
            'valid': success,
            'expected_relations': len(expected_slots),
            'covered_relations': len(valid_slots),
            'fallback_relations': len(fallback_slots),
            'nonfallback_relations': len(valid_slots - fallback_slots),
            'fallback_case': bool(fallbacks),
            'inference_seconds': result['elapsed_seconds']
        })

    reliability_df = pd.DataFrame(reliability_rows)
    reliability_summary = reliability_df.groupby('group').agg(
        cases=('case_id', 'count'),
        valid_output_rate=('valid', 'mean'),
        expected_relations=('expected_relations', 'sum'),
        covered_relations=('covered_relations', 'sum'),
        fallback_relations=('fallback_relations', 'sum'),
        nonfallback_relations=('nonfallback_relations', 'sum'),
        fallback_cases=('fallback_case', 'sum'),
        mean_inference_seconds=('inference_seconds', 'mean')
    ).reset_index()
    reliability_summary['relation_coverage'] = reliability_summary['covered_relations'] / reliability_summary['expected_relations']
    reliability_summary['visual_fallback_rate'] = reliability_summary['fallback_relations'] / reliability_summary['expected_relations']
    reliability_summary['nonfallback_coverage'] = reliability_summary['nonfallback_relations'] / reliability_summary['expected_relations']
    print('\n========== Generation Reliability ==========')
    display(reliability_summary.round(4))
    fallback_rows = []
    for result in v8_formal_results:
        fallbacks = result.get('visual_fallbacks', [])
        if fallbacks:
            fallback_rows.append({
                'case_id': result['case_id'],
                'group': result['group'],
                'fallback_fields': fallbacks
            })

    fallback_df = pd.DataFrame(fallback_rows, columns=['case_id', 'group', 'fallback_fields'])
    print('\n========== Visual Fallback Cases ==========')
    display(fallback_df)
    evidence_rows = []
    for case_id in case_ids:
        e1 = result_lookup[case_id, 'E1']
        e2 = result_lookup[case_id, 'E2']
        e1_evidence = e1['payload']['model_evidence']
        e2_evidence = e2['payload']['model_evidence']
        evidence_rows.append({
            'case_id': case_id,
            'E1_evidence': e1_evidence,
            'E2_evidence': e2_evidence,
            'identical_evidence': e1_evidence == e2_evidence,
            'identical_payload': e1['payload'] == e2['payload']
        })

    evidence_df = pd.DataFrame(evidence_rows)
    print('\n========== E1 / E2 Evidence Comparison ==========')
    display(evidence_df[['case_id', 'identical_evidence', 'identical_payload']])
    print('Identical evidence cases:', evidence_df['identical_evidence'].sum(), '/', len(evidence_df))

    def normalize_text(text):
        return ''.join(str(text).split())

    comparisons = [('E0', 'E1'), ('E1', 'E2'), ('E2', 'E3'), ('E0', 'E3')]
    text_rows = []
    for case_id in case_ids:
        for group_a, group_b in comparisons:
            result_a = result_lookup[case_id, group_a]
            result_b = result_lookup[case_id, group_b]
            if not all([result_a['status'] == 'success', result_b['status'] == 'success']):
                continue
            exp_a = result_a['explanation']
            exp_b = result_b['explanation']
            fallback_a = set(result_a.get('visual_fallbacks', []))
            fallback_b = set(result_b.get('visual_fallbacks', []))
            relations_a = {relation['partner_slot']: relation['visual_explanation'] for relation in result_a['structured_relations']}
            relations_b = {relation['partner_slot']: relation['visual_explanation'] for relation in result_b['structured_relations']}
            common_slots = (set(relations_a) & set(relations_b)) - fallback_a - fallback_b
            changed_relations = sum((normalize_text(relations_a[slot]) != normalize_text(relations_b[slot]) for slot in common_slots))
            text_rows.append({
                'case_id': case_id,
                'comparison': f'{group_a} vs {group_b}',
                'diagnosis_changed': normalize_text(exp_a['diagnosis']) != normalize_text(exp_b['diagnosis']),
                'recommendation_changed': normalize_text(exp_a['recommendation']) != normalize_text(exp_b['recommendation']),
                'comparable_relations': len(common_slots),
                'changed_relations': changed_relations
            })

    text_comparison_df = pd.DataFrame(text_rows)
    text_summary = text_comparison_df.groupby('comparison').agg(
        cases=('case_id', 'count'),
        diagnosis_change_rate=('diagnosis_changed', 'mean'),
        recommendation_change_rate=('recommendation_changed', 'mean'),
        comparable_relations=('comparable_relations', 'sum'),
        changed_relations=('changed_relations', 'sum')
    ).reset_index()
    text_summary['relation_text_change_rate'] = text_summary['changed_relations'] / text_summary['comparable_relations']
    print('\n========== Explanation Text Comparison ==========')
    display(text_summary.round(4))
    ANALYSIS_DIR = V8_FORMAL_DIR / 'reliability_analysis'
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        'generation_reliability': reliability_summary,
        'visual_fallback_cases': fallback_df,
        'e1_e2_evidence_comparison': evidence_df,
        'explanation_text_comparison': text_comparison_df,
        'explanation_text_summary': text_summary
    }
    for name, df in tables.items():
        df.to_csv(ANALYSIS_DIR / f'{name}.csv', index=False, encoding='utf-8-sig')

    print('\nOutput:', ANALYSIS_DIR)

