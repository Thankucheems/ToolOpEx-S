from opex.utility_labels import strict_correct,pilot_rows


def test_utility_labels_require_strict_typed_single_key():
    assert strict_correct('{"x":3}', 'x', 3)
    assert not strict_correct('{"x":"3"}', 'x', 3)
    assert not strict_correct('{"x":true}', 'x', 1)
    assert not strict_correct('```json\n{"x":3}\n```', 'x', 3)
    assert not strict_correct('{"x":3,"y":4}', 'x', 3)
    assert not strict_correct('{"x":2+1}', 'x', 3)


def test_pilot_selection_is_subtype_coverage_in_source_order():
    rows=[{'query_id':str(i),'demand_subtype':s} for i,s in enumerate(['a','b','a','c'])]
    assert [r['query_id'] for r in pilot_rows(rows)]==['0','1','3']
