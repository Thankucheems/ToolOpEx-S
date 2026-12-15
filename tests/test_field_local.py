import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
from opex.field_local_probe import assemble,target_prompt


def test_assembly_uses_no_answers_and_rejects_repairs():
    result,errors=assemble({'x':'{"x": 7}','y':'{"y": "abc"}'})
    assert result=={'x':7,'y':'abc'} and not errors
    for text in ('{"x": 7 / 100}','{"x": 7, "other": 9}','{"x": 1,"x":2}','answer: {"x":7}','{}'):
        result,errors=assemble({'x':text,'y':'{"y":3}'})
        assert result is None and 'x' in errors
    assert target_prompt('schema\nJSON:','x').endswith('parameter "x".\nJSON:')
