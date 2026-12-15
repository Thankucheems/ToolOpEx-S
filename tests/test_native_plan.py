import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
from opex.native_field_plan import inference_raw,native_plan_bank


def test_native_target_input_is_independent_of_gold_values_and_gold_keys():
    row=dict(query_id='q',family_id='f',query='Set x to 4.',tool={'name':'tool','parameters':{
        'x':{'type':'int','description':'numeric output'},'y':{'type':'str','default':'abc'}}},arguments={'x':4})
    first=inference_raw(row,None,'x')
    second=inference_raw(dict(row,arguments={'y':'secret','unknown':999}),None,'x')
    assert first==second
    assert first['answer']=='{}' and first['fields']==[] and first['labels']=={}
    assert 'secret' not in first['prompt'] and 'unknown' not in first['prompt']


def test_native_route_uses_only_type_and_falls_back_for_untrained_types():
    for group in ('semantic','shared','type'):
        assert native_plan_bank({'type':'int, optional'},group,True)==(0 if group=='shared' else 1)
        assert native_plan_bank({'type':'str'},group,True)==(0 if group=='shared' else 2)
        for kind in ('bool, optional','List[int]','Tuple[float, float]'):
            assert native_plan_bank({'type':kind},group,True)==-1
    assert native_plan_bank({'type':'List[int]'},'shared',False)==0
