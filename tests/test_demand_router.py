import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
from opex.demand_router import feature_raw,compatible_bank


def test_demand_features_ignore_gold_and_supervision_metadata():
    row=dict(query_id='q',family_id='f',query='Search for Mixed Case.',tool=dict(name='tool',parameters={
        'x':dict(type='str',description='Search phrase'),'y':dict(type='int',description='Limit')}),
        arguments={'x':'Mixed Case'},demand_class=0,demand_subtype='text',operation='lowercase')
    a=feature_raw(row,None,'x')
    b=feature_raw(dict(row,arguments={'y':999,'secret':'hidden'},demand_class=2,demand_subtype='other',operation='subtract'),None,'x')
    assert a==b and a['answer']=='{}' and not a['labels'] and not a['fields']
    assert 'hidden' not in a['prompt'] and 'secret' not in a['prompt']


def test_demand_compatibility_never_maps_no_adapter_to_copy_expert():
    for kind in ('str','int','bool','List[int]'):
        assert compatible_bank(0,{'type':kind})==-1
    assert compatible_bank(1,{'type':'int, optional'})==1
    assert compatible_bank(2,{'type':'str'})==2
    assert compatible_bank(1,{'type':'str'})==-1
    assert compatible_bank(2,{'type':'int'})==-1
    assert compatible_bank(2,{'type':'List[str]'})==-1
