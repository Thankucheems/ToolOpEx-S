import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
import pytest
from opex.train_controlled import assignments


def test_type_routing_needs_no_operations_request_or_answers():
    row={'tool':{'parameters':{'x':{'type':'number'},'y':{'type':'string'},'z':{'type':'integer'}}}}
    assert assignments(row,['y','x','z'],'type')==[2,1,1]
    row.update(operation='copy_number',operations_by_field={'x':'date_iso','y':'add','z':'lowercase'},arguments={'x':999})
    assert assignments(row,['y','x','z'],'type')==[2,1,1]
    row['tool']['parameters']['x']['type']='boolean'
    with pytest.raises(KeyError):assignments(row,['x'],'type')


def test_existing_grouping_contracts_remain_distinct():
    row={'operations_by_field':{'a':'copy_number','b':'subtract','c':'percent','d':'lowercase'}}
    fields=['a','b','c','d']
    assert assignments(row,fields,'semantic')==[0,1,1,2]
    assert assignments(row,fields,'shuffled')==[1,0,2,1]
    assert assignments(row,fields,'shared')==[0,0,0,0]
