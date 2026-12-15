import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
import pytest
from opex.schema_transfer import native_type_bank


def test_native_schema_aliases_do_not_route_unsupported_types_silently():
    assert native_type_bank({'type':'int, optional'})==1
    assert native_type_bank({'type':'float'})==1
    assert native_type_bank({'type':'str, optional'})==2
    for value in ('List[int]','bool, optional','Tuple[float, float]'):
        with pytest.raises(ValueError):native_type_bank({'type':value})
