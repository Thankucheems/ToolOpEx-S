import json
import torch
from opex.train_scope import evaluate_scope
from opex import engine


def test_scope_calibration_rejects_extracted_correct_but_non_strict_json(tmp_path,monkeypatch):
    texts=iter(['{"z":3}','```json\n{"z":3}\n```'])
    monkeypatch.setattr(engine,'generate',lambda *a,**kw:dict(text=next(texts),terminated=True))
    item=dict(query_id='a',schema_fields=['x','z'],supervision_field_index=1,answer=json.dumps({'z':3}),operation='subtract',target_prefix_fields=(1,))
    counts=evaluate_scope(torch.nn.Identity(),None,[item,dict(item,query_id='b')],tmp_path/'calib.jsonl')
    assert counts['all']['n']==2 and counts['all']['strict_correct']==1
