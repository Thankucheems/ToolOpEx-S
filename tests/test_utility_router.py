import torch
from opex.utility_router import choose_threshold,policy_counts


def test_selection_uses_downstream_gain_and_prefers_fewer_activations():
    base=torch.tensor([True,False,True,False]);adapted=torch.tensor([False,True,True,False])
    score=torch.tensor([0.1,0.8,0.3,0.05])
    key,choice=choose_threshold(score,base,adapted,3)
    assert choice['counts']['correct']==3 and choice['counts']['harms']==0
    assert choice['counts']['activated']==1 and choice['threshold']==0.6


def test_utility_ties_select_always_off_without_inventing_improvement():
    base=torch.tensor([True,False]);adapted=base.clone()
    _,choice=choose_threshold(torch.tensor([0.9,0.1]),base,adapted,1)
    assert choice['threshold']==2.0 and choice['counts']['activated']==0
    assert policy_counts(torch.ones(2,dtype=torch.bool),base,adapted)['correct']==1
