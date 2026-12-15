import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from select_constant_lr import choose


def test_calib_selection_ignores_dev_and_breaks_tie_by_lr():
    candidates=[dict(calib_n=144,calib_correct=120,lr=3e-5,dev_correct=144),
                dict(calib_n=144,calib_correct=130,lr=9e-6,dev_correct=1),
                dict(calib_n=144,calib_correct=130,lr=3e-6,dev_correct=0)]
    assert choose(candidates) is candidates[2]
    for row in candidates:row['dev_correct']=0
    assert choose(candidates) is candidates[2]
