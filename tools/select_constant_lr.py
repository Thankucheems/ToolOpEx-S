"""Freeze a CALIB-only choice before preparing selected-adapter DEV evaluation."""
import hashlib
import json
from pathlib import Path
from remote_control import ROOT,REMOTE,MODEL,OLD


def choose(candidates):
    assert candidates and len({r['calib_n'] for r in candidates})==1
    return max(candidates,key=lambda r:(r['calib_correct'],-r['lr']))


def main():
    name='R11_CALIB_LR_20261208';root=ROOT/'output'/name
    selections={};jobs=[]
    for group in ('semantic','shared','shuffled'):
        candidates=[]
        reference=ROOT/'output/R8_CONSTANT_20261208/recovered/R8_CONSTANT_20261208'/group
        order=json.loads((reference/'ORDER.json').read_text())
        reference_loaded=json.loads((reference/'LOADED.json').read_text())
        for parent,arm,lr in [('R8_CONSTANT_20261208',group,3e-5),(name,group+'_lr3e6',3e-6),(name,group+'_lr9e6',9e-6)]:
            folder=ROOT/'output'/parent/'recovered'/parent/arm
            loaded=json.loads((folder/'LOADED.json').read_text())
            result=json.loads((folder/'READOUT.json').read_text())
            assert loaded['args']['lr']==lr and loaded['args']['grouping']==group and loaded['args']['seed']==20261208
            assert loaded['base_sha256']==reference_loaded['base_sha256'] and loaded['manifest']==reference_loaded['manifest']
            assert json.loads((folder/'CONSTANT_GAINS.json').read_text())==json.loads((reference/'CONSTANT_GAINS.json').read_text())
            assert loaded['trainable_parameters']==(3072 if group=='shared' else 9216)
            assert json.loads((folder/'ORDER.json').read_text())==order
            assert result['steps']==432 and result['validation'][-1]['step']==432
            if parent==name:
                assert result['dev_evaluated'] is False and result['final']=={} and result['baseline']=={}
                assert not (folder/'FINAL_DEV.jsonl').exists()
            score=result['validation'][-1]['scores']['planned']
            candidates.append(dict(parent=parent,arm=arm,lr=lr,calib_n=score['n'],calib_correct=score['raw_typed_exact'],
                  checkpoint_sha256=result['checkpoint_sha256']['checkpoint_432.pt'],
                  calib_prediction_sha256=hashlib.sha256((folder/'CALIB_STEP432.jsonl').read_bytes()).hexdigest()))
        selected=choose(candidates)
        selections[group]=dict(candidates=candidates,selected=selected,reuse_existing_dev=selected['parent']=='R8_CONSTANT_20261208')
        if selected['parent']!=name:continue
        jobs.append(dict(name=group,gpu=['1','0'][len(jobs)%2],module='opex.eval_controlled_adapter',args=[
              '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
              '--experts',REMOTE+'/runs/'+selected['parent']+'/'+selected['arm']+'/checkpoint_432.pt',
              '--data',loaded['args']['data'],
              '--composition-data',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl']))
    selection=dict(rule='FINAL step432 CALIB raw_typed_exact max; lower learning rate tie',groups=selections,
                   limitation='Exploratory follow-up to observed DEV failure, not a fresh confirmation set')
    path=root/'SELECTION.json';assert not path.exists(),'Do not overwrite a frozen selection'
    path.write_text(json.dumps(selection,indent=2),encoding='utf-8')
    plan=dict(root=REMOTE,run_id='R11_SELECTED_20261208',gpus=sorted({j['gpu'] for j in jobs}),minimum_free_mib=16000,
              jobs=jobs,selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),purpose='Evaluate previously frozen CALIB-only LR selection')
    (ROOT/'output/R0_ENVIRONMENT/R11_SELECTED_20261208_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(dict(selected={g:r['selected'] for g,r in selections.items()},new_evaluation_jobs=len(jobs)),indent=2))


if __name__=='__main__':main()
