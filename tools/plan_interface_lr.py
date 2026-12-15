import json
from remote_control import ROOT,REMOTE

source=ROOT/'output/R19_INTERFACE_TRAIN_20261208/PLAN.json';old=json.loads(source.read_text())
jobs=[]
for original in old['jobs']:
    args=list(original['args']);i=args.index('--lr');assert args[i+1]=='3e-5';args[i+1]='3e-6'
    jobs.append(dict(original,args=args))
name='R21_INTERFACE_LR_20261208'
plan=dict(root=REMOTE,run_id=name,gpus=old['gpus'],minimum_free_mib=16000,jobs=jobs,paired_data=old['paired_data'],
          purpose='CALIB-only tenfold lower LR for all interface/group/seed cells; selection by three-seed CALIB sum per interface/group',
          comparator='R19_INTERFACE_TRAIN_20261208',learning_rates=[3e-5,3e-6],selection_tie='lower learning rate')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
