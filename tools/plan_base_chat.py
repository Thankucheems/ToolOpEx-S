import json
from remote_control import ROOT

old=json.loads((ROOT/'output/R28_TEXT_BASELINE_20261208/PLAN.json').read_text());jobs=[]
for job in old['jobs']:
    args=list(job['args']);index=args.index('--replay-mode');assert args[index+1] in ('shared','target_shared');del args[index:index+2]
    jobs.append(dict(job,module='opex.base_chat_probe',args=args))
name='R29_BASE_CHAT_20261208';plan=dict(old,run_id=name,jobs=jobs,
    purpose='Bare 3B vs inherited LoRA and raw vs model-native chat template; no prefix/copy; bare logits exact check and eight legacy no-prefix replays per panel; explicit official EOS set for new modes')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
