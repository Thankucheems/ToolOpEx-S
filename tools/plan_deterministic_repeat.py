import json
from remote_control import ROOT

source=ROOT/'output/R32_BACKWARD_REPEAT_20261208/PLAN.json';plan=json.loads(source.read_text())
name='R32_DETERMINISTIC_REPEAT_20261208';plan['run_id']=name
for job in plan['jobs']:job['args']+=['--deterministic']
plan['purpose']='Enable deterministic algorithms plus CUBLAS workspace before CUDA init; repeat default and math attention gradients with identical inputs on two GPUs'
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
