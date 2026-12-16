import json,re,sys,shutil
from pathlib import Path
d=Path(sys.argv[1])
f=re.findall(r'per-episode log written to (outputs/rollout/\d+-\d+\.jsonl)',(d/'eval.log').read_text(errors='replace'))[-1]
shutil.copyfile(f,d/'rollout.jsonl')
def load(path):
 h,*rows=map(json.loads,Path(path).read_text().splitlines())
 assert len(rows)==50 and [x['episode'] for x in rows]==list(range(50))
 assert h['seed']==42 and h['num_envs']==4
 return h,rows
a,x=load('round3_results/reroll/20261214-133514.jsonl')
b,y=load(f)
same=a['eval_sha256']==b['eval_sha256'] and all(i['factors']==j['factors'] for i,j in zip(x,y))
def wins(rows):return {i['episode'] for i in rows if i['status']=='succeeded'}
u,v=wins(x),wins(y)
r=dict(v3=len(u),v4b=len(v),episodes=50,matched=same)
if same:r.update(gained=sorted(v-u),lost=sorted(u-v))
(d/'summary.json').write_text(json.dumps(r,indent=2))
print(r)

