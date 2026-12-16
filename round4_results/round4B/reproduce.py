import csv,sys
from sampler_b import *
from lerobot.datasets.sampler import EpisodeAwareSampler
base=EpisodeAwareSampler(np.arange(N)*L,(np.arange(N)+1)*L,drop_n_last_frames=7,shuffle=True)
m=plan(sys.argv[1])
np.save('./quiet.npy',m)
print(m.sum(),m[:,:315].sum(),m.sum(1).min(),m.sum(1).max())
with open('./sampling.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['targeted','keep','sampled','quiet','quiet_pct','unique','protected_grasp_release','max_repeat'])
 for target,keep in [(False,1),(False,.5),(True,.75),(True,.5),(True,.25)]:
  sampler=Balanced(base,m,keep,target)
  hits=np.zeros((N,K),int)
  for i in range(6):
   x=sampler.draw(np.random.default_rng(1000+i))
   h=np.bincount(x,minlength=N*L).reshape(N,L)
   assert not h[:,K:].any() and np.all(h.sum(1)==K) and h.max()<=2
   h=h[:,:K]
   assert (h[~m]>=1).all()
   hits+=h
  r=[target,keep,hits.sum(),hits[m].sum(),round(100*hits[m].sum()/hits.sum(),3),(hits>0).sum(),hits[:,285:355].sum()+hits[:,615:715].sum(),hits.max()]
  print(r);w.writerow(r)


