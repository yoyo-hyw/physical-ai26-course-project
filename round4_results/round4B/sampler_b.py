from pathlib import Path
import numpy as np
N,L,K=282,775,768
def plan(file):
    import duckdb
    q=duckdb.connect().execute('''select episode_index,frame_index,"index","observation.state",action,"object_position.blue_cup" from read_parquet(?) order by 1,2''',[str(file)]).fetchnumpy()
    e,t,idx,s,a,b=q.values()
    assert np.array_equal(e,np.repeat(np.arange(N),L)) and np.array_equal(t,np.tile(np.arange(L),N))
    assert np.array_equal(idx,np.arange(N*L))
    s,a,b=[np.stack(x).reshape(N,L,-1).astype(float) for x in (s,a,b)]
    assert all(np.isfinite(x).all() for x in (s,a,b))
    assert all(np.array_equal(np.flatnonzero(np.diff(x[:,7])),[314,654]) for x in a)
    v=np.max(abs(np.diff(s[:,:,:7],axis=1)),axis=2)*60
    g=abs(np.diff(s[:,:,7:].sum(2),axis=1))*1000
    slow=(v<.05)&(g<.1)
    def windows(x,n):return np.lib.stride_tricks.sliding_window_view(x,n,axis=1)
    # Anchor t has actions t-1 ... t+14. Only consider complete windows.
    quiet=windows(slow,15).all(-1)
    stable=np.linalg.norm(np.ptp(windows(b,16),axis=-1),axis=-1)<.001
    arm_cmd=np.max(np.ptp(windows(a[:,:,:7],16),axis=-1),axis=-1)<.01
    mask=np.zeros((N,K),bool)
    mask[:,1:761]=quiet&stable&arm_cmd
    t=np.arange(K)
    mask &= ((t>=171)&(t<285))|((t>=451)&(t<585))
    return mask
class Balanced:
    def __init__(self,base,mask,keep=.5,targeted=True):
        self.indices=np.asarray(base.indices).reshape(N,K)
        assert np.array_equal(self.indices,np.arange(N)[:,None]*L+np.arange(K))
        self.mask=mask
        assert mask.shape==(N,K) and mask.dtype==bool and 0<keep<=1
        self.keep=keep
        self.targeted=targeted
        self.shuffle=True
    def __len__(self):return N*K
    def draw(self,rng):
        picks=self.indices.copy()
        for row,m in zip(picks,self.mask):
            quiet=np.flatnonzero(m)
            count=int(round(len(quiet)*(1-self.keep)))
            if count:
                dst=rng.choice(quiet,count,replace=False)
                pool=np.r_[285:355,615:715] if self.targeted else np.flatnonzero(~m)
                src=rng.choice(pool,count,replace=False)
                row[dst]=row[src]
        return rng.permutation(picks.ravel())
    def __iter__(self):
        import torch
        seed=int(torch.randint(0,2**31-1,(1,)).item())
        return iter(self.draw(np.random.default_rng(seed)).tolist())
if __name__=='__main__':
    import sys,importlib.metadata
    from lerobot.scripts import lerobot_train as train
    assert importlib.metadata.version("lerobot")=="0.4.4"
    original=train.EpisodeAwareSampler
    def factory(*args,**kwargs):
        base=original(*args,**kwargs)
        mask=np.load(Path(__file__).with_name('quiet.npy'),allow_pickle=False)
        print('R4B baseline windows',len(base),'downweighted',int(mask.sum()),flush=True)
        return Balanced(base,mask)
    train.EpisodeAwareSampler=factory
    train.main()

