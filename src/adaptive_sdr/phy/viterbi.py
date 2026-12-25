"""Block Viterbi decoder: hard bits or soft LLR (positive favors zero)."""
import numpy as np
from .convolutional import trellis


def decode(observations,constraint=7,generators=(0o171,0o133),soft=False,terminated=True,initial_state=0):
    nxt,out=trellis(constraint,generators)
    x=np.asarray(observations,dtype=float)
    nstates,_,rate=out.shape
    if x.ndim!=1 or len(x)%rate or not np.isfinite(x).all() or (not soft and not np.isin(x,[0,1]).all()):
        raise ValueError("invalid observations")
    if not isinstance(initial_state,int) or not 0<=initial_state<nstates:
        raise ValueError("invalid initial state")
    x=x.reshape(-1,rate)
    if terminated and len(x)<constraint-1:
        raise ValueError("missing termination")
    metric=np.full(nstates,np.inf)
    metric[initial_state]=0
    prev=np.zeros((len(x),nstates),dtype=np.int32)
    decisions=np.zeros((len(x),nstates),dtype=np.uint8)
    states=np.arange(nstates)
    # Each next state has two predecessors in the feedforward trellis.
    b=states&1
    lo=states>>1
    hi=lo+nstates//2
    for i,row in enumerate(x):
        if soft:
            costs=np.sum(out*row,axis=-1)
        else:
            costs=np.sum(out!=row,axis=-1)
        a=metric[lo]+costs[lo,b]
        c=metric[hi]+costs[hi,b]
        choose=c<a
        prev[i]=np.where(choose,hi,lo)
        decisions[i]=b
        metric=np.minimum(a,c)
        metric-=np.min(metric)
    s=0 if terminated else int(np.argmin(metric))
    if not np.isfinite(metric[s]):
        raise ValueError("unreachable final state")
    bits=np.empty(len(x),dtype=np.uint8)
    for i in range(len(x)-1,-1,-1):
        bits[i]=decisions[i,s]
        s=prev[i,s]
    return bits[:-(constraint-1)] if terminated else bits
