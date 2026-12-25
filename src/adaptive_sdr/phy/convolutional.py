"""Binary feedforward convolutional encoding with optional termination."""
import numpy as np


def trellis(constraint=7,generators=(0o171,0o133)):
    if not isinstance(constraint,int) or not 2<=constraint<=10:
        raise ValueError("invalid constraint length")
    generators=tuple(generators)
    if not generators or any(not isinstance(g,int) or not 0<g<(1<<constraint) for g in generators):
        raise ValueError("invalid generators")
    states=1<<(constraint-1)
    nxt=np.empty((states,2),dtype=np.int32)
    out=np.empty((states,2,len(generators)),dtype=np.uint8)
    for s in range(states):
        for b in (0,1):
            reg=(s<<1)|b
            nxt[s,b]=reg&(states-1)
            out[s,b]=[(reg&g).bit_count()%2 for g in generators]
    return nxt,out


def encode(bits,constraint=7,generators=(0o171,0o133),terminate=True,initial_state=0):
    x=np.asarray(bits)
    if x.ndim!=1 or not np.isin(x,[0,1]).all():
        raise ValueError("binary vector required")
    nxt,out=trellis(constraint,generators)
    if not isinstance(initial_state,int) or not 0<=initial_state<len(nxt):
        raise ValueError("invalid initial state")
    if terminate:
        x=np.r_[x,np.zeros(constraint-1,dtype=np.uint8)]
    y=np.empty((len(x),out.shape[-1]),dtype=np.uint8)
    s=initial_state
    for i,b in enumerate(x.astype(int)):
        y[i]=out[s,b]
        s=int(nxt[s,b])
    return y.ravel(),s
