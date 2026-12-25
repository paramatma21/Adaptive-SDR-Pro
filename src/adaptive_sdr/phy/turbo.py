"""Unterminated parallel concatenated RSC turbo reference, max-log MAP."""
import numpy as np

def _perm(p,n):
    p=np.asarray(p)
    if p.shape!=(n,) or not np.issubdtype(p.dtype,np.integer) or not np.array_equal(np.sort(p),np.arange(n)):
        raise ValueError("invalid interleaver")
    return p

def _transition(s,b):
    a=s&1
    c=(s>>1)&1
    f=b^a^c
    return ((a<<1)|f),f^c

def _parity(x):
    s=0
    y=np.empty(len(x),dtype=np.uint8)
    for i,b in enumerate(x):
        s,y[i]=_transition(s,int(b))
    return y

def encode(bits,permutation):
    x=np.asarray(bits)
    if x.ndim!=1 or not len(x) or not np.isin(x,[0,1]).all():
        raise ValueError("invalid bits")
    x=x.astype(np.uint8)
    p=_perm(permutation,len(x))
    return np.column_stack((x,_parity(x),_parity(x[p]))).ravel()

def _map(sys,par,prior):
    n=len(sys)
    alpha=np.full((n+1,4),-np.inf)
    beta=np.zeros((n+1,4))
    alpha[0,0]=0
    gamma=np.empty((n,4,2))
    for s in range(4):
        for b in range(2):
            _,q=_transition(s,b)
            gamma[:,s,b]=0.5*((1-2*b)*(sys+prior)+(1-2*q)*par)
    for i in range(n):
        for s in range(4):
            for b in range(2):
                t,_=_transition(s,b)
                alpha[i+1,t]=max(alpha[i+1,t],alpha[i,s]+gamma[i,s,b])
        alpha[i+1]-=max(alpha[i+1])
    for i in range(n-1,-1,-1):
        for s in range(4):
            beta[i,s]=max(gamma[i,s,b]+beta[i+1,_transition(s,b)[0]] for b in range(2))
        beta[i]-=max(beta[i])
    llr=np.empty(n)
    for i in range(n):
        scores=[max(alpha[i,s]+gamma[i,s,b]+beta[i+1,_transition(s,b)[0]] for s in range(4)) for b in range(2)]
        llr[i]=scores[0]-scores[1]
    return llr,np.clip(llr-sys-prior,-50,50)

def decode(llr,permutation,iterations=6):
    x=np.asarray(llr,dtype=float)
    if x.ndim!=1 or not len(x) or len(x)%3 or not np.isfinite(x).all() or not isinstance(iterations,int) or iterations<1:
        raise ValueError("invalid LLR or iterations")
    sys,p1,p2=np.clip(x.reshape(-1,3),-50,50).T
    p=_perm(permutation,len(sys))
    prior=np.zeros(len(sys))
    for _ in range(iterations):
        _,e1=_map(sys,p1,prior)
        post,e2=_map(sys[p],p2,e1[p])
        prior[p]=e2
    result=np.empty(len(sys),dtype=np.uint8)
    result[p]=post<0
    return result
