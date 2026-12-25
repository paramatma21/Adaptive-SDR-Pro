"""Binary systematic sparse parity-check code and normalized min-sum decoder."""
import numpy as np

class LDPC:
    def __init__(self,checks):
        h=np.asarray(checks)
        if h.ndim!=2 or not np.isin(h,[0,1]).all():
            raise ValueError("binary matrix required")
        m,n=h.shape
        if not 0<m<n or not np.array_equal(h[:,n-m:],np.eye(m)) or np.any(h.sum(axis=1)<2) or np.any(h.sum(axis=0)==0):
            raise ValueError("require H=[A|I] with nonempty checks and columns")
        self.h=h.astype(np.uint8)
        self.k=n-m
        self.n=n
        self.edges=[np.flatnonzero(row) for row in self.h]

    def encode(self,bits):
        x=np.asarray(bits)
        if x.shape!=(self.k,) or not np.isin(x,[0,1]).all():
            raise ValueError("invalid bits")
        x=x.astype(np.uint8)
        return np.r_[x,(self.h[:,:self.k]@x)%2]

    def syndrome(self,bits):
        return (self.h@bits)%2

    def decode(self,llr,iterations=30,scale=0.8):
        x=np.asarray(llr,dtype=float)
        if x.shape!=(self.n,) or not np.isfinite(x).all() or not isinstance(iterations,int) or iterations<1 or not 0<scale<=1:
            raise ValueError("invalid decoder input")
        x=np.clip(x,-100,100)
        q=[x[e].copy() for e in self.edges]
        for i in range(1,iterations+1):
            r=[]
            for v in q:
                signs=np.where(v<0,-1.,1.)
                mag=np.abs(v)
                j=int(np.argmin(mag))
                mins=np.full(len(v),mag[j])
                mins[j]=np.partition(mag,1)[1]
                r.append(scale*np.prod(signs)*signs*mins)
            post=x.copy()
            for e,v in zip(self.edges,r):
                post[e]+=v
            bits=(post<0).astype(np.uint8)
            if not self.syndrome(bits).any():
                return bits[:self.k],True,i
            q=[post[e]-v for e,v in zip(self.edges,r)]
        return bits[:self.k],False,iterations

def reference_code():
    a=np.array([[1,1,0,1],[1,0,1,1],[0,1,1,1],[1,1,1,0]],dtype=np.uint8)
    return LDPC(np.column_stack((a,np.eye(4,dtype=np.uint8))))
