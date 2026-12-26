"""Reference binary polar transform and successive cancellation decoder."""
import numpy as np

class Polar:
    def __init__(self,n,information):
        if not isinstance(n,int) or n<2 or n&(n-1):
            raise ValueError("length must be a power of two")
        p=np.asarray(information)
        if p.ndim!=1 or not len(p) or not np.issubdtype(p.dtype,np.integer) or np.any(p<0) or np.any(p>=n) or len(np.unique(p))!=len(p):
            raise ValueError("invalid information indices")
        self.n=n
        self.information=np.sort(p)
        self.k=len(p)
        self.frozen=np.ones(n,dtype=bool)
        self.frozen[p]=False

    def encode(self,bits):
        x=np.asarray(bits)
        if x.shape!=(self.k,) or not np.isin(x,[0,1]).all():
            raise ValueError("invalid bits")
        u=np.zeros(self.n,dtype=np.uint8)
        u[self.information]=x
        return self._transform(u)

    @staticmethod
    def _transform(u):
        x=u.copy()
        step=1
        while step<len(x):
            v=x.reshape(-1,2*step)
            v[:,:step]^=v[:,step:]
            step*=2
        return x

    def decode(self,llr):
        a=np.asarray(llr,dtype=float)
        if a.shape!=(self.n,) or not np.isfinite(a).all():
            raise ValueError("invalid LLR")
        u=np.zeros(self.n,dtype=np.uint8)
        def visit(v,start):
            if len(v)==1:
                u[start]=int(not self.frozen[start] and v[0]<0)
                return u[start:start+1].copy()
            l,r=np.split(v,2)
            left=visit(np.sign(l)*np.sign(r)*np.minimum(abs(l),abs(r)),start)
            right=visit(r+(1-2*left.astype(float))*l,start+len(l))
            return np.concatenate((left^right,right))
        visit(np.clip(a,-1e6,1e6),0)
        return u[self.information]
