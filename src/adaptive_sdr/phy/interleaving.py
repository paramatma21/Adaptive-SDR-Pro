"""Reversible block and seeded permutation interleavers."""
import numpy as np

class Interleaver:
    def __init__(self, permutation):
        p=np.asarray(permutation)
        if p.ndim!=1 or not len(p) or not np.issubdtype(p.dtype,np.integer) or not np.array_equal(np.sort(p),np.arange(len(p))):
            raise ValueError("invalid permutation")
        self.permutation=p.astype(np.intp,copy=True)
        self.inverse=np.argsort(self.permutation)
        self.permutation.flags.writeable=False
        self.inverse.flags.writeable=False

    @classmethod
    def block(cls,rows,columns):
        if not isinstance(rows,int) or not isinstance(columns,int) or rows<1 or columns<1:
            raise ValueError("positive integer dimensions required")
        return cls(np.arange(rows*columns).reshape(rows,columns).T.ravel())

    @classmethod
    def random(cls,length,seed):
        if not isinstance(length,int) or length<1:
            raise ValueError("positive integer length required")
        return cls(np.random.default_rng(seed).permutation(length))

    def _apply(self,data,p):
        x=np.asarray(data)
        if x.ndim<1 or x.shape[-1]!=len(p):
            raise ValueError("last dimension must match interleaver length")
        return np.take(x,p,axis=-1)

    def interleave(self,data):
        return self._apply(data,self.permutation)

    def deinterleave(self,data):
        return self._apply(data,self.inverse)
