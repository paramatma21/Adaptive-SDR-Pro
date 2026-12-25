"""Rectangular Gray QAM hard decisions using independent axis slicing."""
import numpy as np


def demodulate(samples, order):
    if not isinstance(order,int) or order<4 or order>4096 or order & (order-1):
        raise ValueError("invalid QAM order")
    x = np.asarray(samples,dtype=np.complex128)
    if x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("finite IQ vector required")
    k = order.bit_length()-1
    nx,ny = 1<<((k+1)//2),1<<(k//2)
    scale = np.sqrt((nx*nx+ny*ny-2)/3)
    i = np.clip(np.ceil((x.real*scale+nx-2)/2),0,nx-1).astype(np.int64)
    j = np.clip(np.ceil((x.imag*scale+ny-2)/2),0,ny-1).astype(np.int64)
    labels = (i^(i>>1))*ny+(j^(j>>1))
    return ((labels[:,None]>>np.arange(k-1,-1,-1))&1).astype(np.uint8).ravel()
