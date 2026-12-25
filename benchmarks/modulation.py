"""Compare reference CPU, axis-sliced CPU and optional CUDA hard decisions."""
import argparse
import json
from time import perf_counter
import numpy as np
from adaptive_sdr.phy.constellation import qam
from adaptive_sdr.phy.fast_qam import demodulate


def run(order,n,gpu=False):
    c = qam(order)
    rng = np.random.default_rng(42)
    b = rng.integers(0,2,n*c.bits_per_symbol,dtype=np.uint8)
    x = c.modulate(b)+0.03*(rng.normal(size=n)+1j*rng.normal(size=n))
    result = {"order":order,"symbols":n}
    t = perf_counter()
    expected = c.demodulate(x)
    result["reference_cpu_symbols_s"] = n/(perf_counter()-t)
    t = perf_counter()
    actual = demodulate(x,order)
    result["sliced_cpu_symbols_s"] = n/(perf_counter()-t)
    np.testing.assert_array_equal(actual,expected)
    if gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        k = c.bits_per_symbol
        nx,ny = 1<<((k+1)//2),1<<(k//2)
        scale = np.sqrt((nx*nx+ny*ny-2)/3)
        torch.empty(1,device="cuda")
        torch.cuda.synchronize()
        t = perf_counter()
        z = torch.as_tensor(x,device="cuda")
        i = torch.ceil((z.real*scale+nx-2)/2).clamp(0,nx-1).long()
        j = torch.ceil((z.imag*scale+ny-2)/2).clamp(0,ny-1).long()
        labels = (i^(i>>1))*ny+(j^(j>>1))
        bits = ((labels[:,None]>>torch.arange(k-1,-1,-1,device="cuda"))&1).byte().flatten().cpu().numpy()
        torch.cuda.synchronize()
        result["cuda_end_to_end_symbols_s"] = n/(perf_counter()-t)
        np.testing.assert_array_equal(bits,expected)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--symbols",type=int,default=20000)
    p.add_argument("--gpu",action="store_true")
    a = p.parse_args()
    for order in (16,64,256,1024,4096):
        print(json.dumps(run(order,a.symbols,a.gpu)),flush=True)
