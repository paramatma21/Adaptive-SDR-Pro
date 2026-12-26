"""Optional batched FFT acceleration; CPU remains the reference backend."""
import time
import numpy as np

def transform(samples,inverse=False,backend="cpu"):
    x=np.asarray(samples,dtype=np.complex128)
    if x.ndim<1 or x.shape[-1]==0 or not np.isfinite(x).all():
        raise ValueError("invalid FFT input")
    if backend=="cpu":
        fn=np.fft.ifft if inverse else np.fft.fft
        return fn(x,axis=-1,norm="ortho")
    if backend!="cuda":
        raise ValueError("unknown backend")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    with torch.no_grad():
        t=torch.as_tensor(np.ascontiguousarray(x),device="cuda")
        fn=torch.fft.ifft if inverse else torch.fft.fft
        return fn(t,dim=-1,norm="ortho").cpu().numpy()

def benchmark(samples,backend="cpu",repeats=5):
    """Median end-to-end seconds, including host/device transfers."""
    if not isinstance(repeats,int) or repeats<1:
        raise ValueError("invalid repeat count")
    transform(samples,backend=backend)
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        transform(samples,backend=backend)
        times.append(time.perf_counter()-start)
    return float(np.median(times))

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--cuda",action="store_true")
    args=p.parse_args()
    rng=np.random.default_rng(42)
    for batch in (1,64,1024):
        x=rng.normal(size=(batch,1024))+1j*rng.normal(size=(batch,1024))
        cpu=benchmark(x)
        print(f"batch={batch} CPU={cpu*1000:.3f} ms")
        if args.cuda:
            np.testing.assert_allclose(transform(x,backend="cuda"),transform(x),atol=1e-10,rtol=1e-10)
            gpu=benchmark(x,"cuda")
            print(f"CUDA={gpu*1000:.3f} ms speedup={cpu/gpu:.3f}x")

if __name__=="__main__":
    main()
