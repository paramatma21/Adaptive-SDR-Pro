"""End-to-end CPU/CUDA timing including host-device transfers."""
import argparse
import json
import time
import numpy as np
from adaptive_sdr.phy.fast_sync import correct_cpu,correct_cuda,flat_cpu,flat_cuda


def measure(fn,n):
    fn()
    times=[]
    for _ in range(5):
        t=time.perf_counter()
        fn()
        times.append(time.perf_counter()-t)
    return n/float(np.median(times))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",action="store_true")
    args=p.parse_args()
    for n in (4096,65536,1048576):
        rng=np.random.default_rng(42)
        x=rng.normal(size=n)+1j*rng.normal(size=n)
        for name,cpu,gpu in (
            ("frequency",lambda:correct_cpu(x,4e6,1234),lambda:correct_cuda(x,4e6,1234)),
            ("equalization",lambda:flat_cpu(x,0.3+0.2j,0.01),lambda:flat_cuda(x,0.3+0.2j,0.01))):
            row={"operation":name,"samples":n,"cpu_samples_s":measure(cpu,n)}
            if args.gpu:
                np.testing.assert_allclose(gpu(),cpu(),atol=1e-9)
                row["cuda_end_to_end_samples_s"]=measure(gpu,n)
            print(json.dumps(row))


if __name__=="__main__":
    main()
