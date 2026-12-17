"""Download the exact wheels this project needs, from any machine with a good PyPI link.

Usage (on the machine with the fast connection):

    python3 fetch_wheels.py wheels

then upload the directory:

    scp -r wheels <server>:/tmp/romkin_2400011325/wheels

The server-side installer picks the directory up automatically.
"""

import json
import os
import sys
import urllib.request

PKGS = [
    "jax==0.10.2",
    "jaxlib==0.10.2",
    "jax-cuda12-plugin==0.10.2",
    "jax-cuda12-pjrt==0.10.2",
    "ml-dtypes==0.7.0",
    "numpy==2.4.6",
    "scipy==1.17.1",
    "opt-einsum==3.4.0",
    "nvidia-cublas-cu12==12.9.3.13",
    "nvidia-cuda-cccl-cu12==12.9.27",
    "nvidia-cuda-cupti-cu12==12.9.79",
    "nvidia-cuda-nvcc-cu12==12.9.86",
    "nvidia-cuda-nvrtc-cu12==12.9.86",
    "nvidia-cuda-runtime-cu12==12.9.79",
    "nvidia-cudnn-cu12==9.29.0.40",
    "nvidia-cufft-cu12==11.4.1.4",
    "nvidia-cusolver-cu12==11.7.5.82",
    "nvidia-cusparse-cu12==12.5.10.65",
    "nvidia-nccl-cu12==2.32.7",
    "nvidia-nvjitlink-cu12==12.9.86",
    "nvidia-nvshmem-cu12==3.9.1",
    "matplotlib",
    "pyyaml",
    "pandas",
    "optax",
    "pytest",
    "polyscope",
]


def want(filename):
    if not filename.endswith(".whl"):
        return False
    if "manylinux" not in filename or "x86_64" not in filename:
        return False
    return ("cp311" in filename or "py3-none" in filename or "abi3" in filename)


def resolve(name, version):
    url = f"https://pypi.org/pypi/{name}/{version}/json" if version else \
        f"https://pypi.org/pypi/{name}/json"
    with urllib.request.urlopen(url, timeout=60) as fh:
        data = json.load(fh)
    files = data["urls"] if version else data["info"]["urls"] if "info" in data else data["urls"]
    if not version:
        files = data["urls"]
    for f in files:
        if want(f["filename"]):
            return f["url"], f["filename"]
    return None, None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "wheels"
    os.makedirs(out, exist_ok=True)
    total = 0
    for spec in PKGS:
        name, _, version = spec.partition("==")
        url, fname = resolve(name, version or None)
        if url is None:
            print(f"MISSING {spec}")
            continue
        dst = os.path.join(out, fname)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"have    {fname}")
            continue
        print(f"fetch   {fname}", flush=True)
        with urllib.request.urlopen(url, timeout=600) as src, open(dst, "wb") as fh:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        total += os.path.getsize(dst)
    print(f"\ndone, {total / 2**30:.2f} GiB downloaded into {out}/")


if __name__ == "__main__":
    main()
