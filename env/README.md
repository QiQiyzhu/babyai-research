# Environment and installation

**Tested environment (main-v1):**

| item | value |
|---|---|
| Python | 3.11.18 |
| CUDA | 12.1 |
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| OS | Linux x86_64, glibc 2.41 |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8 GB |
| driver | 550.163.01 |
| cuDNN | 9.1 |

PyTorch and triton wheels are platform-specific. **Do not copy a venv between
Linux and Windows.** Install on each machine from
[`../requirements.txt`](../requirements.txt).

## Portable install

From the repository root:

```bash
# 1) torch/torchvision from the CUDA 12.1 index (Linux or Windows wheels)
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

# 2) the rest of the pins
python -m pip install -r requirements.txt
```

CPU-only:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Use Python 3.11.x (tested with 3.11.18). `requirements.txt` intentionally omits
`nvidia-*` and `triton`: torch's wheel metadata installs the correct
platform-specific dependencies. `torchvision` is pinned to match the recorded
environment; the study code does not import it.

Verify:

```bash
python - <<'PY'
import sys, torch, numpy, gymnasium, minigrid
print(sys.version.split()[0], torch.__version__, torch.version.cuda)
print(numpy.__version__, gymnasium.__version__, minigrid.__version__)
PY
```

## Exact Linux record (not portable)

* [`requirements.lock`](requirements.lock) — exact `pip freeze` of the Linux
  environment used for main-v1. It contains `torch==2.5.1+cu121`,
  `torchvision==0.20.1+cu121`, the `nvidia-*` CUDA wheels and `triton`; use it
  only on a matching Linux host.
* [`environment.yml`](environment.yml) — conda export of the same Linux
  environment:
  `conda env create -n babyai-bc -f env/environment.yml` (the `-n` overrides
  the recorded `prefix:`).
* [`versions.json`](versions.json) — package versions of the recorded
  environment.
* [`hardware.json`](hardware.json) — CPU, GPU, driver, CUDA, cuDNN.

## Hardware / versions

* CPU: 13th Gen Intel Core i7-13700H, 20 logical cores, 15.35 GB RAM.
* GPU: NVIDIA GeForce RTX 4060 Laptop, 8 GB, compute capability 8.9.
* Driver 550.163.01; CUDA 12.1; cuDNN 9.1; torch 2.5.1+cu121.
* The run manifest in [`../runs/main-v1/manifest.json`](../runs/main-v1/manifest.json)
  records the same fields for the exact run, plus the device actually used
  (train `cuda`, eval `cpu`).

## Notes

* `requirements.txt` is the portable install; it specifies Python 3.11.18,
  CUDA 12.1, PyTorch 2.5.1 and torchvision 0.20.1 in its header and pins.
* The exact Linux freeze includes the `+cu121` local versions and the
  `nvidia-*`/`triton` wheels; those are the packages that cannot be copied to
  Windows.
* A newer NVIDIA driver is backward compatible with the CUDA 12.1 wheels.
  For a different CUDA major version, install the matching torch/torchvision
  wheel and update the two pins.
