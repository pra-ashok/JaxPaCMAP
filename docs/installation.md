# Installation

Use Python 3.10 or newer. Download or clone the source, open a terminal in the project directory and create a virtual environment. This keeps the package's dependencies separate from other projects.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. The installation command uses the local source directory.

Check that the package imports:

```python
import jax
from jax_pacmap import PaCMAP

print(jax.devices())
print(PaCMAP(random_state=42))
```

`jax.devices()` lists the devices available to JAX. A CPU is enough for the [first embedding](quickstart.md).

## Optional dependencies

Install only the extra dependencies needed for your task:

| Extra | Purpose | Command |
| --- | --- | --- |
| `examples` | Draw the example figures | `python3 -m pip install '.[examples]'` |
| `ann` | Use approximate neighbours for larger inputs | `python3 -m pip install '.[ann]'` |
| `benchmark` | Compare with the pinned PaCMAP 0.8.0 implementation | `python3 -m pip install '.[benchmark]'` |
| `docs` | Preview and build this documentation | `python3 -m pip install '.[docs]'` |

The reference comparison depends on Annoy, which may need a C++ compiler during
installation. JaxPaCMAP itself does not require Annoy.

## Accelerator support

Choose one hardware extra for each environment. These extras install JAX with
the corresponding backend dependencies. A plain `pip install .` remains enough
for CPU use, including the CPU on an Apple silicon Mac.

| Extra | Backend | Requirements |
| --- | --- | --- |
| `cuda`, `cuda12` | CUDA 12 | Linux and a compatible NVIDIA driver; JAX 0.4.30 or newer |
| `cuda13` | CUDA 13 | Linux and a compatible NVIDIA driver; JAX 0.7.2 or newer, requiring Python 3.11 or newer |
| `rocm`, `rocm7` | ROCm 7 | Linux, a supported AMD GPU and AMD's ROCm 7 package index; JAX 0.12.1 or newer, requiring Python 3.12 or newer |
| `rocm10` | ROCm 10 | Linux, a supported AMD GPU and AMD's ROCm 10 package index; JAX 0.12.1 or newer, requiring Python 3.12 or newer |
| `tpu` | Google Cloud TPU | A TPU VM; JAX installs its matching TPU runtime |
| `intel` | Intel oneAPI | Linux, a supported Intel GPU and its compute driver; JAX 0.12.1 or newer, requiring Python 3.12 or newer |
| `apple` | Apple Metal | macOS 14.4 or newer and compatible hardware; pins JAX/jaxlib 0.4.34 with jax-metal 0.1.1, with wheels for Python 3.10–3.13 |

The generic names have fixed meanings here: `cuda` selects CUDA 12, and `rocm`
selects ROCm 7. Use an explicit version when sharing an installation command.

### NVIDIA GPUs

Install either CUDA 12 or CUDA 13 support:

```bash
python3 -m pip install '.[cuda12]'
```

Or, on a machine that supports CUDA 13:

```bash
python3 -m pip install '.[cuda13]'
```

JAX installs the matching CUDA libraries through pip. The NVIDIA driver must
already be installed. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
for supported GPUs and driver versions. On a managed cluster with a working
JAX installation, install the base package into that environment instead.

### AMD GPUs

ROCm runtime wheels also need AMD's package index. The index is supplied on
the command line because a Python package extra cannot configure pip indexes.

For ROCm 7:

```bash
python3 -m pip install '.[rocm7]' --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```

For ROCm 10:

```bash
python3 -m pip install '.[rocm10]' --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

These extras include runtime libraries and kernels for all supported GPU
architectures. The [JAX ROCm guide](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux)
also describes smaller, architecture-specific installations and installations
using an existing system ROCm runtime. Install those JAX environments first,
then use the base JaxPaCMAP installation.

### Google Cloud TPU

Run this inside a TPU VM:

```bash
python3 -m pip install '.[tpu]'
```

JAX selects its compatible TPU runtime, including `libtpu` in current releases.
There is no need to choose a separate runtime version manually. See the
[JAX TPU guide](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu).

### Intel GPUs

Install the Intel GPU compute driver first, then run:

```bash
python3 -m pip install '.[intel]'
```

This selects `jax[oneapi]`, which installs the matching oneAPI plugin and
runtime dependencies. Intel GPU support is experimental. Follow the
[JAX Intel GPU guide](https://docs.jax.dev/en/latest/installation.html#intel-gpu)
for supported hardware and driver setup.

### Apple GPUs

Use a separate environment with Python 3.10–3.13 on a compatible Mac:

```bash
python3 -m pip install '.[apple]'
```

This extra pins JAX and jaxlib to 0.4.34 and jax-metal to 0.1.1. The versions
match the minimum combination listed by the
[Metal plugin](https://pypi.org/project/jax-metal/0.1.1/), rather than allowing
pip to combine Metal with an unrelated newer JAX release. Follow
[Apple's setup guide](https://developer.apple.com/metal/jax/) for macOS,
hardware and Xcode command-line tool requirements.

Metal support is experimental and has not been tested with JaxPaCMAP. Use the
default `device=None` or a device object from `jax.devices()` to select it.

### Check the installation

After installing a backend, check `jax.devices()` again to confirm that the
intended device is visible. The [device guide](performance.md) explains device
selection and which parts of a fit still run on the CPU. The recorded project
benchmarks cover CPU execution; these extras do not establish hardware testing
for the other backends.
