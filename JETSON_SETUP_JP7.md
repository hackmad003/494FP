# Jetson Setup — JetPack 7.x (CUDA 13.0, Python 3.12)

Use this guide if your machine runs **JetPack 7.x** (L4T R38.x).

| Detail | Value |
|--------|-------|
| JetPack | 7.1 |
| L4T | R38.4.0 |
| CUDA | 13.0 |
| Python | 3.12 |
| Known hosts | `athor01.evl.uic.edu` (Jetson Thor) |

> **Wrong JetPack version?** Run `head -1 /etc/nv_tegra_release`. If you see `R35` (JetPack 5.x), use [JETSON_SETUP_JP5.md](JETSON_SE>

---

## Step 1: Verify Your Environment

```bash
head -1 /etc/nv_tegra_release
# Expected: # R38 (release), REVISION: 4.0 ...

python3 --version
# Expected: Python 3.12.x

dpkg -l | grep nvidia-jetpack
# Expected: nvidia-jetpack  7.1 ...
```

---

## Step 2: Verify CUDA Is Available

CUDA comes pre-installed with JetPack. Verify:

```bash
nvcc --version
# Should show: Cuda compilation tools, release 13.0
```

If `nvcc` is not found, add CUDA to your PATH:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

Also set the matplotlib backend for SSH sessions (prevents noisy display warnings):

```bash
export MPLBACKEND=Agg
```

**Add all three lines to your `~/.bashrc`** to persist across sessions:

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export MPLBACKEND=Agg' >> ~/.bashrc
source ~/.bashrc
```

> **Note:** `/usr/local/cuda/version.txt` does not exist on JetPack 7.x. Always use `nvcc --version` to check CUDA.

---

## Step 3: Create Virtual Environment and Install PyTorch

NVIDIA provides pre-built PyTorch wheels for JetPack 7.x via the [Jetson AI Lab pip index](https://pypi.jetson-ai-lab.io/sbsa/cu130):

```bash
cd ~/pumpwatchgpu                     # your project directory
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install --upgrade pip

# Install the NVIDIA PyTorch wheel for JetPack 7.x
pip install --no-cache-dir torch --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130
```

> **Do NOT run** plain `pip install torch`. The default PyPI wheel is for x86 and will not have CUDA support on Jetson (ARM64).

---

## Step 4: Install Other Requirements

```bash
source .venv/bin/activate

# numpy, pandas, and matplotlib are usually available via --system-site-packages.
# If any are missing:
pip install numpy pandas matplotlib
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
```

---

## Step 5: Verify the Installation

```bash
source .venv/bin/activate
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version:    {torch.version.cuda}')
    print(f'GPU device:      {torch.cuda.get_device_name(0)}')
    x = torch.randn(10, 10, device='cuda')
    y = x @ x.T
    print(f'GPU smoke test:  PASSED (result shape: {y.shape})')
else:
    print('WARNING: CUDA is NOT available!')
    print('The benchmark requires GPU. Check troubleshooting below.')
```

**Expected output (JetPack 7.x):**

```
PyTorch version: 2.9.1
CUDA available:  True
CUDA version:    13.0
GPU device:      NVIDIA Thor
GPU smoke test:  PASSED (result shape: torch.Size([10, 10]))
```

---

## Troubleshooting

> **No sudo access?** Students do not have sudo on these machines. Any step below that shows `sudo` requires your instructor to run i>

1. **CUDA available is False — check your groups:** Run `groups` — you must be in both `video` and `render`. If `render` is missing, >

2. **CUDA available is False — check your torch wheel:** You may have installed the PyPI x86 wheel instead of the NVIDIA Jetson wheel>

   ```bash
   pip uninstall torch
   pip install --no-cache-dir torch --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130
   ```

3. **CUDA available is False — check your PATH:** See Step 2.

4. **`libopenblas.so.0: cannot open shared object file`:** Ask your instructor to run: `sudo apt-get install -y libopenblas-dev`

5. **"No module named torch":** Make sure your venv is activated: `source .venv/bin/activate`. If torch is still missing, repeat Step>

6. **"CUDA out of memory":** Jetson shares RAM between CPU and GPU. Close other applications, reduce batch size (`--batchSize 64` or >

7. **`torch.cuda.synchronize()` hangs:** Restart Python — a previous CUDA error may have left the GPU in a bad state. Also check for >

8. **Import errors for numpy/pandas/matplotlib:** These should be available via `--system-site-packages`. If not, run `pip install nu>


