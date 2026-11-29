# Step 6 on Colab — measuring the accuracy cost of the realised delays

This directory holds everything Step 6 needs to run **away from the local CPU-only
machine**. Every other part of the pipeline reproduces locally; the accuracy number
does not, and the reason is pinned in DelRec's own `requirements.txt`.

## Why Colab

The checkpoint `checkpoints/delay_T100/best.pth` records **84.30 %** on the SHD
test split, produced on a GPU. Reproducing it locally gave **38.46 %**. Everything
else was verified identical:

| check | result |
|---|---|
| model signature | 239,124 params, layer-by-layer match against `TRAINING.md` |
| config | `time_step=14`, `left_padding=16`, `right_padding=8`, `batch_size=40`, `fixed_T=100` |
| the four DelRec files | byte-identical to `training_bundle/delrec/` (hash checked) |
| sigma replay | 0.098884, matches `10 * (0.95**(100/10))**9` |
| weights | real delays, 0.0097 … 41.5857 |
| `load_state_dict` | no missing, no unexpected keys |
| loader / collate / metric | the bundle's own files |

What differs is the runtime:

| | training run | local box |
|---|---|---|
| device | CUDA GPU | CPU |
| torch | **2.5.1** | 2.15.0 |
| numpy | **1.26.4** | 2.5.4 |
| spikingjelly | **0.0.0.0.15 @ d4fee3a** | 0.0.0.0.15 |

SNNs emit on a threshold crossing, so a different floating-point accumulation order
cascades into a different spike train. DelRec's `requirements.txt` pins the exact
versions that produced its numbers, and `torch==2.5.1` is not what is installed here.

## What it measures

```
pass 1   the checkpoint's own delays            -> must reproduce 84.30 %
pass 2   Study 2's realised delays              -> the accuracy cost of the shift
```

Only **36 connections** change between the passes. The placement absorbed 4,162
connections, but for 4,126 of them `3*H == d` already, so their delay is unchanged;
the 36 that came from the `r == 2` class get `3*H = d + 1`, i.e. one time step late
with no buffer needed.

If pass 1 does not land on 84.30 %, stop — pass 2 means nothing.

## Files here

```
step6_colab.py           the measurement
delrec/config_T100.py    the four files the training script copied into DelRec
delrec/loaders_T100.py
delrec/networks_shd.py
delrec/utils.py
results/placement_k3_absorb_mix_cap16.npz    the placement (36 entries to shift)
results/placement_k3_absorb_mix_cap16.json
```

The four `delrec/*` files are byte-identical to `training_bundle/delrec/` in the
workspace root, which is the set the original training run used.

## Notebook cells

### 1. DelRec and its pinned dependencies

```python
!git clone https://github.com/alexmaxad/DelRec /content/DelRec
%cd /content/DelRec

# requirements.txt pins numpy==1.26.4, torch==2.5.1 and the spikingjelly commit
# that produced the published numbers.  Install it before importing anything,
# because the compiled extension binds its numpy ABI at process start.
!pip install -q -r requirements.txt
```

**Then restart the session** (`Runtime -> Restart session`) before the next cell —
`spikingjelly`'s extension binds the numpy ABI when the process starts, so a fresh
interpreter is required after the downgrade.

### 2. The four patched DelRec files and this deliverable

```python
!git clone https://github.com/mengxin330/Study1_Deliverable_V2 /content/Study1_Deliverable_V2

%cd /content/DelRec
!cp /content/Study1_Deliverable_V2/step6_colab/delrec/config_T100.py   configs/perf_SHD.py
!cp /content/Study1_Deliverable_V2/step6_colab/delrec/loaders_T100.py  src/delrec/datasets/loaders.py
!cp /content/Study1_Deliverable_V2/step6_colab/delrec/utils.py         src/delrec/utils.py
!cp /content/Study1_Deliverable_V2/step6_colab/delrec/networks_shd.py  src/delrec/networks_shd.py
```

### 3. Sanity check before measuring

```python
%cd /content/DelRec
import sys; sys.path[:0] = ["/content/DelRec", "/content/DelRec/src"]
import importlib, torch
cfg = importlib.import_module("configs.perf_SHD").Config()
zoo = importlib.import_module("delrec.networks_shd")
m = zoo.SNN_synaptic_recurrent_delays(cfg)
print("time_step", cfg.time_step, "left_pad", cfg.left_padding, "batch", cfg.batch_size)
print("params", sum(p.numel() for p in m.parameters() if p.requires_grad))
print("cuda", torch.cuda.is_available())
```

Expected:

```
time_step 14 left_pad 16 batch 40
params 239124
cuda True
```

`TRAINING.md` lists both numbers as the pre-flight check for a correct setup.

### 4. Run the measurement

```python
%cd /content/DelRec
!python /content/Study1_Deliverable_V2/step6_colab/step6_colab.py --run delay_T100
```

The first run downloads the SHD dataset through SpikingJelly (~1–2 GB) and writes
`Datasets/SHD/duration_14/`; both are cached afterwards.

### 5. What to copy back

```
/content/Study1_Deliverable_V2/step6_colab/step6_result_delay_T100.json
```

That file holds `acc_orig`, `acc_realised`, `delta_vs_recorded` and
`delta_vs_orig`. Paste it into the workspace as
`Study2_Deliverable/results/step6_official.json`.

## Interpreting the result

| pass 1 | meaning |
|---|---|
| ≈ 84.30 % | the harness is right; pass 2 is trustworthy |
| ≈ 38 % even on GPU | something besides the device is still wrong — stop and compare against `TRAINING.md` §3.4 |

| pass 2 minus pass 1 | meaning |
|---|---|
| within ±1.0 point | passes the preregistered tolerance; the one-step shift on 36 connections costs less than 1 point |
| worse than −1.0 | the shift is not free; report it as the failure mode |

## Optional runs

```bash
# the other two resolutions
python step6_colab.py --run delay_T50
python step6_colab.py --run delay_T140

# the pure r=0 placement (no shifted connections at all)
python step6_colab.py --run delay_T100 --placement placement_k3_absorb_cap16
```

`delay_T50` and `delay_T140` have their own `config_T50.py` / `config_T140.py` in
`training_bundle/delrec/`; copy the matching one into `configs/perf_SHD.py` first,
together with the matching `loaders_T*` file. Only `delay_T100` is wired up here.
