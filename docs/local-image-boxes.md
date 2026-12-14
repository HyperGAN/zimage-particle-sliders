# Verified local Joint2 replay

For repeated training on exactly the same frozen rows, retain their SHA256 at
preparation. Pass that original digest to the paired training command
with `--rows-sha256`. The command validates the row file before reading its
metadata. The paired backend still validates the actual base files, device
policy, row contents and the model tensor digest before attaching the slider.
A mismatch fails the job. Omit this option for the existing discovery path.

On the native FP32 CUDA profile, `--stage-on-device` creates an empty model
on the meta device and assigns tensors from the single-file checkpoint on
the admitted GPU. The local folder needs the native transformer config
including its resolved defaults, and the original FP32 tensor payloads.
This option keeps GPU ownership and the paired backend checks in force.
It does not quantize or change precision. Both options are opt-in.

With a single admitted GPU UUID, the deterministic CUDA environment described
in [NATIVE-CUDA.md](../NATIVE-CUDA.md) and matching 256 px frozen inputs, run

```bash
embedded-zimage-cuda train --model-dir "$MODEL" --rows "$ROWS" \
  --rows-sha256 "$PREPARED_ROWS_SHA256" --stage-on-device \
  --shape 1 16 32 32 --gradient-checkpointing --steps 24 --batch 2 --seed 11 \
  --checkpoint run/full.pt --export run/gray.pt
```

The training CLI writes a FULL and a RAW. In the local benchmark, the
Python paired API saved the RAW and validated its tensors against the
session export before switching to inference. The same GPU then ran the
native pipeline at strengths zero and one with the saved adapter attached.
It also rendered each scene again after removing the adapter. The measured
times exclude a FULL checkpoint, the initial shard packing and the one-time
copy of the staged bundle to NVMe.

The [measurements](local-image-boxes.json) cover native Z-Image Turbo
with the strict FP32 CUDA policy on a single RTX A6000. Four training pairs
used six-step trajectories with three records per pair. The held-out panel
used three other scenes at 256 × 256, nine steps per render and no classifier-free
guidance. The frozen text encoder ran in BF16 before the FP32 transformer
and VAE were loaded.

| Training inputs | CPU quota | Host cap | PyTorch cap | First update | Preparation | Fit and save | Replay | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 2 | 8 GiB | 32 GiB | 230.63 s | 223.21 s | 130.22 s | 31.18 s | 384.61 s |
| Frozen rows | 1 | 3 GiB | 26 GiB | 226.18 s | 218.40 s | 136.72 s | 31.86 s | 386.97 s |
| Fresh | 1 | 3 GiB | 26 GiB | 321.28 s | 313.84 s | 143.14 s | 31.99 s | 488.97 s |

First update is measured from process launch including setup. Total includes
preparation, all 24 updates, export, validation, reload and nine complete
renders, without double-counting the first update. CPU and RAM are cgroup
limits with swap disabled. The PyTorch memory cap is an allocator limit on
a 48 GB card. The host page cache reached the limit. Compare both GPU peaks
when planning a run.

On the one-CPU host, using pinned rows shortened time to first update
by 95.09 s and the full job by 102.00 s in these two runs. File cache
state and concurrent work can affect timings. Initial shard packing and
verification took 249.45 s and the transfer to NVMe took 76.00 s. These
are separate staging costs for the reusable base.

Training and sampling each reserved up to 25,048 MiB. Process GPU usage
sampled with nvidia-smi reached 25,400 MiB. All three jobs produced the
same 12 training records, identical adapter tensors and matching pixels
for the six strength-zero and strength-one renders. Reusing the first
job's rows also reproduced its exact RAW file. Rebuilding rows in a new
folder changed the training manifest hash in the third file. Each
strength-zero render matched the unloaded base.

Average per-pixel channel range dropped 15.72%. All three scenes moved
toward grayscale, with a mean paired image cosine of 0.989. Colors remained
visible and the shapes and lighting changed slightly. These three seeds
are a small direction check. The measured FP32 path exceeds 24 GiB. It
does not establish a Modal GPU minimum, BF16 transformer sizing, or the
memory requirement for 512 or 1024 px jobs.
