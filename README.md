> **Calculated memory planning:** training **144 GiB VRAM / 64 GiB host RAM** (512×512, B=2, FP32 staged model/LoRA/critic); single RAW response **32 GiB VRAM / 64 GiB host RAM** (512×512). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.


## Fresh training

Both training commands default to `--export-policy paired-up-v2`. Each requested
stop saves a full training checkpoint and calibrates the inference adapter
on frozen native velocity pairs. Keep the `.export-policy.json` file beside
the checkpoint and the `.export-v2.json` receipt beside the inference file.
The receipt records a correction or the gate's decision to keep the original
weights. Resume uses the saved policy. Unmarked older checkpoints keep raw
delivery. Pass `--export-policy raw` to skip calibration.

New Z-Image Turbo runs use `particle-joint2-r16-v1`, the current leaderboard winner, with Particle Sliders Core 0.18.1, stock ParticleGAN 0.18.1, `unified_v20`, sigma 0.15 and RAW weights (backend `embedded-zimage-joint2`). Each native projection gets a shared-net branch: its own rank-16 down, width-16 router and zero-initialized up (alpha 8), all routed through one shared width-384 mixing net and one shared 256×4 bank. The joint2 critic reads each position's [candidate, target, neutral] triplet in one width-128 encoder with fixed stateless spectral normalization and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself scores exactly zero. Archived `anima-2b-v2` runs (`embedded-zimage-anima-v2`: cycle28 rank-16, width-96 branches and the paired-form critic) keep RAW inference. A FULL binds the source of every module its backend, network and critic reach, so an archived FULL resumes with the product revision that wrote it.

The critic scores each position of the native BCHW velocity. Q/K/V/O branches cover the native main and refiner Attention modules, including different Q and K/V widths. The CPU and CUDA commands retain their separate execution and teacher-row identity checks.

Run `embedded-zimage-shared train` on CPU or `embedded-zimage-cuda train` on an admitted GPU with the usual model, rows, shape, checkpoint and export arguments. Both use the same paired recipe for fresh training. Resume uses the recipe recorded in the FULL checkpoint. For paired FULL checkpoints from 0.16.2, use [the original environment](https://github.com/HyperGAN/zimage-particle-sliders/tree/7861e5c0180cbfd5964facd30a22505f69faad09).

The random tiny native CPU test in `tests/test_anima_v2.py` runs for both the joint2 and the archived anima-2b-v2 backends. It performs two updates, restores the step-one FULL, reopens the RAW export and compares its OFF and ON responses with the training session. The pretrained CPU check below predates the joint2 port and used the anima-2b-v2 profile. It found all 136 native projections. Both OFF and the fresh zero-up slider matched the frozen model exactly. A controlled change to a single output projection produced a nonzero response. The [transfer receipt](docs/anima-v2-transfer.json) records the values, and the [CPU probe](scripts/qualify_anima_v2_cpu.py) reproduces them from the staged FP32 bundle. Pretrained effect quality and CUDA resource use still need measurement. Replay historical RAW or FULL artifacts in the environment pinned by product revision `726c824c7bc818a9c75af600d1488b845647083c`.

## Historical product profiles and results


> **This archived profile used stock Unified v17 from [ParticleGAN 0.16.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.16.0) with Particle Sliders core 0.16.0.** Use the [original source](https://github.com/HyperGAN/zimage-particle-sliders/tree/7d8c8979250c7f11e9f8c8d3e411d305ea16eed8) to replay saved ParticleGAN 0.11.1 runs.

# Z-Image particle sliders

**Saved finished-output recommendation:** **G0.001**, selected from the
four-case **RAW32** Golden Hour comparison (mean ON−OFF
**0.0010827196141084035**). Use the existing selected RAW128 checkpoint at
strength4 for the displayed sailboat preset; that later sampling diagnostic
is **unscored** and does not replace the RAW32 LR result. See
[scope and exact options](docs/finished-output-learning-rates.md) and
[portable comparison](docs/finished-output-rate.json). Package defaults and
original checkpoint/source identities are unchanged.


Explicit LR controls and qualification scope: [LEARNING-RATES.md](LEARNING-RATES.md).

This is the canonical repository for the opt-in Z-Image shared-game CPU preview.
The historical distribution is `embedded-zimage-shared-preview` version `0.1.5`, with
import namespace `embedded_zimage_shared` and cohort
`embedded-zimage-adapter-gan-engine-hg-hndl010-v6`.

The historical candidate pins shared core
`317e0c1c1a234db5d440ab3fad97f50b62e0a04b`, including the merged shared
plan and isolated execution APIs. This does not qualify a
pretrained Z-Image model, GPU training, production resources, image quality or
new response domains. This product is tested with tiny random native models on
CPU only.

## Separate installation

Use a fresh Python environment. The current tested runtime is Python 3.11.17 with
PyTorch 2.15.0+cpu. For Linux x86_64 and Python 3.11:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.venv/bin/python -m pip install '.[test]'
.venv/bin/python -m pip check
```

The exact Git dependency and subdirectory are declared in `pyproject.toml`.
The archived core pins official ParticleGAN 0.16.0. This product pins HyperGAN
`5f368a3770cf5bdae0448995c9f76e29af8049f7` and HNDL 0.10.0 directly, and owns
the MIT-licensed image binding, HNDL graph sources and builder checks adapted
from the pinned core source. The recursive lock covers every installed core source/data
file except generated bytecode, including the core license. Installed origin,
source bytes and builder closure are verified before native attachment.

## Native response contract

This is an ordinary rank-16/alpha-16 attention adapter GAN. It has no routed
particle bank. The existing Q/K/V/output LoRA computation executes through a
verified HyperGAN/HNDL graph. The shared `ImageResponseAdapter('zimage')`,
`HNDLFieldCritic`, `ConditionalParticleGAN`, response session and inference session own
native forwarding and the training lifecycle. No GAN loss or optimizer is copied.

The frozen positive-caption response is the target; the student uses the neutral
caption. Native guidance 0 maps to shared guidance 1, meaning direct conditional
velocity. Native list inputs, `(1000-t)/1000`, output negation and the full
`[1,C,H,W]` field are preserved. No vector flattening or domain-guard bypass occurs.
This shared adversarial objective remains separate from the historical UNI MSE
trainer, which is tracked for later migration and remains untouched upstream.

Only explicitly staged, finite FP32 CPU native model bundles are accepted. No
weights are downloaded. Provide `config.json` and unsharded
`diffusion_pytorch_model.safetensors`, plus frozen pre-encoded rows:

```python
from embedded_zimage_shared.backend import bundle_identity, PROTOCOL
packet = dict(schema=PROTOCOL, model_identity=bundle_identity(model_dir), rows=[
    dict(neutral={"embeds": neutral}, positive={"embeds": positive},
         negative={"embeds": unconditional}, latent=z, timestep=t),
    # At least two rows. z=[1,C,H,W], embeds=[tokens,cap_feat_dim], t=raw scalar.
])
torch.save(packet, rows_path)
```

The CLI binds the complete rows-file SHA256. Model file hashes and the native
state digest use bounded reads without loading a second copy of the base.
Scoped initialization uses the declared seed for adapters, seed + 1 for the critic,
seed + 2 for native loading and seed + 3 for preparation. CPU RNG is restored on
success and failure. This profile does not discover or initialize CUDA devices.

```sh
embedded-zimage-shared train --model-dir LOCAL_MODEL --rows frozen-rows.pt \
  --shape 1 4 4 4 --steps 4 --stop-after 2 \
  --checkpoint modern-resume.pt --export modern-raw.pt
embedded-zimage-shared response --model-dir LOCAL_MODEL --artifact modern-raw.pt \
  --request native-request.pt --strength 0.5 --output native-velocity.pt
```

The dimensions above are a tiny-fixture example, not a production model card.
Native requests contain only `condition={"embeds": tensor}`, `latent` and
`timestep`. Strength 0 is the frozen base. RAW exports support numerical
inference without training rows, critics or optimizers.

## Artifact and review boundaries

New training uses RAW weights for training, evaluation, export and inference.
Both CLIs use the stock Unified v20 recipe by default and set `ema_decay=None`.
Pass an admitted `--preset` to select an explicit comparison recipe for a new cohort.

Version 0.1.2/cohort v3 remains bound to core `7a8a321d04323d49319d0b08e6093a0ddce36b27`
and its original source pin. Version 0.1.4/cohort v5 uses a new exact core/source identity and refuses
previous-cohort packets. Version 0.1.3/cohort v4 retains its original
`a794e3b4a8813b012f2c4faa3da82b78d4a90214` pin and [archived evidence](https://github.com/HyperGAN/zimage-particle-sliders/tree/45891e9fc0712051084db0771f76dcd72728e51d/docs/cohort-v4).
The native response/row protocol remains version 2; caches whose model
identity binds the old core must be regenerated explicitly for the new cohort.

Training resume binds exact configuration, paths, source/runtime and step budget.
Native-only exports may use relocated byte-identical base files in the same pinned
runtime. They do not imply cross-cohort or cross-runtime portability. Transient
native cleanup failures remain visible and can be retried; operation errors keep
priority over cleanup failures. Deep same-config training-signature admission
still follows reversible preparation in the shared core. Universal pre-hook
packet refusal is not claimed.

`src/embedded_zimage_shared/source_profile.json` records the current core pin
and recursive installed source closure. Earlier qualification stays in the
archived migration records.
[Source export history](EXTRACTION.md) links to the original extraction notes
and provenance manifest.
[Original source qualification](docs/source/QUALIFICATION.md) links to the
archived results and reproduction instructions. The LoRA module reference matches the
historical numerical module, while shared-network discovery differs. Tests cover
bounded native target names and numerical parity, not full historical discovery.

## Explicit CUDA source profile

A separate FP32 deterministic/math CUDA backend is described in [NATIVE-CUDA.md](NATIVE-CUDA.md). It preserves the closed CPU cohort and raw/no-EMA defaults. Its hardware, pretrained quality and rate qualification remain pending; no GPU allocation or native media renderer is added by the CPU checks.


## Scoped initialization for cached rows

See [SCOPED-INITIALIZATION.md](SCOPED-INITIALIZATION.md) for the separate cached fresh/FULL/RAW library API,
its original runtime and owning-distribution prerequisites, and the retained
software qualification scope. Existing defaults, checkpoints and LR results
keep their original routes.

Earlier qualification receipts and setup guides remain available in the [archived source](https://github.com/HyperGAN/zimage-particle-sliders/tree/45891e9fc0712051084db0771f76dcd72728e51d).

## Scheduled strength on an owned native pipeline

Call `embedded_zimage_shared.scheduled_render.render(pipeline,
scale_adapter=network.scaled, step_gains=gains, num_inference_steps=len(gains),
**inputs)` with the staged ZImage pipeline and its attached RAW adapter.
The output uses the pipeline's normal latent or image return path.
The trace records native timesteps and effective strengths. With the same
unit gains at every step, this applies the nominal strength throughout.

Early-heavy strength improved all four matched cases of the archived
Golden Hour RAW64 profile. Its mean finished-image gain was +0.00555,
compared with +0.00347 constant and +0.00117 late-heavy at nominal 0.5.
The original 512-pixel BF16 CUDA CFG0 path used nine native Euler steps
and its pinned FP32 VAE. All twelve images passed independent integrity.
[Per-case evidence](docs/golden-hour-raw64-scheduled-strength.json)

### Activation-gated strength

Supply a fitted `LatentGatePlan` to the same renderer for a single native
image trajectory. The gate reads the FP32 mean of each latent channel across
the frame and spatial axes just before the transformer call. With CFG, it
reads the conditional latent and retains the native joint forward and the
same adapter strength on both copies. A fired gate applies the nominal
strength for that Euler interval. The trace records each decision, the actual
sigma grid, and `sigma_weighted_strength`, the sum of effective strengths
weighted by their native interval widths.

```python
from embedded_zimage_shared.activation_gate import LatentGatePlan
from embedded_zimage_shared.scheduled_render import render

plan = LatentGatePlan(
    core_wheel=verified_shared_core_wheel,
    method="cfp",
    direction=fitted_unit_direction,
    parameter=fitted_threshold,
    calibration_sha256=frozen_calibration_record_sha256,
)
output, trace = render(
    pipeline,
    scale_adapter=network.scaled,
    gate_plan=plan,
    strength=matched_nominal_strength,
    num_inference_steps=native_step_count,
    **inputs,
)
```

Use `method="clabs"` with the fitted bias as `parameter`, a recorded `seed`,
and the measured `CLABSParameters` fields in `clabs`. The matched random
control takes a measured budget rate and seed as its `parameter` and `seed`,
with no direction. For exact strength replay, use the same starting latent,
conditioning and sampler with fixed gains derived from the traced
`effective_strengths` divided by the nominal strength. The strict RAW loader,
fixed-strength path, and existing fixed schedules keep their original
dependencies and source identity. Build the companion wheel at the full
shared revision in [core #269](https://github.com/HyperGAN/particle-sliders/pull/269)
and pass its path to `core_wheel`. The renderer verifies and loads just its
standalone steering module. [Shared equations and calibration protocol](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#activation-dependent-steering)

Fit the direction on paired target and neutral pre-edit latent trajectories.
Choose the threshold or bias on separate active calibration renders at the
declared firing budget. On each held-out prompt and seed, divide the gate's
actual sigma-weighted strength by the total native interval width to obtain
the ideal constant. Use the nearest value representable at the adapter's
native scalar precision. Compare the gate, constant and random control under
the same checkpoint, seed, Euler grid and OFF reference.

The Golden Hour RAW64 study used the original 512-pixel BF16 CUDA CFG0
runtime, nine Euler intervals and pinned FP32 VAE. At the 50% calibration
target, CFP fired on 19 of 36 intervals and CLABS on 17 of 36. On four
held-out cases, CFP improved mean Golden Hour intensity by +0.00361 over OFF
and +0.00232 over its constant control. CLABS measured +0.00390 over OFF
and +0.00234 over its constant control. Each gate had two wins and two ties
against its control. All 24 gate and control images passed independent
integrity checks. The archived early-heavy fixed schedule had mean gain
+0.00555 over OFF on the same cases and remains the measured preset.
[Per-case adaptive results](docs/golden-hour-raw64-adaptive-strength.json).

The archived runtime applies the scale as an FP32 scalar in its CUDA
multiplication. All twelve CFP, CLABS and random controls used the nearest
representable constant. At that precision, nine pairs matched the integrated
dose exactly. The largest absolute residual was 1.49 × 10⁻⁸.
[Pinned scalar multiplication](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/BinaryMulKernel.cu) ·
[Shared interval dose calculation](https://github.com/HyperGAN/particle-sliders/blob/07dbd331c3a548709949032c01ce19e7c64a2520/packages/particle-sliders-core/src/particle_sliders/strength_schedule.py).

#### Replay the measured gate

Use the saved RAW64 adapter, the recorded conditioning file and the original
BF16 transformer and Euler scheduler. The evidence records the applied
FP32 direction, calibration receipts, and separate render and gate seeds.
Build the wheel for `runtime_core_revision` in the replay record. The
calibration solver revision is recorded separately.

```python
from hashlib import file_digest
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from embedded_zimage_shared.activation_gate import LatentGatePlan
from embedded_zimage_shared.scheduled_render import render

study = json.loads(Path("docs/golden-hour-raw64-adaptive-strength.json").read_text())
replay = study["replay"]
case_id = "bridge-seed49001"
case = replay["cases"][case_id]
method = "clabs"

with Path(raw_checkpoint_path).open("rb") as handle:
    assert file_digest(handle, "sha256").hexdigest() == study["RAW_sha256"]
with Path(conditioning_path).open("rb") as handle:
    assert file_digest(handle, "sha256").hexdigest() == case["conditioning_sha256"]

seed = case["gate_seeds_decimal"][method]
gate = LatentGatePlan(
    core_wheel=core_wheel,
    method=method,
    direction=replay["direction_fp32"] if method != "random" else None,
    seed=None if seed is None else int(seed),
    clabs=study["clabs_feedback"] if method == "clabs" else None,
    **replay["methods"][method],
)
device = torch.device("cuda:0")
noise = pipeline.prepare_latents(
    1, len(replay["direction_fp32"]), replay["height"], replay["width"],
    torch.float32, device, torch.Generator(device=device).manual_seed(case["render_seed"]), None,
)
inputs = dict(
    prompt=None, prompt_embeds=[load_file(conditioning_path)["embeds"].to(device)],
    height=replay["height"], width=replay["width"], latents=noise.clone(),
    num_inference_steps=replay["num_inference_steps"],
    guidance_scale=replay["guidance_scale"], output_type="latent",
)
gated, trace = render(
    pipeline, scale_adapter=scale_adapter, gate_plan=gate, strength=replay["nominal_strength"],
    **inputs,
)
assert trace["sigmas"] == study["actual_sigmas"]
expected = next(row for row in study["methods"][method]["cases"]
                if row["case"] == case_id)
assert trace["effective_strengths"] == expected["arms"]["adaptive"]["native_effective_strengths"]

inputs["latents"] = noise.clone()
constant, _ = render(
    pipeline, scale_adapter=scale_adapter, strength=case["matched_constant_strength"][method],
    **inputs,
)
assert pipeline.scheduler.sigmas.tolist() == study["actual_sigmas"]
```

Decode both final latents with the original FP32 VAE. The saved native
traces reproduce 108 gate decisions and all 12 matched constant strengths.

## Merge sliders

Install `.[merge]` in this product’s native environment. Create a signed union of
compatible exports against the same frozen model and target configuration.

```sh
particle-slider-merge --model z-image-turbo --slider first.pt 0.8 --slider second.pt -0.3 --out combined.safetensors
```

Pass `combined.safetensors` to the CPU or CUDA `response` command as `--artifact`. The output stores each constituent once and preserves its own projection. Its size follows the total unique input weights.

### Archived PG 0.9.4 slider merges

Install the `merge-pg094` subpackage in the original PG 0.9.4 environment to
merge older native RAW adapters. The provider checks the recorded factory and
base identity and saves each source's projection weights in a single file.

```sh
particle-slider-merge --model z-image-turbo-pg094 --slider first.pt 0.7 --slider second.pt -0.4 --out signed.safetensors
```

The archived CUDA consumer keeps the source model's recorded physical device,
local FP32 checkpoint and execution settings. It supports native velocity
responses on the original conditioning representation.

## Local 256 px FP32 measurements

The [local training and replay check](docs/local-image-boxes.md) used a
single RTX A6000 with a one-CPU quota, a 3 GiB host cgroup and a 26 GiB
PyTorch cap. Both training and sampling with the saved adapter reserved
up to 25,048 MiB. The opt-in CUDA staging and verified frozen-row commands
are documented alongside the results. Keep the separate planning limits
for larger resolutions.
