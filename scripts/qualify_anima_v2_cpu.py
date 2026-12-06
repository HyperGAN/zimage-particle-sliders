"""Check the shipped Z-Image weights on one deterministic native CPU response.

Usage: python scripts/qualify_anima_v2_cpu.py LOCAL_FP32_BUNDLE OUTPUT_JSON
The nonzero probe deliberately perturbs one up projection. No weights are trained or saved.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from diffusers import ZImageTransformer2DModel
from safetensors.torch import load_file
from embedded_zimage_shared import anima_v2 as product
from embedded_zimage_shared import backend as archive
from particle_sliders.anima_v2 import geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle, output = args.bundle, args.output
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(19)
    print("hashing frozen transformer", flush=True)
    identity = archive.bundle_identity(bundle)
    with torch.device("meta"):
        model = ZImageTransformer2DModel.from_config(json.loads((bundle/"config.json").read_text()))
    weights = load_file(bundle/"diffusion_pytorch_model.safetensors",device="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model.eval().requires_grad_(False)
    x = torch.randn(1,16,4,4)
    condition = {"embeds": torch.randn(3,2560)}
    t = torch.tensor([500.])
    print("native baseline", flush=True)
    with torch.no_grad():
        baseline = -torch.stack(model(list(x.unsqueeze(2).unbind(0)), (1000.-t)/1000., [condition["embeds"]],
                                      return_dict=False)[0]).squeeze(2).float()
    print("validating pretrained attachment", flush=True)
    native, close = product.native(dict(model_identity=identity, model_dir=str(bundle)), model)
    try:
        roles = native.network.names
        print("checking native OFF, fresh ON and controlled up-weight perturbation",flush=True)
        with torch.no_grad():
            off = native.velocity(condition, x, t, scale=0.)
            fresh = native.velocity(condition, x, t, scale=1.)
            assert torch.equal(off,baseline) and torch.equal(fresh,baseline)
            i = next(i for i,name in enumerate(roles) if "layers-29-attention-to_out-0" in name)
            native.network.branches[i].up.weight.normal_(std=.01)
            on = native.velocity(condition, x, t, scale=1.)
            delta = on-off
            assert torch.isfinite(delta).all() and delta.abs().max()>0
        from importlib.metadata import version
        doc = dict(qualification="pretrained CPU native attachment and response only", trained_steps=0,
            base="Tongyi-MAI/Z-Image-Turbo", local_bundle=bundle.name,
            model_identity=dict(files=identity["files"],state_sha256=identity["state_sha256"]),
            formulation=geometry(), seed=19, torch=str(torch.__version__), diffusers=version("diffusers"), particlegan=version("particlegan"),
            native_response_shape=list(on.shape), projection_sites=len(roles),
            role_counts={k:sum(n.endswith(k) for n in roles) for k in ("to_q","to_k","to_v","to_out-0")},
            off_max_absolute_error=float((off-baseline).abs().max()), fresh_on_max_absolute_error=float((fresh-baseline).abs().max()),
            perturbed_projection=roles[i], perturbed_up_normal_std=.01, perturbation_response_rms=float(delta.square().mean().sqrt()),
            perturbation_response_max=float(delta.abs().max()), peak_process_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            cpu_threads=3, wall_seconds=round(time.monotonic()-start,2))
        output.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
        print(json.dumps(doc),flush=True)
    finally:
        close()


if __name__ == "__main__":
    main()
