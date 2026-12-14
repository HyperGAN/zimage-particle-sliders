"""Recover an existing paired cohort without a redundant transformer read."""

import re
from pathlib import Path

import torch

from .backend import _stream_sha256


def identity_from_rows(path, sha256, *, protocol):
    """Read pinned training metadata. The paired opener still validates the base.

    Use a digest from the original preparation record. Only pass the result
    to the paired training entry point together with that same digest. The
    entry point verifies the actual bundle, execution policy and frozen rows
    before attaching any adapters.
    """
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Expected an exact lowercase frozen rows SHA256")
    with Path(path).open("rb") as stream:
        if _stream_sha256(stream) != sha256:
            raise ValueError("Frozen rows differ from the recorded SHA256")
        stream.seek(0)
        packet = torch.load(stream, map_location="cpu", weights_only=True)
        stream.seek(0)
        if _stream_sha256(stream) != sha256:
            raise ValueError("Frozen rows changed during metadata recovery")
    if (not isinstance(packet, dict) or set(packet) != {"model_identity", "schema", "rows"}
            or packet["schema"] != protocol or not isinstance(packet["rows"], list)
            or len(packet["rows"]) < 2 or not isinstance(packet["model_identity"], dict)
            or not packet["model_identity"]):
        raise ValueError("Expected the matching frozen native training cohort")
    return packet["model_identity"]


def _materialize_fp32(directory, device):
    """Stage the single-file native base once, without a full CPU copy."""
    import json

    from diffusers import ZImageTransformer2DModel
    from safetensors.torch import load_file

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("_class_name") != "ZImageTransformer2DModel":
        raise ValueError("Expected a local Z-Image transformer configuration")
    with torch.device("meta"):
        model = ZImageTransformer2DModel.from_config(config)
    tensors = load_file(str(directory / "diffusion_pytorch_model.safetensors"), device=device)
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in tensors.values()):
        raise ValueError("The staged native CUDA base requires original FP32 tensors")
    model.load_state_dict(tensors, strict=True, assign=True)
    if any(v.is_meta for v in (*model.parameters(), *model.buffers())):
        raise ValueError("A native base tensor is missing from the checkpoint")
    return model.requires_grad_(False).eval()


def stage_cuda_base(directory, options):
    """Stage on the admitted GPU for the paired opener's borrowed-model gate."""
    from .cuda_backend import admit_owned_device
    from .execution import execution_policy

    policy = execution_policy(options)
    admit_owned_device(policy)
    return _materialize_fp32(directory, policy["device"])
