import torch
from particle_slider_merging.task import merge
from particle_sliders.response import open_response
from embedded_zimage_shared.merge_reader import open_inference
from .test_native_cohort import staged


def test_signed_native_raw_response(staged, tmp_path):
    _, rows, config = staged
    first, second = tmp_path / "first.pt", tmp_path / "second.pt"
    with open_response(config) as train:
        train.train(stop_after=1)
        train.export_inference(first)
        train.train(stop_after=2)
        train.export_inference(second)
    out = tmp_path / "combined.safetensors"
    weights = [0.75, -0.3]
    merge("z-image-turbo", list(zip((first, second), weights)), out)
    options = {"model_dir": str(tmp_path / "model")}

    def project(session, probe=None):
        branches = session.binding.network.projections
        values = []
        for branch in branches.values():
            value = torch.ones((2, 3, branch.input_width)) if probe is None else probe
            values.append(branch(value).detach())
        return values

    with open_inference(first, options=options, operation="response") as raw:
        first_values = project(raw)
        request = dict(
            condition=rows[0]["neutral"],
            latent=rows[0]["latent"],
            timestep=rows[0]["timestep"],
        )
        off = raw.response(**request, strength=0)
    with open_inference(second, options=options, operation="response") as raw:
        second_values = project(raw)
    with open_inference(out, options=options, operation="response") as merged:
        for actual, a, b in zip(
            project(merged), first_values, second_values, strict=True
        ):
            torch.testing.assert_close(
                actual, a * weights[0] + b * weights[1], rtol=0, atol=0
            )
        torch.testing.assert_close(
            merged.response(**request, strength=0), off, rtol=0, atol=0
        )
        assert not torch.equal(merged.response(**request, strength=0.5), off)
