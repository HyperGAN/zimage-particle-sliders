"""Native paired opens must still reject stale data and mismatched models."""
from pathlib import Path

import pytest
import torch
from particle_sliders.lifecycle import SessionConfig

from embedded_zimage_shared import backend, cli, cuda_cli, joint2
from embedded_zimage_shared.frozen_inputs import _materialize_fp32, identity_from_rows, stage_cuda_base
from .test_native_cohort import staged  # noqa: F401


def test_pinned_frozen_cohort_and_direct_materialization(staged):
    native, _, config = staged
    options = config.options
    identity = identity_from_rows(options["rows"], options["rows_sha256"], protocol=backend.PROTOCOL)
    assert identity == options["model_identity"]
    model = _materialize_fp32(options["model_dir"], "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    for key, actual in model.state_dict().items():
        assert torch.equal(actual, native.state_dict()[key])
    cfg = SessionConfig(joint2.NAME, "reused-rows", **dict(options, model_identity=identity))
    with joint2.open_training(cfg, model=model) as session:
        session.step()
        assert session.game.completed_steps == 1
    with pytest.raises(ValueError, match="CUDA"):
        stage_cuda_base(options["model_dir"], {"device": "cpu"})


def test_cached_identity_cannot_approve_a_changed_base(staged):
    _, _, config = staged
    options = config.options
    identity = identity_from_rows(options["rows"], options["rows_sha256"], protocol=backend.PROTOCOL)
    model_path = Path(options["model_dir"]) / "config.json"
    model_path.write_text(model_path.read_text() + "\n")
    cfg = SessionConfig(joint2.NAME, "reused-rows", **dict(options, model_identity=identity))
    with pytest.raises(ValueError, match="matching native base"):
        joint2.open_training(cfg)


def test_bad_rows_sha_fails_before_deserialization(staged, monkeypatch):
    _, _, config = staged
    def forbidden(*args, **kwargs):
        pytest.fail("unverified rows reached torch.load")
    monkeypatch.setattr(torch, "load", forbidden)
    for digest in ("", "invalid", "0" * 64):
        with pytest.raises(ValueError, match="SHA256"):
            identity_from_rows(config.options["rows"], digest, protocol=backend.PROTOCOL)


def test_wrong_cohort_rejected(staged):
    _, _, config = staged
    options = config.options
    with pytest.raises(ValueError, match="cohort"):
        identity_from_rows(options["rows"], options["rows_sha256"], protocol="other")


def test_cli_reads_bundle_once_and_keeps_admission(staged, tmp_path, monkeypatch):
    _, _, config = staged
    options = config.options
    calls = []
    real = backend.bundle_identity

    def read_once(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(backend, "bundle_identity", read_once)
    args = ["train", "--model-dir", options["model_dir"], "--rows", options["rows"],
            "--rows-sha256", options["rows_sha256"], "--shape", *map(str, options["response_shape"]),
            "--steps", "2", "--checkpoint", str(tmp_path / "after.pt"), "--export", str(tmp_path / "raw.pt")]
    cli.main(args)
    assert len(calls) == 1
    assert (tmp_path / "raw.pt").is_file()
    args[args.index("--rows-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2 and len(calls) == 1


@pytest.mark.parametrize("command,expect_device", [(cli.main, False), (cuda_cli.main, True)])
def test_staging_flags(command, expect_device, capsys):
    with pytest.raises(SystemExit):
        command(["train", "--help"])
    help_text = capsys.readouterr().out
    assert "--rows-sha256" in help_text
    assert ("--stage-on-device" in help_text) is expect_device
