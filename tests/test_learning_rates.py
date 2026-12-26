"""API and both CLI paths must retain the same explicit optimizer law."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from particle_sliders.lifecycle import SessionConfig,CheckpointError
from particle_sliders.response import open_response
from embedded_zimage_shared import backend as product
from embedded_zimage_shared import cli
from .test_native_cohort import staged,equal


def configuration(staged,**rates):
    _,_,config=staged
    return SessionConfig(config.backend,config.cohort,**dict(config.options,**rates))


def test_rates_reach_real_optimizers_and_exact_resume(staged):
    config=SessionConfig.from_dict(json.loads(json.dumps(configuration(staged,lr=.001,d_lr_mult=2.).as_dict())))
    with open_response(config) as current:
        assert current.game.prior is None
        assert current.game.base_lrs[0] and set(current.game.base_lrs[0])=={.001}
        assert current.game.base_lrs[1] and set(current.game.base_lrs[1])=={.002}
        current.train(stop_after=2)
        packet=current.checkpoint()
        expected=current.train()
        final=current.checkpoint()
    with open_response(config) as restored:
        restored.restore(packet)
        equal(restored.train(),expected)
        equal(restored.checkpoint(),final)
    with open_response(configuration(staged,lr=.002,d_lr_mult=2.)) as changed:
        with pytest.raises(CheckpointError):
            changed.restore(packet)


def test_product_cli_reaches_identical_rates(staged,tmp_path,capsys):
    _,_,base=staged
    checkpoint=tmp_path/'training.pt'
    cli.main(['train','--model-dir',base.options['model_dir'],'--rows',base.options['rows'],
        '--shape','1','4','4','4','--steps','2','--lr','.001','--d-lr-mult','2',
        '--checkpoint',str(checkpoint),'--export',str(tmp_path/'adapter.pt')])
    import torch
    packet=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert packet['payload']['game']['config']['recipe']['lr']==.001
    assert packet['payload']['game']['config']['recipe']['d_lr_mult']==2.


@pytest.mark.parametrize('rates',[dict(lr=0),dict(lr=True),dict(lr=float('nan')),
    dict(d_lr_mult=-1),dict(d_lr_mult=float('inf')),dict(prior_lr_mult=1.)])
def test_invalid_rates_refuse_before_native_gate(rates,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('native preparation must not be reached')
    monkeypatch.setattr(product,'_core_gate',forbidden)
    with pytest.raises(ValueError,match='positive|particle bank'):
        product.validate(rates)


def test_product_cli_rejects_bank_before_native_paths(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('native paths must not be read')
    monkeypatch.setattr(cli.backend,'bundle_identity',forbidden)
    with pytest.raises(SystemExit):
        cli.main(['train','--model-dir','missing','--rows','missing','--shape','1','4','4','4',
            '--checkpoint','missing','--export','missing','--prior-lr-mult','1'])


@pytest.mark.parametrize("suffix", [".export-policy.json", ".export-v2.json"])
def test_training_sidecars_cannot_overwrite_frozen_inputs(tmp_path, suffix):
    from embedded_zimage_shared.cli_artifacts import validate_training_paths
    full, raw = tmp_path / "full", tmp_path / "adapter"
    collision = full if suffix == ".export-policy.json" else raw
    frozen = tmp_path / (collision.name + suffix)
    frozen.write_bytes(b"frozen")
    with pytest.raises(ValueError, match="frozen rows"):
        validate_training_paths(rows=frozen, resume=None, checkpoint=full, export=raw)
    with pytest.raises(ValueError, match="resume checkpoint"):
        validate_training_paths(rows=tmp_path / "rows", resume=frozen, checkpoint=full, export=raw)
    assert frozen.read_bytes() == b"frozen"


@pytest.mark.parametrize("module", ["cli", "cuda_cli"])
@pytest.mark.parametrize("collision", ["checkpoint", "rows", "resume", "rows-checkpoint"])
def test_cli_refuses_output_aliases_before_training(module, collision, tmp_path, monkeypatch):
    from importlib import import_module

    entry = import_module("embedded_zimage_shared." + module)
    native = cli.cuda_backend if module == "cuda_cli" else cli.backend
    monkeypatch.setattr(native, "bundle_identity", lambda *a, **kw: pytest.fail("loaded model"))
    if module == "cuda_cli":
        monkeypatch.setattr(cli, "configure_execution_profile", lambda: pytest.fail("configured CUDA"))
    original = tmp_path / "original"
    original.write_bytes(b"existing artifact")
    linked_dir = tmp_path / "linked"
    linked_dir.symlink_to(tmp_path, target_is_directory=True)
    alias = linked_dir / original.name
    paths = {name: tmp_path / name for name in ("rows", "resume", "checkpoint", "export")}
    if collision == "rows-checkpoint":
        paths.update(rows=original, checkpoint=alias)
    else:
        paths.update({collision: original, "export": alias})
    args = ["train", "--model-dir", "unused", "--shape", "1", "4", "4", "4"]
    for name, path in paths.items():
        args.extend(["--" + name, str(path)])
    with pytest.raises(SystemExit) as error:
        entry.main(args)
    assert error.value.code == 2
    assert original.read_bytes() == b"existing artifact"


def test_in_place_full_checkpoint_resume_is_allowed(tmp_path):
    from embedded_zimage_shared.cli_artifacts import validate_training_paths

    full = tmp_path / "full.pt"
    validate_training_paths(rows=tmp_path / "rows.pt", resume=full,
                            checkpoint=full, export=tmp_path / "raw.pt")


@pytest.mark.parametrize("module", ["cli", "cuda_cli"])
@pytest.mark.parametrize("source", ["artifact", "request"])
@pytest.mark.parametrize("hard_link", [False, True])
def test_cli_response_preserves_raw_and_request(module, source, hard_link, tmp_path, monkeypatch):
    from importlib import import_module

    entry = import_module("embedded_zimage_shared." + module)
    monkeypatch.setattr(cli.torch, "load", lambda *a, **kw: pytest.fail("read invalid request"))
    if module == "cuda_cli":
        monkeypatch.setattr(cli, "configure_execution_profile", lambda: pytest.fail("configured CUDA"))
    paths = {name: tmp_path / name for name in ("artifact", "request")}
    for name, path in paths.items():
        path.write_bytes(name.encode())
    output = paths[source]
    if hard_link:
        output = tmp_path / "output"
        output.hardlink_to(paths[source])
    with pytest.raises(SystemExit) as error:
        entry.main(["response", "--model-dir", "unused", "--output", str(output),
                    "--artifact", str(paths["artifact"]), "--request", str(paths["request"])])
    assert error.value.code == 2
    assert all(path.read_bytes() == name.encode() for name, path in paths.items())


def test_failed_raw_publication_can_resume_at_completed_stop(staged, tmp_path, monkeypatch):
    import torch
    from particle_sliders.execution.session_worker import receipt_path
    from particle_sliders.export_v2 import verify_receipt
    from particle_sliders.lifecycle import SliderSession

    _, _, config = staged
    full, raw = tmp_path / "full.pt", tmp_path / "raw.pt"
    command = ["train", "--model-dir", config.options["model_dir"], "--rows", config.options["rows"],
               "--shape", "1", "4", "4", "4", "--steps", "2", "--checkpoint", str(full), "--export", str(raw)]
    cli.main(command + ["--stop-after", "1"])
    assert torch.load(raw, weights_only=True)["origin"]["completed_steps"] == 1
    resume = command + ["--resume", str(full)]
    with monkeypatch.context() as scoped:
        def fail_export(*args, **kwargs):
            raise OSError("interrupted export")
        scoped.setattr(SliderSession, "export_inference", fail_export)
        with pytest.raises(OSError, match="interrupted export"):
            cli.main(resume)
    assert torch.load(full, weights_only=True)["payload"]["game"]["completed_steps"] == 2
    assert not raw.exists()
    assert not receipt_path(raw).exists()
    monkeypatch.setattr(SliderSession, "train", lambda *a, **kw: pytest.fail("repeated training"))
    cli.main(resume)
    assert torch.load(raw, weights_only=True)["origin"]["completed_steps"] == 2
    assert verify_receipt(raw)["policy"] == "paired-up-v2"
