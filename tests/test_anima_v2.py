import torch
import pytest
from types import SimpleNamespace
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.inference import open_inference
from embedded_zimage_shared.anima_v2 import NATIVE_BACKEND, NAME, cli_formulation, open_training
from embedded_zimage_shared import backend, cli, cuda_cli
from .test_native_cohort import equal, staged


@pytest.mark.parametrize("command", [cli.main, cuda_cli.main])
def test_train_help_keeps_recipe_internal(command, capsys):
    with pytest.raises(SystemExit) as error:
        command(["train", "--help"])
    assert error.value.code == 0
    assert "--formulation" not in capsys.readouterr().out


def test_fresh_recipe_and_saved_training_identity(monkeypatch):
    assert cli_formulation(SimpleNamespace(resume=None, formulation=None), backend.NAME)
    with pytest.raises(ValueError, match="saved training checkpoint"):
        cli_formulation(SimpleNamespace(resume=None, formulation="historical"), backend.NAME)
    packet = {"manifest": {"config": {"backend": backend.NAME}}}
    monkeypatch.setattr("particle_sliders.lifecycle.read_packet", lambda _: packet)
    assert not cli_formulation(SimpleNamespace(resume="saved.pt", formulation=None), backend.NAME)


@pytest.mark.parametrize("staged", [(4,4),(32,18)], indirect=True, ids=["small", "large-penalty"])
def test_paired_native_train_resume_raw(staged):
    _, _, config = staged
    config = SessionConfig(NAME, "tiny-zimage-paired", **dict(config.options, steps=2))
    with open_training(config) as session:
        if config.options["response_shape"][1] == 32:
            assert session.game.rows[0].target.shape == (1,32,18,18)
        session.train(stop_after=1)
        full = session.checkpoint()
        session.train()
        expected = session.checkpoint()
    with open_training(config, resume=full) as resumed:
        resumed.train()
        equal(expected, resumed.checkpoint())
        raw = resumed.export_inference()
        expected_off = resumed.evaluate(0, strength=0)
        expected_on = resumed.evaluate(0, strength=1)
        native_row = resumed.game.rows[0].row
    assert full["payload"]["game"]["config"]["pg_version"] == "0.17.0"
    assert not torch.equal(expected_off, expected_on)
    assert raw["specification"]["configuration"]["architecture"]["rank"] == 16
    with open_inference(raw, backend=NATIVE_BACKEND, operation="response", options={"model_dir":config.options["model_dir"]}) as session:
        request = dict(latent=native_row.latent, condition=native_row.neutral, timestep=native_row.timestep)
        torch.testing.assert_close(session.response(strength=0, **request), expected_off)
        torch.testing.assert_close(session.response(strength=1, **request), expected_on)


def test_installed_paired_backend_loads_current_full_and_raw(staged):
    from particle_sliders.response import response_backend

    _, _, original = staged
    config = SessionConfig(NAME, "zimage-load", **dict(original.options, preset=backend.STOCK_PRESET))
    installed = response_backend(NAME)
    assert installed.capabilities.pg_version == "0.17.0"
    with open_training(config) as session:
        assert session.game.signature["pg_version"] == "0.17.0"
        assert session.game.recipe.effective_critic_formulation == "unified_v17"
        full = session.checkpoint()
        raw = session.export_inference()
        row = session.game.rows[0].row
        expected = session.evaluate(0, strength=1)
    with open_training(config, resume=full) as session:
        assert session.game.completed_steps == 0
        torch.testing.assert_close(session.evaluate(0, strength=1), expected)
    with open_inference(raw, operation="response", options={"model_dir": config.options["model_dir"]}) as session:
        request = dict(latent=row.latent, condition=row.neutral, timestep=row.timestep)
        torch.testing.assert_close(session.response(strength=1, **request), expected)
