import torch
import pytest
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.inference import open_inference
from embedded_zimage_shared.anima_v2 import NATIVE_BACKEND, NAME, open_training
from .test_native_cohort import equal, staged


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
    assert full["payload"]["game"]["config"]["pg_version"] == "0.16.2"
    assert not torch.equal(expected_off, expected_on)
    assert raw["specification"]["configuration"]["architecture"]["rank"] == 16
    with open_inference(raw, backend=NATIVE_BACKEND, operation="response", options={"model_dir":config.options["model_dir"]}) as session:
        request = dict(latent=native_row.latent, condition=native_row.neutral, timestep=native_row.timestep)
        torch.testing.assert_close(session.response(strength=0, **request), expected_off)
        torch.testing.assert_close(session.response(strength=1, **request), expected_on)
