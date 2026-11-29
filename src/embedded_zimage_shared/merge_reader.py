"""Route single-file unions and ordinary RAWs to their native session."""


def open_inference(artifact, **kwargs):
    if str(artifact).endswith(".safetensors"):
        from .merge import merge

        return merge.open_inference(artifact, **kwargs)
    from particle_sliders.inference import open_inference as open_raw

    return open_raw(artifact, **kwargs)
