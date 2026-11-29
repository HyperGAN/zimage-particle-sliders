"""Expose signed native RAW projection unions to the particle-slider task."""

from particle_slider_merging.image_projections import native_image_provider


def _cohort(packet):
    spec = packet["specification"]
    configuration = dict(spec["configuration"])
    receipt = configuration.pop("initialization")
    if spec["backend"] == "embedded-zimage-shared":
        from .backend import validate_initialization

        validate_initialization(receipt)
    else:
        from .cuda_backend import execution_policy, validate_initialization

        validate_initialization(receipt, execution_policy(configuration))
    return dict(spec, configuration=configuration)


merge = native_image_provider(
    "z-image-turbo",
    ("embedded-zimage-shared", "embedded-zimage-cuda-fp32"),
    "zimage",
    identity=_cohort,
)
