"""Merge the archived PG 0.9.4 Z-Image cohort through its original reader."""
from particle_slider_merging.image_projections import native_image_provider


def _archive(packet):
    from importlib.metadata import version
    from embedded_zimage_shared import backend, cuda_backend

    spec = packet["specification"]
    factories = (backend.INFERENCE_BACKEND, cuda_backend.INFERENCE_BACKEND)
    factory = next(f for f in factories if f.name == spec["backend"])
    if (version("particlegan") != "0.9.4"
            or spec["identity"]["model"].get("core_commit") != "ddb41423bcefc1fe76cd94d0f9b367353b3ea137"
            or factory._sources() != spec["factory_sources"]):
        raise ValueError("Z-Image PG 0.9.4 RAW requires its matching original base and factory sources")
    return spec


merge = native_image_provider("z-image-turbo-pg094", ("embedded-zimage-shared", "embedded-zimage-cuda-fp32"),
                              "zimage", identity=_archive)
