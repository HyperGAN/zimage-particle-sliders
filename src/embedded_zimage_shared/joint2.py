"""Fresh Z-Image training on the joint2 winner (particle-joint2-r16-v1).

Shared-net rank-16 branches on every native attention projection with one
shared width-384 mixing net and the 256x4 bank, the joint2 comparator critic
and Joint2Game, on ParticleGAN 0.18.0 unified_v20.
"""
from particle_sliders import joint2 as _profile
from particle_sliders import joint2_attachment as _attachment

from .paired import PairedProfile, cli_formulation  # noqa: F401

NAME = "embedded-zimage-joint2"
PROTOCOL = "zimage-native-joint2-velocity-v1"
PROFILE = _profile.PROFILE

_PAIRED = PairedProfile(name=NAME, protocol=PROTOCOL, profile=_profile, attachment=_attachment,
                        adapter_class=_attachment.SharedNetAttentionAdapter,
                        critic_class=_profile.JointComparatorCritic)
BACKEND, NATIVE_BACKEND, open_training = _PAIRED.backend, _PAIRED.native_backend, _PAIRED.open_training
native = _PAIRED.native
