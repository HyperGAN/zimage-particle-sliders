"""Archived anima-2b-v2 (cycle28 + paired-form critic) Z-Image backend: FULL resume and RAW inference."""
from particle_sliders import anima_v2 as _profile
from particle_sliders import anima_v2_attachment as _attachment

from .paired import PairedProfile, cli_formulation  # noqa: F401  (historical import path)

NAME = "embedded-zimage-anima-v2"
PROTOCOL = "zimage-native-paired-velocity-v1"
PROFILE = _profile.PROFILE

_PAIRED = PairedProfile(name=NAME, protocol=PROTOCOL, profile=_profile, attachment=_attachment,
                        adapter_class=_attachment.Cycle28AttentionAdapter, critic_class=_profile.PairedFormCritic)
BACKEND, NATIVE_BACKEND, open_training = _PAIRED.backend, _PAIRED.native_backend, _PAIRED.open_training
native = _PAIRED.native
