"""Train a paired native profile on Z-Image velocities.

``PairedProfile`` binds one core profile to the same Z-Image native response,
rows, placement and inference code: the joint2 winner for fresh runs
(``joint2.py``) and the archived anima-2b-v2 cycle28 profile for its FULL/RAW
(``anima_v2.py``).
"""
from dataclasses import replace
from pathlib import Path
import math

import torch
from particle_sliders.engine import _identity
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, native_cleanup
from particle_sliders.response import ResponseBackend
from particle_sliders.restoration import _restore_all

from . import backend as cpu
from . import cuda_backend as cuda
from .execution import execution_policy
from .graphs import targets
from .image_bindings import ImageResponseAdapter


def is_cuda(options):
    return options.get("device", "cpu") != "cpu"


class NativeResponse(ImageResponseAdapter):
    architecture = None

    def metadata(self):
        return dict(super().metadata(), architecture=self.architecture,
                    fresh_initialization=getattr(self, "fresh_initialization", None))


class GPUResponse(cuda.CUDAResponseAdapter):
    architecture = None

    def metadata(self):
        return dict(super().metadata(), architecture=self.architecture,
                    fresh_initialization=getattr(self, "fresh_initialization", None))


class PreparedRows:
    def __init__(self, values):
        self.values = tuple(values)
        self.response_shape = self.values[0].target.shape
        self.fingerprints = [_identity(row) for row in self.values]

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def identity(self):
        return self.fingerprints


def _function(method):
    """Core fingerprints an inference factory by its function's source file; a bound method has none."""

    def call(*args, **kwargs):
        return method(*args, **kwargs)

    return call


class PairedProfile:
    """One installed Z-Image backend for a core paired profile module and its attachment module."""

    def __init__(self, *, name, protocol, profile, attachment, adapter_class, critic_class):
        self.name, self.protocol = name, protocol
        self.profile, self.attachment = profile, attachment
        self.adapter_class, self.critic_class = adapter_class, critic_class
        self.backend = ResponseBackend(name, self.capabilities({}), self.prepare, self.validate,
                                       configure_capabilities=self.capabilities)
        self.native_backend = InferenceBackend(name, self.capabilities({}), _function(self.prepare_inference),
                                               _function(self.validate_inference), configure_capabilities=self.capabilities)

    def capabilities(self, options):
        return replace(cpu.capabilities(options), generator_arm="routed_particle_gan",
                       pg_version=self.profile.PG_VERSION, pg_source_profile=self.profile.PG_SOURCE_PROFILE)

    def validate(self, options):
        allowed = {"model_dir", "model_identity", "rows", "rows_sha256", "response_shape", "steps", "batch",
                   "seed", "preset", "ema_decay", "base_precision", "lr", "d_lr_mult", "prior_lr_mult"}
        if is_cuda(options):
            allowed |= {"device", "runtime_profile", "gradient_checkpointing"}
            execution_policy(options)
        if (set(options) - allowed or options.get("ema_decay") is not None
                or options.get("preset", self.profile.PRESET) != self.profile.PRESET
                or options.get("base_precision", "float32") != "float32"):
            raise ValueError("Z-Image paired form requires its native FP32 profile, unified_v20 and RAW weights")
        for key in ("lr", "d_lr_mult", "prior_lr_mult"):
            if key in options and (type(options[key]) not in (float, int) or not math.isfinite(options[key]) or options[key] <= 0):
                raise ValueError(f"Invalid training rate {key}")
        cpu._shape(options["response_shape"])

    def native(self, options, model=None):
        identity = options["model_identity"]
        gpu = is_cuda(options)
        device = options.get("device", "cpu")
        if gpu:
            policy = execution_policy(options)
            cuda.admit_owned_device(policy)
        if any(cpu.file_sha256(Path(options["model_dir"]) / name) != digest for name, digest in identity["files"].items()):
            raise ValueError("Frozen base files differ from the teacher identity")
        if model is None:
            model = cpu.ZImageTransformer2DModel.from_pretrained(options["model_dir"], local_files_only=True,
                                                                 torch_dtype=torch.float32, low_cpu_mem_usage=False).to(device)
        if gpu:
            cuda._model_gate(model, identity, policy)
        else:
            cpu._model_gate(model, identity)
        restore, adapter = native_cleanup(model), None
        def close():
            _restore_all([*([adapter.close] if adapter is not None else []), restore])
        try:
            model.requires_grad_(False).eval()
            if gpu and policy["gradient_checkpointing"]:
                model.enable_gradient_checkpointing()
            slices = (self.attachment.ProjectionSlice(name, module) for name, module in targets(model))
            adapter = self.adapter_class(model, slices)
            adapter.to(device)
            if gpu:
                backend = GPUResponse(model, adapter, identity=identity, options=options)
            else:
                backend = NativeResponse("zimage", model, adapter, model_identity=identity)
            backend.architecture = self.profile.geometry()
            return backend, close
        except BaseException as primary:
            _restore_all([close], primary=primary)
            raise

    def prepare(self, options, *, construction=None, model=None):
        if not isinstance(construction, self.attachment.NativeConstruction) or construction.config["options"] != options:
            raise ValueError("Use the paired-form training entry to bind fresh or FULL intent")
        gpu = is_cuda(options)
        device = options.get("device", "cpu")
        frozen = (cuda.read_rows if gpu else cpu.read_rows)(options)
        identity = cuda.bundle_identity(options["model_dir"], options=options) if gpu else cpu.bundle_identity(options["model_dir"])
        if identity != options["model_identity"]:
            raise ValueError("Frozen teacher rows require matching native base and device policy")
        devices = [torch.device(device).index] if gpu else []
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get("seed", 7), devices)
            backend, close = self.native(options, model)
            try:
                rows = self.attachment.PairedFieldRows(
                    PreparedRows(backend.prepare(cuda.stage_row(row, device) if gpu else row) for row in frozen))
                critic = self.critic_class(rows.response_shape[1]).to(device)
                game = self.attachment.paired_native_game(backend, backend.network, rows, critic, construction,
                                                          response_domain="continuous_field")
                placement = {key: options[key] for key in ("runtime_profile", "device", "gradient_checkpointing") if key in options}
                config = dict(architecture=self.profile.geometry(), model_identity=identity,
                              response_shape=list(rows.response_shape),
                              initialization=backend.fresh_initialization, placement=placement)
                spec = self.native_backend.specification(backend, model_identity=identity, protocol=self.protocol,
                                                         configuration=config)
                return Binding(game, close, inference=spec, observation=(cuda.observe if gpu else cpu._observe)(backend))
            except BaseException as primary:
                _restore_all([close], primary=primary)
                raise

    def validate_inference(self, options, spec):
        if (set(options) != {"model_dir"} or not Path(options["model_dir"]).is_dir() or spec.identity["protocol"] != self.protocol
                or spec.configuration["architecture"] != self.profile.geometry()
                or spec.configuration["initialization"].get("formulation") != self.profile.PROFILE):
            raise ValueError("A paired-form native Z-Image RAW and local matching model are required")

    def prepare_inference(self, options, spec):
        config = spec.configuration
        settings = {**options, **config["placement"], "model_identity": config["model_identity"]}
        gpu = is_cuda(settings)
        backend, close = self.native(settings)
        try:
            backend.fresh_initialization = config["initialization"]
            def response(*, condition, latent, timestep, strength, seed):
                cpu.check_request(condition, latent, timestep, config["response_shape"], config["model_identity"])
                device = settings.get("device", "cpu")
                return backend.velocity({k: v.to(device) for k, v in condition.items()}, latent.to(device),
                                        timestep.to(device), scale=strength).detach().clone()
            return InferenceBinding(backend.network, native_identity(backend, model_identity=config["model_identity"],
                                                                     protocol=self.protocol),
                                    close, response=response, observation=(cuda.observe if gpu else cpu._observe)(backend))
        except BaseException as primary:
            _restore_all([close], primary=primary)
            raise

    def open_training(self, config, *, resume=None, **staged):
        return self.attachment.open_native_training(self.backend, config, resume=resume, **staged)


def cli_formulation(args, historical_name):
    """Pick the backend for a CLI training run: joint2 when fresh, the saved backend on resume."""
    from particle_sliders.lifecycle import read_packet
    from . import anima_v2, joint2
    profiles = {joint2.NAME: joint2.PROFILE, anima_v2.NAME: anima_v2.PROFILE, historical_name: "historical"}
    if args.resume:
        name = read_packet(args.resume)["manifest"]["config"]["backend"]
        if name not in profiles:
            raise ValueError("FULL belongs to a different Z-Image backend")
        if args.formulation and args.formulation != profiles[name]:
            raise ValueError("Formulation must match the original FULL")
        return name
    if args.formulation in ("historical", anima_v2.PROFILE):
        raise ValueError("Use a saved training checkpoint to continue with its original recipe")
    return joint2.NAME
