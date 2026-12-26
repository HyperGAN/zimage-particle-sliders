"""Executable opt-in shared lifecycle over explicitly staged native inputs."""
import argparse
import json
from pathlib import Path

import torch
from .merge_reader import open_inference
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.paired_profiles import PROFILES
from particle_sliders.response import open_response
from . import backend, cuda_backend
from .backend import file_sha256
from .cli_artifacts import train_and_export, validate_response_paths, validate_training_paths
from .backend import STOCK_PRESET, PRESETS
from .execution import CUDA_PROFILE, configure_execution_profile
from .learning_rates import recipe_overrides


def main(argv=None, *, cuda=False):
    """``cuda=True`` is the owned-CUDA entry (cuda_cli.py): its own historical backend and execution profile."""
    native = cuda_backend if cuda else backend
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('--model-dir', required=True)
    train.add_argument('--rows', required=True)
    train.add_argument('--rows-sha256', help='Reuse a paired cohort identity pinned at preparation. The base is reverified.')
    train.add_argument('--shape', nargs=4, type=int, required=True, metavar=('B','C','H','W'))
    train.add_argument('--steps', type=int, default=4)
    train.add_argument('--stop-after', type=int)
    train.add_argument('--batch', type=int, default=2)
    train.add_argument('--seed', type=int, default=7)
    train.add_argument('--preset', choices=PRESETS, default=STOCK_PRESET)
    train.add_argument('--lr', type=float, help='explicit base LR; omitted keeps official PG default')
    train.add_argument('--d-lr-mult', type=float, help='explicit critic/base multiplier')
    train.add_argument('--prior-lr-mult', type=float, help='paired-form particle-bank learning-rate multiplier')
    if cuda:
        train.add_argument('--stage-on-device', action='store_true',
                           help='Stage single-file FP32 weights directly on the admitted GPU for paired training')
        train.add_argument('--gradient-checkpointing',action='store_true',help='explicit new checkpoint execution cohort')
    train.add_argument('--formulation', choices=[*PROFILES, 'historical'], help=argparse.SUPPRESS)
    train.add_argument('--resume')
    train.add_argument('--checkpoint', required=True)
    train.add_argument('--export', required=True)
    train.add_argument('--selection', choices=['raw'], default='raw')
    train.add_argument('--export-policy', choices=('paired-up-v2', 'raw'),
                       help='fresh delivery defaults to paired-up-v2, unmarked resumes keep raw')
    response = commands.add_parser('response')
    response.add_argument('--model-dir', required=True)
    response.add_argument('--artifact', required=True)
    response.add_argument('--request', required=True, help='weights-only tensor dict: condition, latent, timestep')
    response.add_argument('--strength', type=float, default=1.)
    response.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.command == 'train':
        try:
            from .paired import cli_formulation
            # Refuse aliased outputs before any input (including --resume) is read.
            validate_training_paths(rows=args.rows, resume=args.resume,
                                    checkpoint=args.checkpoint, export=args.export)
            selected = cli_formulation(args, native.NAME)
            fresh_profile = selected != native.NAME
            rates = ({key: getattr(args, key) for key in ('lr', 'd_lr_mult', 'prior_lr_mult') if getattr(args, key) is not None}
                     if fresh_profile else recipe_overrides(lr=args.lr, d_lr_mult=args.d_lr_mult, prior_lr_mult=args.prior_lr_mult))
        except ValueError as exc:
            parser.error(str(exc))
        if cuda:
            configure_execution_profile()
            execution=dict(runtime_profile=CUDA_PROFILE,device='cuda:0',base_precision='float32',gradient_checkpointing=args.gradient_checkpointing)
        else:
            execution = dict(base_precision='float32')
        if (args.rows_sha256 is not None or (cuda and args.stage_on_device)) and not fresh_profile:
            parser.error('Frozen cohort reuse and direct staging require a paired training profile')
        if args.rows_sha256 is None:
            identity = (native.bundle_identity(args.model_dir, options=execution) if cuda
                        else native.bundle_identity(args.model_dir))
            rows_hash = file_sha256(args.rows)
        else:
            from .frozen_inputs import identity_from_rows
            rows_hash = args.rows_sha256
            try:
                identity = identity_from_rows(args.rows, rows_hash, protocol=native.PROTOCOL)
            except ValueError as exc:
                parser.error(str(exc))
        from . import anima_v2, joint2
        paired = {joint2.NAME: (joint2, "-joint2"), anima_v2.NAME: (anima_v2, "-anima-v2")}.get(selected)
        config = SessionConfig(selected, native.COHORT + paired[1] if paired else native.COHORT, model_dir=str(Path(args.model_dir).resolve()),
            model_identity=identity, rows=str(Path(args.rows).resolve()),
            rows_sha256=rows_hash,
            response_shape=args.shape, steps=args.steps, batch=args.batch, seed=args.seed,
            preset=args.preset, ema_decay=None, **execution, **rates)
        opener = paired[0].open_training if paired else open_response
        staged = {}
        if cuda and args.stage_on_device:
            from .frozen_inputs import stage_cuda_base
            staged["model"] = stage_cuda_base(args.model_dir, execution)
        with opener(config, resume=args.resume, **staged) as session:
            metrics = train_and_export(session, args)
            print(json.dumps(dict(cohort=config.cohort, metrics=metrics, checkpoint=args.checkpoint, export=args.export)))
    else:
        try:
            validate_response_paths(request=args.request, artifact=args.artifact, output=args.output)
        except ValueError as exc:
            parser.error(str(exc))
        if cuda:
            configure_execution_profile()
        request = torch.load(args.request, map_location='cpu', weights_only=True)
        if not isinstance(request, dict) or set(request) != {'condition','latent','timestep'}:
            raise ValueError('native request requires condition, latent and timestep only')
        with open_inference(args.artifact, options={'model_dir':args.model_dir}, operation='response') as session:
            value = session.response(strength=args.strength, **request)
            torch.save(value, args.output)
            print(json.dumps(dict(shape=list(value.shape), output=args.output, selection=session.selection)))


if __name__ == '__main__':
    main()
