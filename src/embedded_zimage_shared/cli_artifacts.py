"""Keep frozen inputs, resumable training state and RAW outputs distinct."""
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock
from particle_sliders.execution.session_worker import (
    deliver_native, export_policy, policy_path, receipt_path, save_checkpoint,
)


def validate_training_paths(*, rows, resume, checkpoint, export):
    outputs = (Path(checkpoint), Path(export), policy_path(checkpoint), receipt_path(export))
    rows, checkpoint, export = (Path(value).resolve() for value in (rows, checkpoint, export))
    if checkpoint == export:
        raise ValueError("checkpoint and RAW export require distinct paths")
    if rows in (checkpoint, export):
        raise ValueError("training outputs would overwrite frozen rows")
    if resume is not None and Path(resume).resolve() == export:
        raise ValueError("RAW export would overwrite the resume checkpoint")
    paths = {path.resolve() for path in outputs}
    if len(paths) != len(outputs) or rows in paths:
        raise ValueError("training outputs and their receipts require distinct paths from frozen rows")
    if resume is not None:
        source = Path(resume).resolve()
        if source in paths - {checkpoint} or policy_path(resume).resolve() in paths - {outputs[2].resolve()}:
            raise ValueError("training outputs would overwrite the resume checkpoint or its receipt")


def validate_response_paths(*, request, artifact, output):
    output = Path(output).resolve()
    for name, path in (("request", request), ("RAW artifact", artifact)):
        source = Path(path).resolve()
        if source == output or (source.exists() and output.exists() and source.samefile(output)):
            raise ValueError(f"response output would overwrite the {name}")


def train_and_export(session, args):
    policy = export_policy(args.export_policy, args.resume)
    stop = args.steps if args.stop_after is None else args.stop_after
    at_checkpoint = args.resume is not None and 0 < session.game.completed_steps == stop
    if at_checkpoint:
        metrics = session.last_metrics
    else:
        metrics = session.train(stop_after=args.stop_after)

    # Two sessions can target the same pair. Hold both locks during publication
    # and acquire them in path order so overlapping pairs cannot deadlock.
    checkpoint, export = Path(args.checkpoint), Path(args.export)
    with ExitStack() as locks:
        outputs = (checkpoint, export, policy_path(checkpoint), receipt_path(export))
        for path in sorted(path.parent.resolve() / path.name for path in outputs):
            path.parent.mkdir(parents=True, exist_ok=True)
            locks.enter_context(FileLock(path.with_name("." + path.name + ".zimage.lock")))
        # A newer FULL must never sit beside an earlier RAW. If export fails,
        # the completed FULL can regenerate it at the same stop without training.
        export.unlink(missing_ok=True)
        receipt_path(export).unlink(missing_ok=True)
        if not at_checkpoint or checkpoint.resolve() != Path(args.resume).resolve():
            save_checkpoint(session, checkpoint, policy)
        deliver_native(session, export, checkpoint=checkpoint, policy=policy, selection=args.selection)
    return metrics
