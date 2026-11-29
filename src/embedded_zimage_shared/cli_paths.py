"""Keep frozen inputs, resumable training state and RAW outputs distinct."""
from pathlib import Path


def validate_training_paths(*, rows, resume, checkpoint, export):
    rows, checkpoint, export = (Path(value).resolve() for value in (rows, checkpoint, export))
    if checkpoint == export:
        raise ValueError("checkpoint and RAW export require distinct paths")
    if rows in (checkpoint, export):
        raise ValueError("training outputs would overwrite frozen rows")
    if resume is not None and Path(resume).resolve() == export:
        raise ValueError("RAW export would overwrite the resume checkpoint")


def validate_response_paths(*, request, artifact, output):
    output = Path(output).resolve()
    for name, path in (("request", request), ("RAW artifact", artifact)):
        source = Path(path).resolve()
        if source == output or (source.exists() and output.exists() and source.samefile(output)):
            raise ValueError(f"response output would overwrite the {name}")
