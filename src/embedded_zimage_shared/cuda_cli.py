"""Executable opt-in shared lifecycle over explicitly staged native inputs, on the owned-CUDA profile."""
from .cli import main as _main


def main(argv=None):
    return _main(argv, cuda=True)


if __name__ == '__main__':
    main()
