#!/usr/bin/env python3
"""Backward-compatible entry point for the generic bird localizer trainer.

New runs should use `python -m scripts.train_bird_localizer` and select the
dataset explicitly with `--dataset cub` or `--dataset nabirds`.
"""

from scripts.train_bird_localizer import main


if __name__ == "__main__":
    main()
