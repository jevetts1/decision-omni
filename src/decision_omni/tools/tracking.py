"""Experiment tracking with TensorBoard.

Each run gets a folder runs/<date>-<time>-<name>/ with one writer per split ("fit", "devel",
"summary"). TensorBoard draws each subfolder as its own line, so a tag logged by both "fit" and
"devel" shows the two curves on one chart. "summary" holds a run's settings and final numbers.

View every run with `uv run tensorboard --logdir runs`, then open http://localhost:6006. The
curves refresh while a run trains. Evaluation plots go under the Images tab (`log_figure`).
"""

from datetime import datetime
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

RUNS = Path("runs")


def run_writers(
    name: str, splits: tuple[str, ...] = ("fit", "devel", "summary"), root: Path = RUNS
) -> dict[str, SummaryWriter]:
    folder = root / f"{datetime.now():%Y-%m-%d-%H%M%S}-{name}"
    # flush every 10 s (default 120) so the dashboard follows a run closely
    return {split: SummaryWriter(folder / split, flush_secs=10) for split in splits}


def resumed_writers(
    folder: Path, step: int, splits: tuple[str, ...] = ("fit", "devel", "summary")
) -> dict[str, SummaryWriter]:
    """Writers that carry on a stopped run in its own folder from its checkpoint at `step`.
    TensorBoard drops whatever the stopped run logged after `step`, so the curves don't double
    back; what it logged at `step` (the checkpoint's own devel check) stays."""
    return {
        split: SummaryWriter(folder / split, flush_secs=10, purge_step=step + 1) for split in splits
    }


def run_folder(writers: dict[str, SummaryWriter]) -> Path:
    return Path(next(iter(writers.values())).log_dir).parent


def log_settings(writer: SummaryWriter, settings: dict, metrics: dict[str, float]) -> None:
    """A run's settings and final numbers: as a table under Text, and in the HParams tab, which
    lines runs up by their settings."""
    rows = "\n".join(f"| {key} | {value} |" for key, value in {**settings, **metrics}.items())
    writer.add_text("settings", "| setting | value |\n|---|---|\n" + rows)
    simple = {
        key: v if isinstance(v, int | float | str | bool) else str(v) for key, v in settings.items()
    }
    writer.add_hparams(
        simple, {f"final/{key}": value for key, value in metrics.items()}, run_name="."
    )


def log_figure(writer: SummaryWriter, tag: str, figure) -> None:
    """A matplotlib figure under TensorBoard's Images tab, kept open so it can still be saved."""
    writer.add_figure(tag, figure, close=False)


def close(writers: dict[str, SummaryWriter]) -> None:
    for writer in writers.values():
        writer.close()
