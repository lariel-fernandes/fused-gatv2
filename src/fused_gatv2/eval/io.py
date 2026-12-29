import inspect
from pathlib import Path

import matplotlib.figure
import pandas as pd

from .reports import PyGComparisonReport
from .utils import dump_yaml


def save_report(path: Path, report: PyGComparisonReport) -> None:
    """Save a report to a directory.

    Each DataFrame is saved as CSV and each figure as PNG, named after their report fields.
    All other fields go to `details.yml`, and the report documentation to `README.md`.
    """
    path.mkdir(parents=True, exist_ok=True)
    details = {}

    for name, value in report._asdict().items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(path / f"{name}.csv", index=False)
        elif isinstance(value, matplotlib.figure.Figure):
            value.savefig(path / f"{name}.png")
        else:
            details[name] = value

    (path / "details.yml").write_text(dump_yaml(details))
    (path / "README.md").write_text(inspect.cleandoc(report.__doc__) + "\n")
