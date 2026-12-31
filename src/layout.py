"""Resolve flat release manifests in source checkouts and self-contained bundles."""
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent if SOURCE.name == "src" else SOURCE


def locate(path):
    path = Path(path)
    if path.parent == Path(".") and path.suffix == ".py":
        return SOURCE / path
    return path
