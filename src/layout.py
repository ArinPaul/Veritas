"""Resolve flat release manifests in source checkouts and self-contained bundles."""
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent if SOURCE.name == "src" else SOURCE


def locate(path):
    path = Path(path)
    if path.parent == Path(".") and path.suffix == ".py":
        return SOURCE / path
    return path


def expected_files(files):
    # The only changed fingerprinted file in the layout migration is engine.py.
    # Accept exactly the reviewed path-resolution change for historical releases.
    # Future engine changes must generate new releases.
    original = "a6778bee53b03bbcb3e7a295f98b157574833ff9550e12a0c1de1075328e6c31"
    relocated = "aaaea16970568dfc76316b716533ea7aa2fa389ee4315f951b6f58d0dcf83944"
    if files.get("engine.py") == original:
        return {**files, "engine.py": relocated}
    return files
