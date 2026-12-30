"""Veritas experiment and registry commands. Run from the repository root."""
import argparse
import os
from pathlib import Path
import sys

from tracking import MODEL, ROOT, configure, digest, mlflow, release_path, sync, train
from registry import promote, register, resolve, verify


def serve(client, ref, port):
    # Resolve only once. A running process stays on the same version.
    version = resolve(client, ref)
    if version.tags.get("verification") != "passed" or version.status != "READY":
        raise ValueError("Verify the registered release before serving")
    folder = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL}/{version.version}")
    bundle = Path(folder)/"artifacts"/"bundle"
    directory = release_path(version.tags["release"])
    if digest(bundle/directory/"release.json") != version.tags["release_sha256"]:
        raise ValueError("Invalid release digest")
    os.environ.update(RUN=str(directory), HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    os.chdir(bundle)
    os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "api:app", "--host",
                              "127.0.0.1", "--port", str(port), "--no-access-log"])


def compare(client, experiment):
    runs = client.search_runs([experiment], "tags.kind = 'release' AND attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time ASC"])
    print("Release          Accuracy  Macro F1   C-Prec   C-Recall   C-F1    ECE")
    for run in runs:
        metrics = run.data.metrics
        keys = ["accuracy", "macro_f1", "contradiction_precision", "contradiction_recall",
                "contradiction_f1", "ece10"]
        print(f"{run.data.tags['release']:<16}", *(f"{metrics[k]:8.4f}" for k in keys))
    versions = client.search_model_versions(f"name = '{MODEL}'")
    if versions:
        aliases = client.get_registered_model(MODEL).aliases
        for v in versions:
            names = [a for a, number in aliases.items() if str(number) == str(v.version)]
            print(MODEL, v.version, v.tags.get("release"), v.tags.get("verification"), *names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("sync").add_argument("names", nargs="*", default=["v1","v2","v3","v4"])
    commands.add_parser("compare")
    commands.add_parser("rollback")
    for action in ("register", "train"):
        commands.add_parser(action).add_argument("release")
    for action in ("promote", "verify"):
        commands.add_parser(action).add_argument("version")
    server = commands.add_parser("serve")
    server.add_argument("version", nargs="?", default="champion")
    server.add_argument("--port", type=int, default=8078)
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the Veritas repository root")
    client, experiment = configure()
    if args.action == "sync":
        for name in args.names:
            print(name, sync(name, experiment))
    elif args.action == "train":
        train(args.release)
    elif args.action == "register":
        print("Registry version", register(client, experiment, args.release))
    elif args.action == "verify":
        print(verify(client, args.version))
    elif args.action == "serve":
        serve(client, args.version, args.port)
    elif args.action in ("promote", "rollback"):
        rollback = args.action == "rollback"
        promote(client, "previous" if rollback else args.version, rollback=rollback)
        print(client.get_registered_model(MODEL).aliases)
    else:
        compare(client, experiment)


if __name__ == "__main__":
    main()
