"""Package offline MLflow models and manage verified registry aliases."""
import json
import shutil
import tempfile
from pathlib import Path

from layout import locate
from tracking import MODEL, digest, find_run, mlflow, read, release_path
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
import pandas as pd

SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("string", "claim")]),
    outputs=Schema([ColSpec(dtype, key) for key, dtype in [
        ("version", "string"), ("prediction", "string"), ("confidence", "double"),
        ("probabilities", "string"), ("review_required", "boolean"), ("candidate", "string")]]))


def bundle(name, target):
    directory = release_path(name)
    report = read(directory/"release.json")
    if report.get("architecture") not in ("fusion", "ensemble", "wide", "hard_negative", "passage", "scientific_nli"):
        raise ValueError("Unsupported registry architecture")
    paths = {directory/"release.json", Path("api.py"), Path("layout.py"), Path("batch_inference.py")}
    for filename, expected in report["files"].items():
        source = Path(filename)
        if source.is_absolute() or ".." in source.parts or digest(locate(source)) != expected:
            raise ValueError(f"Unverified release input {source}")
        paths.add(source)
        if source.name == "tokenizer.json":
            paths.update(f for f in source.parent.iterdir() if f.name in
                         {"special_tokens_map.json","merges.txt","vocab.txt","vocab.json"})
    paths.update(Path("web").glob("*.*"))
    for source in paths:
        dest = target/source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(locate(source), dest)
    (target/"release-path.txt").write_text(str(directory))


def register(client, experiment_id, name):
    run = find_run(name, experiment_id)
    if not run:
        raise ValueError("Track the release first")
    run_id = run.info.run_id
    for version in client.search_model_versions(f"name = '{MODEL}'"):
        if version.run_id == run_id and version.status == "READY":
            return version.version
    with tempfile.TemporaryDirectory() as scratch, mlflow.start_run(run_id=run_id):
        folder = Path(scratch)/"bundle"
        bundle(name, folder)
        info = mlflow.pyfunc.log_model(
            name="verifier", python_model=str(locate("model_from_code.py")),
            artifacts={"bundle":str(folder)}, signature=SIGNATURE,
            pip_requirements=Path("requirements.txt").read_text().splitlines()+
                             [f"mlflow=={mlflow.__version__}"],
            metadata={"release":name, "release_sha256":run.data.tags["release_sha256"]})
        version = mlflow.register_model(info.model_uri, MODEL,
            tags={"release":name, "release_sha256":run.data.tags["release_sha256"]})
    client.update_model_version(MODEL, version.version,
        description=f"Veritas {name} • SciFact dev • bundled corpus, index, code and weights")
    return version.version


def resolve(client, ref):
    if str(ref).isdigit():
        return client.get_model_version(MODEL, str(ref))
    return client.get_model_version_by_alias(MODEL, ref)


def verify(client, ref):
    version = resolve(client, ref)
    name = version.tags["release"]
    path = release_path(name)
    # Verify the immutable manifest packaged with this version, even if the
    # current checkout has since been rebuilt from a newer source layout.
    uri = f"models:/{MODEL}/{version.version}"
    package = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    manifest = package/"artifacts"/"bundle"/path/"release.json"
    if digest(manifest) != version.tags["release_sha256"]:
        raise ValueError("Mismatched evaluation manifest")
    report = read(manifest)
    claims_file = Path("data/claims_dev.jsonl")
    if digest(claims_file) != report["dev"]:
        raise ValueError("Unexpected dev set")
    claims = {r["id"]:r["claim"] for r in map(json.loads, claims_file.read_text().splitlines())}
    predictions = list(map(json.loads, (path/"dev.jsonl").read_text().splitlines()))
    examples = [next(p for p in predictions if p["target"] == i) for i in range(3)]
    model = mlflow.pyfunc.load_model(str(package))
    result = model.predict(pd.DataFrame({"claim":[claims[p["id"]] for p in examples]}))
    for expected, actual in zip(examples, result.to_dict("records"), strict=True):
        candidate = json.loads(actual["candidate"])
        label = report["labels"][expected["logits"].index(max(expected["logits"]))]
        if (actual["version"], actual["prediction"], candidate["doc_id"], candidate["sentence_id"]) != (
                name, label, expected["doc"], expected["sentence"]):
            raise ValueError("Registry prediction differs from saved output")
    client.set_model_version_tag(MODEL, version.version, "verification", "passed")
    return result[["version","prediction","confidence"]].to_string(index=False)


def promote(client, ref, rollback=False):
    target = resolve(client, ref)
    if target.status != "READY" or target.tags.get("verification") != "passed":
        raise ValueError("Verify this model version before promotion")
    aliases = client.get_registered_model(MODEL).aliases
    current = aliases.get("champion")
    if str(current) == str(target.version):
        return
    if current and not rollback:
        old = client.get_run(resolve(client, current).run_id).data
        new = client.get_run(target.run_id).data
        if old.params["dev_sha256"] != new.params["dev_sha256"]:
            raise ValueError("Different development dataset")
        for metric in ["accuracy", "macro_f1", "contradiction_f1"]:
            if new.metrics[metric] < old.metrics[metric]:
                raise ValueError(f"Regression in {metric}")
    if current:
        client.set_registered_model_alias(MODEL, "previous", current)
    client.set_registered_model_alias(MODEL, "champion", target.version)
