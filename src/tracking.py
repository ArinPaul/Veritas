"""Local MLflow experiment store. Run from the repository root."""
import ast
import hashlib
import json
import os
import re
from pathlib import Path

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
import mlflow
from mlflow import MlflowClient

from layout import ROOT
STORE = ROOT/".tracking"
EXPERIMENT = "Veritas-SciFact"
MODEL = "VeritasClaimVerifier"


def configure(store=STORE):
    store = store.resolve()
    artifacts = store/"artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{store/'tracking.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    if not client.get_experiment_by_name(EXPERIMENT):
        client.create_experiment(EXPERIMENT, artifact_location=artifacts.as_uri())
    experiment = mlflow.set_experiment(EXPERIMENT)
    return client, experiment.experiment_id


def release_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", name):
        raise ValueError("Use a short release name with letters, numbers, underscores or hyphens")
    return Path("runs")/name


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def numeric(record):
    return {k:v for k,v in record.items() if type(v) in (int, float)}


def metrics(result):
    cm = result["confusion"]
    tp = cm[0][0]
    actual = sum(cm[0])
    predicted = sum(row[0] for row in cm)
    if sum(map(sum, cm)) != result["n"]:
        raise ValueError("Confusion matrix and sample count differ")
    values = numeric(result)
    values.update(contradiction_recall=tp/max(1, actual),
                  contradiction_precision=tp/max(1, predicted),
                  contradiction_f1=2*tp/max(1, predicted+actual))
    values.update({f"{k}_recall_at_10":v for k,v in result["recall_at_10"].items()})
    return values


def log_trials(name, report, search_path):
    if search_path.exists():
        search = read(search_path)
        trials = search["cv"]
        fields = ["context", "polarity", "contradiction_weight", "neural_mix"]
        for label, values in trials.items():
            params = ast.literal_eval(label)
            if len(params) not in (3, 4):
                raise ValueError("Unknown search format")
            with mlflow.start_run(run_name=f"{name} {label}", nested=True,
                                  tags={"kind":"cv", "release":name,
                                        "winner":str(list(params)==search["winner"])}):
                mlflow.log_params(dict(zip(fields, params)))
                mlflow.log_metrics({f"cv_{k}":v for k,v in numeric(values).items()})
        mlflow.log_artifact(str(search_path), "evaluation")
    for label, values in report.get("validation", {}).items():
        with mlflow.start_run(run_name=f"{name} {label}", nested=True,
                              tags={"kind":"validation", "release":name,
                                    "winner":str(label==report.get("selected"))}):
            mlflow.log_param("variant", label)
            mlflow.log_metrics({f"validation_{k}":v for k,v in metrics(values).items()})


def log_result(name):
    directory = release_path(name)
    path = directory/"release.json"
    report = read(path)
    if report["labels"] != ["CONTRADICT", "SUPPORT", "NEI"]:
        raise ValueError("Unexpected class order")
    params = dict(architecture=report.get("architecture", "single_sentence"),
                  base_checkpoint=report["base"], train_sha256=report["train"],
                  dev_sha256=report["dev"], temperature=report["temperature"],
                  selected=report.get("selected", "last_layer"),
                  corpus_sha256=report["files"]["data/corpus.jsonl"])
    if (directory/"heads.json").is_file():
        heads = read(directory/"heads.json")
        params.update({k:v for k,v in heads.items() if k in
                       ("count", "context", "polarity", "weight", "mix",
                        "mode", "pair_weight", "use_paper", "penalty", "strength", "rival_weight",
                        "contrast", "interactions", "prior", "signal")})
    mlflow.log_params(params)
    mlflow.log_metrics(metrics(report["scaled"]))
    mlflow.log_metrics({f"raw_{k}":report["raw"][k] for k in ("ece10", "nll", "brier")})
    mlflow.log_artifact(str(path), "evaluation")
    if report.get("architecture") in ("wide", "hard_negative", "passage", "scientific_nli"):
        ranking = report["paired"]["rank"]
        mlflow.log_metrics({f"sentence_{key}":ranking[key] for key in ("hit3","hit6","mrr")})
        candidate = {"wide":"v5", "hard_negative":"v5b", "passage":"v6", "scientific_nli":"v6b"}[report["architecture"]]
        mlflow.log_metric("unseen_accuracy", report["paired"]["unseen"][candidate]["accuracy"])
        if "training_examples" in report:
            mlflow.log_metrics({f"examples_{k}":v for k,v in report["training_examples"].items()})
        if "mining" in report:
            mlflow.log_metrics({f"mined_{key}":v for key,v in report["mining"].items()})
    for suffix in ("audit", "comparison", "loopback", "validation", "ablation", "review"):
        file = Path(f"reports/{name}-{suffix}.json")
        if file.exists():
            mlflow.log_artifact(str(file), "evaluation")
    log_trials(name, report, Path(f"reports/{name}-search.json"))
    mlflow.set_tag("release_sha256", digest(path))


def find_run(name, experiment_id):
    path = release_path(name)/"release.json"
    matches = mlflow.search_runs(experiment_ids=[experiment_id], output_format="list",
        filter_string=f"tags.release_sha256 = '{digest(path)}' AND attributes.status = 'FINISHED'")
    return matches[0] if matches else None


def start(name, source):
    release_path(name)
    return mlflow.start_run(run_name=name, tags={"release":name, "kind":"release",
                           "source":source, "dataset":"SciFact", "split":"dev"})


def sync(name, experiment_id):
    existing = find_run(name, experiment_id)
    if existing:
        return existing.info.run_id
    with start(name, "historical_import") as run:
        log_result(name)
        return run.info.run_id


def train(name):
    directory = release_path(name)
    if directory.exists() or any(Path("reports").glob(f"{name}*.json")):
        raise FileExistsError("Choose a new release name to preserve prior results")
    with start(name, "training"):
        import train_ensemble
        mlflow.log_params({"folds":4, "weights":train_ensemble.WEIGHTS,
                           "min_cv_recall":.60, "min_cv_precision":.55,
                           "fit_claims":723, "calibration_claims":80})
        for file in ("experiments/train_ensemble.py", "experiments/phase13b.py", "src/ensemble.py", "src/strong.py",
                     "requirements-tracking.txt", "requirements.txt", "src/tracking.py"):
            mlflow.log_artifact(file, "training")
        train_ensemble.main(directory)
        log_result(name)
