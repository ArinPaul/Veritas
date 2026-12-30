"""MLflow pyfunc entry point. A private working directory isolates each release."""
import json
import os
import subprocess
import sys

import mlflow
import pandas as pd


class VeritasModel(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input, params=None):
        claims = model_input["claim"].tolist()
        if any(not isinstance(c, str) or not 3 <= len(c.strip()) <= 500 for c in claims):
            raise ValueError("Each claim must have 3 to 500 characters")
        # Existing Veritas engines resolve assets against their working directory.
        # Never change the MLflow server's process-wide working directory.
        result = subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path.insert(0, '.'); import batch_inference"],
            cwd=context.artifacts["bundle"], input=json.dumps(claims),
            capture_output=True, text=True, timeout=180+10*len(claims),
            env={**os.environ, "HF_HUB_OFFLINE":"1", "PYTHONDONTWRITEBYTECODE":"1"})
        if result.returncode:
            raise RuntimeError(result.stderr[-1500:])
        return pd.DataFrame(json.loads(result.stdout))


mlflow.models.set_model(VeritasModel())
