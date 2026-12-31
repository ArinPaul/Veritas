# Phase 15 · Interactive claim verification

[Open Veritas locally](http://127.0.0.1:8077/) · [Model insights](http://127.0.0.1:8077/#insights) · [API reference](http://127.0.0.1:8077/docs)

## 1. Start the workspace

With the v4 assets from the [setup guide](../README.md#build-the-v4-service), run the commands below from the project root. Skip this step if Docker is already serving the updated interface.

```bash
bash package-v4.sh
docker compose -f compose.yaml -f compose.v4.yaml up --build -d --wait
```

For frontend development without Docker use the following on a separate port. Open http://127.0.0.1:8085/ and refresh after saving changes in web/. Restart Uvicorn for Python changes.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
RUN=runs/v4 python -m uvicorn --app-dir src api:app --host 127.0.0.1 --port 8085 --no-access-log
```

## 2. Verify one claim

Select the **Radiology** example. It fills the input so you can edit the text. Select **Verify claim** or press Command + Enter on macOS or Ctrl + Enter elsewhere. The browser submits the claim to the same FastAPI service that served the page.

For SciFact claim 1339, the local v4 model assigned 87.73% to contradiction, 8.27% to insufficient evidence and 4.00% to support. This clears the 80% threshold. Find the word “reduced” in the source sentence and compare it with “raises” in the claim. Use **Shuffle** twice to reach the genetics example, which falls below the review threshold.

## 3. Inspect the evidence

Expand each of the three retrieved passages. Choose **Read abstract** to inspect the selected sentence in the full SciFact abstract. The displayed sentence count starts at one, while the API uses zero-based indices. The separate **Model context** section shows the additional text supplied for contextual scoring. Its paper ID can differ from the top reranked candidate.

Select **New claim** and try the **Neuroscience** example. V4 returned 83.9% support locally. Check the population described in the top paper and compare it with the wording of the claim. Try making the claim more specific and repeat the check. The examples are benchmark inputs, not clinical advice.

## 4. Compare checks and model performance

**History** keeps up to 30 distinct checks in the current tab using session storage when available. Reopen a result without rerunning inference. Use **Clear history** to remove saved checks. The service receives claims for inference. No server-side history database is added. The theme preference uses local storage separately.

**Model insights** reads the loaded release report. Its metrics describe development-set performance, not the claims in this browser. For v4, read the contradiction row of the confusion matrix. Among 64 annotated contradictions the model predicted 37 against, five for and 22 with insufficient evidence. The last group shows why recall remains limited.

## 5. Trace the implementation

| File | Responsibility |
|---|---|
| [web/index.html](../web/index.html) | Navigation, claim form and accessible dialog |
| [web/app.js](../web/app.js) | Requests, examples, history, results, evidence and metrics |
| [web/app.css](../web/app.css) | Responsive layouts, focus indicators, themes and reduced motion |
| [web/visuals.js](../web/visuals.js) | Inline navigation and subject icons |
| [web/plate.png](../web/plate.png) | Original microscope illustration generated with ImageGen |
| [api.py](../src/api.py) | Serves static files, predictions, metadata and abstracts |
| [test_frontend.py](../tests/test_frontend.py) | Asset and endpoint contract tests |

The frontend uses native browser modules and requires no Node build. It renders returned text as text nodes. The page only loads local resources. The model endpoint exposes selected evaluation statistics and the loaded corpus size. The paper endpoint returns a title and abstract from the same index as the verifier.

| Request | Purpose |
|---|---|
| GET / | Open the interface |
| GET /model | Read version, evaluation metrics and review threshold |
| POST /verify | Run inference on a single claim |
| GET /papers/{doc_id} | Retrieve the corresponding SciFact abstract |

## 6. Test and operate

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python -m unittest tests.test_frontend -v
RUN=runs/v4 INTEGRATION=1 python -m unittest -v
```

The automated tests exercise the API contract. Browser checks cover example selection, evidence highlighting, theme switching, history and responsive layout. The service accepts one inference per worker at a time. A busy response asks the user to try again. The interface has a 30-second request timeout.

The updated Docker image includes the UI. Previously registered MLflow artifacts retain their original API and assets. New model packages built by the updated registry code include the web directory. This deployment is local to the host.
