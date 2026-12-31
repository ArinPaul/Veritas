# Phase 16 · Public deployment

## 1. Size the live service

The v4 Docker container used 2.02 GiB locally after inference on Arm64. The mounted release bundle uses about 866 MiB of disk. Start with one worker, two CPU cores and 4 GiB of RAM. Measure memory again on the target host. Allow additional disk for Docker layers and upgrades.

## 2. Choose the deployment

| Option | What runs | Limitation |
|---|---|---|
| [Oracle Always Free A1](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) | Existing Arm64 Docker service | Regional capacity and idle VM reclamation |
| [Modal](https://modal.com/pricing) | FastAPI and a packaged model | Overage charges can apply |
| [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages) | Interactive browser and nine saved checks | No live Python runtime |

## 3. Prepare a live deployment

1. Confirm that the chosen account can provision the target resources within its free allowance.
2. Build the release using the [v4 setup](../README.md#build-the-v4-service). Keep the bundle outside Git. On an Arm VM, transfer only the release bundle and application source over SSH. Keep the release path and relative filenames intact for manifest verification.
3. Start the existing Compose stack with the commands in [Phase 15](PHASE15.md). Keep the service bound to loopback. Configure an HTTPS reverse proxy with request size and rate limits. Keep SSH restricted to the operator. Leave MLflow private.
4. Check that GET /ready returns v4, GET /model reports 5,183 abstracts and POST /verify handles a fresh statement. Confirm that the genetics benchmark returns CONTRADICT with review requested. Open its abstract in a browser.
5. Check the public URL from a separate network before sharing it. Verify that the model still responds with the development machine offline.

## 4. Build a static preview independently

Run from the repository root. Regenerate examples only when the v4 model is running locally. The build and tests can use the saved snapshot without inference.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/experiments"
python deploy/pages.py
python -m unittest tests.test_pages
preview=$(mktemp -d)
python deploy/build.py "$preview"
python -m http.server 8090 --bind 127.0.0.1 --directory "$preview"
```

Open [the preview](http://127.0.0.1:8090/). Use **View result**, **Read abstract** and **Shuffle** to inspect all three prediction classes. Only publish the generated directory. It contains the browser assets, example results, model summary and cited SciFact abstracts. It contains no model weights, user history or credentials.
