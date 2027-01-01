"""Build the GitHub Pages site from an explicit list of public assets."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
LIVE_URL = "https://veritas.blackground-4756f7f1.westus3.azurecontainerapps.io/"


def build(out):
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").touch()
    for name in ["app.css", "coverage.svg", "visuals.js", "mark.svg", "plate.png", "app.js"]:
        shutil.copyfile(WEB / name, assets / name)
    shutil.copyfile(ROOT / "deploy/examples.json", assets / "examples.json")
    page = (WEB / "index.html").read_text().replace('"/assets/', '"./assets/')
    page = page.replace('href="/docs"', f'href="{LIVE_URL}"')
    page = page.replace("API docs", "Live verifier").replace('<body>', '<body data-demo="examples">')
    page = page.replace("Scientific evidence", "Interactive demo").replace(
        "Check a statement against published research.",
        "Explore nine SciFact claims with precomputed v4 predictions.")
    page = page.replace('for="claim" class="caption">Your claim', 'for="claim" class="caption">Selected example')
    page = page.replace('id="claim" required', 'id="claim" readonly').replace(
        "Enter a scientific claim or choose an example below…", "Choose an example below…")
    page = page.replace("Verify claim", "View result")
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
