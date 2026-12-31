import json
import time
from pathlib import Path
from engine import digest, rows, split
from evidence import Extractor

if __name__ == "__main__":
    path = Path("runs/v1")
    engine = Extractor(path)
    for name, dataset in zip(["fit", "held", "dev"], [*split(), rows("data/claims_dev.jsonl")]):
        target = Path(f"runs/{name}-{digest('evidence.py')[:12]}.jsonl")
        with target.open("w") as stream:
            for row in dataset:
                start = time.perf_counter()
                record = engine.extract(row["claim"])
                record.update(id=row["id"], ms=(time.perf_counter()-start)*1000)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
