"""Keep incomplete matches out of both gradients and reported scores."""
import json
from pathlib import Path
import time


class LivenessFault(RuntimeError):
    def __init__(self, rows: list[dict]):
        self.rows = rows
        super().__init__(f"Redeal limit reached in {len(rows)} match(es), seed={rows[0]['seed']}")

    def save(self, folder: Path, **context) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"fault_{time.time_ns()}.json"
        with path.open("x", encoding="utf-8") as f:
            json.dump(dict(valid=False, faults=self.rows, **context), f, indent=2)
        return path
