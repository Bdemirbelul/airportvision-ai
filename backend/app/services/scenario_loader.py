import json
from functools import lru_cache
from pathlib import Path

from app.schemas.simulation import Scenario


@lru_cache
def load_scenario(path: str) -> Scenario:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Scenario.model_validate(data)
