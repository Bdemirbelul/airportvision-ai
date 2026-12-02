"""Experiment configuration and provenance.

A record written here cites formula ids and parameter values. ``measured`` is
false. The file is not an accuracy result.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from app.research import RESEARCH_SPEC_VERSION
from app.research.formulas import FORMULA_IDS, FormulaParameters
from app.schemas.common import ApiModel

EXPERIMENT_ID = r"^[a-z0-9][a-z0-9-]{0,63}$"
INTEGER_PARAMETERS = {"min_steps"}
NOT_A_MEASUREMENT = (
    "This record cites a specification and the inputs that would be used. "
    "It is not a measured accuracy, speed, or runway result."
)


class ExperimentConfig(ApiModel):
    experiment_id: str = Field(pattern=EXPERIMENT_ID)
    method: Literal["baseline-temporal-rules", "proposed-evidence"]
    seed: int
    parameters: dict[str, float] = Field(default_factory=dict)
    dataset_ids: list[str] = Field(default_factory=list)
    formula_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def known_formulas(self) -> ExperimentConfig:
        unknown = [item for item in self.formula_ids if item not in FORMULA_IDS]
        if unknown:
            raise ValueError(f"Unknown formula id: {', '.join(unknown)}")
        if self.method == "proposed-evidence" and not self.formula_ids:
            raise ValueError("A proposed-evidence experiment must cite at least one formula id.")
        if self.method == "baseline-temporal-rules" and self.formula_ids:
            raise ValueError("The baseline experiment does not cite the proposed formulas.")
        return self


class ExperimentRecord(ApiModel):
    config: ExperimentConfig
    spec_version: str = RESEARCH_SPEC_VERSION
    created_at: str
    code_revision: str | None = None
    input_hashes: dict[str, str]
    measured: Literal[False] = False
    statement: str = NOT_A_MEASUREMENT


def parameter_mapping(parameters: FormulaParameters) -> dict[str, float]:
    return {key: float(value) for key, value in asdict(parameters).items()}


def formula_parameters_from_mapping(values: dict[str, float]) -> FormulaParameters:
    known = {item.name for item in fields(FormulaParameters)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown formula parameter: {', '.join(unknown)}")
    data: dict[str, float | int] = {}
    for name, raw in values.items():
        if name in INTEGER_PARAMETERS:
            if isinstance(raw, float) and not raw.is_integer():
                raise ValueError(f"{name} must be an integer")
            data[name] = int(raw)
        else:
            data[name] = float(raw)
    return FormulaParameters(**data)


def build_record(
    config: ExperimentConfig,
    *,
    created_at: str | None = None,
    code_revision: str | None = None,
    extra_hashes: dict[str, str] | None = None,
) -> ExperimentRecord:
    """Assemble a provenance record. The caller supplies time and revision so tests stay deterministic."""

    payload = config.model_dump(mode="json", by_alias=True)
    hashes = {"config": _sha256(payload)}
    if extra_hashes:
        hashes.update(extra_hashes)
    return ExperimentRecord(
        config=config,
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        code_revision=code_revision,
        input_hashes=hashes,
    )


def write_experiment(directory: Path, record: ExperimentRecord) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{record.config.experiment_id}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(record.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
    os.replace(temporary, target)
    return target


def read_experiment(path: Path) -> ExperimentRecord:
    return ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))


def working_tree_revision(cwd: Path | None = None) -> str | None:
    """Return HEAD when git is available. A missing git command leaves the revision empty."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    revision = result.stdout.strip()
    return revision or None


def _sha256(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
