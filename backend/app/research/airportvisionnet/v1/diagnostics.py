"""Assignment diagnostics. Failures stay visible."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AssignmentReport:
    objects: int = 0
    placed: int = 0
    unmatched: int = 0
    collisions: int = 0
    fallback_cells: int = 0
    outside_canvas: int = 0
    unrepresentable: int = 0
    positives_per_level: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    positives_per_class: list[int] = field(default_factory=list)
    preferred_levels: list[int] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    strategy: str = "legacy"
    positive_budgets: list[int] = field(default_factory=list)
    objects_per_level: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    coverage_lost: int = 0
    predictions_received: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "objects": self.objects,
            "placed": self.placed,
            "unmatched": self.unmatched,
            "collisions": self.collisions,
            "fallbackCells": self.fallback_cells,
            "outsideCanvas": self.outside_canvas,
            "unrepresentable": self.unrepresentable,
            "positivesPerLevel": list(self.positives_per_level),
            "positivesPerClass": list(self.positives_per_class),
            "preferredLevels": list(self.preferred_levels),
            "reasons": list(self.reasons),
            "strategy": self.strategy,
            "positiveBudgets": list(self.positive_budgets),
            "objectsPerLevel": list(self.objects_per_level),
            "coverageLost": self.coverage_lost,
            "predictionsReceived": self.predictions_received,
        }
