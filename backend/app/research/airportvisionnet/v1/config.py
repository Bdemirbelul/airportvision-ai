"""Configuration contracts for AirportVisionNet v1.

Profiles share one mathematical model. Width, depth, and fusion depth are the
only scaling axes. Loss weights and assignment exponents are fixed contracts,
not values searched on the airport dataset.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


SUPPORTED_RESOLUTIONS: tuple[int, ...] = (640, 960, 1280)
STRIDES: tuple[int, ...] = (4, 8, 16, 32)
# Nominal max(width, height) handled first at each stride. A box that does not
# fit a range can still use another level when that level's bins can represent it.
SIZE_RANGES: tuple[tuple[float, float], ...] = ((0.0, 64.0), (64.0, 128.0), (128.0, 256.0), (256.0, 1.0e9))
SCORE_MODES: tuple[str, ...] = ("joint", "factorized")
# ``legacy`` is the historical center-sample assigner. The other two names are
# v1.3 candidates. They do not run unless a caller selects them.
ASSIGNMENT_MODES: tuple[str, ...] = ("legacy", "geometry_adaptive", "task_aligned")
# How far a task-aligned score may move away from geometry. ``progressive``
# reads ``assignment_progress``. None of these values is stored in a checkpoint.
ASSIGNMENT_TRANSITIONS: tuple[str, ...] = ("geometric", "geometry_dominant", "prediction", "progressive")
BACKGROUND_STRATEGIES: tuple[str, ...] = (
    "quality_focal",
    "balanced",
    "hard_negative",
    "hard_negative_per_class",
    "focal_background",
    # v1.3. Opt-in. The five names above keep their historical reductions.
    "positive_relative",
    "class_balanced_hard_negative",
    # v1.4. Opt-in. Hard negatives plus a fixed floor, capped so the budget
    # does not grow with the canvas or with the busiest class.
    "hybrid_background",
)
LOCALIZATION_LOSSES: tuple[str, ...] = ("giou", "ciou")
RANKING_LOSSES: tuple[str, ...] = ("none", "pairwise_capped")


def norm_groups(channels: int) -> int:
    """Largest practical GroupNorm width that divides ``channels``."""
    if channels <= 0:
        raise ValueError("Channel count must be positive.")
    for groups in (32, 16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


@dataclass(frozen=True)
class ModelConfig:
    name: str
    stem_channels: int
    stage_channels: tuple[int, int, int, int]
    stage_depths: tuple[int, int, int, int]
    fused_channels: int
    num_classes: int = 18
    reg_max: int = 32
    expansion: int = 2
    kernel_size: int = 7
    fusion_depth: int = 1
    drop_path_rate: float = 0.0
    checkpoint_stages: bool = False
    loss_cls: float = 1.0
    loss_iou: float = 2.0
    loss_dfl: float = 0.5
    loss_aux: float = 1.0
    focal_gamma: float = 2.0
    assign_topk: int = 8
    assign_alpha: float = 1.0
    assign_beta: float = 6.0
    center_radius: float = 1.5
    center_fraction: float = 0.5
    candidate_budget: int = 64
    assign_pool: int = 32
    background_strategy: str = "quality_focal"
    hard_negative_ratio: int = 3
    # Used only by ``hybrid_background``. Floor is the minimum verified
    # negatives per class. Cap stops that budget from following the busiest class.
    background_floor: int = 32
    background_cap: int = 64
    positive_class_weights: tuple[float, ...] | None = None
    min_predicted_iou: float = 0.1
    nominal_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    distance_prior_bin: int = 4
    foreground_prior: float = 0.01
    fusion_eps: float = 1.0e-4
    distance_frame: str = "stride"
    reference_canvas: int = 640
    level_distance_bias: bool = False
    # ``joint`` is the historical quality-aware class logit. ``factorized`` is the
    # untrained v1.3 candidate s(c) = p(c) * q ** quality_exponent.
    score_mode: str = "joint"
    quality_exponent: float = 1.0
    # Historical box loss is GIoU. CIoU is the v1.4 candidate.
    localization_loss: str = "giou"
    # When true, factorized mode also trains the quality logit toward 0 on the
    # negatives the active strategy selected. Joint mode ignores the flag.
    quality_on_selected_negatives: bool = False
    # ``none`` keeps the historical classification reduction. ``pairwise_capped``
    # is the v1.5 candidate. It is not a measured AP50 gain.
    ranking_loss: str = "none"
    # Historical assignment. Opt-in modes do not change a checkpoint load.
    assignment_mode: str = "legacy"
    assignment_transition: str = "geometric"
    # Used only when ``assignment_transition`` is ``progressive``. A caller sets
    # it. Loading a checkpoint does not.
    assignment_progress: float = 0.0
    # A level coarser than P2 is too coarse when its stride exceeds this multiple
    # of the object span. 0.5 requires the object to cover at least two cells.
    # P2 is never removed by this test, so a sub-cell object can still be supervised.
    geometry_coarse_factor: float = 0.5
    # Reference-frame max side at or below this value is placed before larger
    # objects during conflict resolution. 64 matches the first nominal size bin.
    small_object_span: float = 64.0
    # Requested positives are about ``covered_cells / divisor``, then clipped
    # to ``[1, assign_topk]`` when any valid cell exists. The divisor stops a
    # large box from requesting every interior cell. ``assign_topk`` stops the
    # count from growing with the canvas.
    positive_budget_divisor: int = 4

    def __post_init__(self) -> None:
        if len(self.stage_channels) != 4 or len(self.stage_depths) != 4:
            raise ValueError("The backbone has four stages, one for each of P2, P3, P4, and P5.")
        if self.num_classes < 1:
            raise ValueError("At least one class is required.")
        if self.reg_max < 1:
            raise ValueError("The distance distribution needs at least one positive bin.")
        if not 0 <= self.distance_prior_bin <= self.reg_max:
            raise ValueError("The distance prior bin is outside the distribution.")
        if self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("The large-kernel size must be an odd integer of at least 3.")
        if self.expansion < 1 or self.fusion_depth < 1 or self.assign_topk < 1:
            raise ValueError("Expansion, fusion depth, and top-k must be positive.")
        if self.candidate_budget < 1 or self.assign_pool < 1 or self.hard_negative_ratio < 1:
            raise ValueError("Candidate budget, assignment pool, and hard-negative ratio must be positive.")
        if not 0 < self.center_fraction <= 1:
            raise ValueError("The center-region fraction must lie in (0, 1].")
        if self.background_strategy not in BACKGROUND_STRATEGIES:
            raise ValueError(
                f"Background strategy must be one of {BACKGROUND_STRATEGIES}. "
                "The strategies are alternatives. The default is quality_focal."
            )
        if self.positive_class_weights is not None:
            if len(self.positive_class_weights) != self.num_classes:
                raise ValueError("Positive class weights must have one finite value per class.")
            if any(not math.isfinite(weight) or weight <= 0 for weight in self.positive_class_weights):
                raise ValueError("Positive class weights must be finite and positive.")
        if self.drop_path_rate < 0 or self.drop_path_rate >= 1:
            raise ValueError("Stochastic depth rate must lie in [0, 1).")
        if not 0 < self.foreground_prior < 1:
            raise ValueError("The foreground prior must lie in (0, 1).")
        if min(self.stem_channels, self.fused_channels, *self.stage_channels) < 8:
            raise ValueError("Channels must be at least 8 so GroupNorm has a stable group size.")
        for depth in self.stage_depths:
            if depth < 1:
                raise ValueError("Every stage keeps at least one block. P2 is not removed.")
        if self.nominal_batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("Future batch and accumulation steps must be positive.")
        if self.distance_frame not in {"stride", "reference"}:
            raise ValueError("distance_frame must be 'stride' (v1.0 canvas stride units) or 'reference' (v1.1).")
        if self.score_mode not in SCORE_MODES:
            raise ValueError(f"score_mode must be one of {SCORE_MODES}. The historical mode is joint.")
        if not math.isfinite(self.quality_exponent) or self.quality_exponent < 0:
            raise ValueError("quality_exponent must be finite and at least 0. It composes the detection score. It is not a loss weight.")
        if self.reference_canvas % 32 != 0 or self.reference_canvas < 32:
            raise ValueError("The reference canvas must be a multiple of 32.")
        if self.assignment_mode not in ASSIGNMENT_MODES:
            raise ValueError(f"assignment_mode must be one of {ASSIGNMENT_MODES}. The historical mode is legacy.")
        if self.assignment_transition not in ASSIGNMENT_TRANSITIONS:
            raise ValueError(f"assignment_transition must be one of {ASSIGNMENT_TRANSITIONS}.")
        if not math.isfinite(self.assignment_progress) or not 0.0 <= self.assignment_progress <= 1.0:
            raise ValueError("assignment_progress must lie in [0, 1]. It is an explicit transition state, not a training step.")
        if not math.isfinite(self.geometry_coarse_factor) or self.geometry_coarse_factor <= 0:
            raise ValueError("geometry_coarse_factor must be finite and positive.")
        if not math.isfinite(self.small_object_span) or self.small_object_span <= 0:
            raise ValueError("small_object_span must be finite and positive.")
        if self.positive_budget_divisor < 1:
            raise ValueError("positive_budget_divisor must be at least 1.")
        if self.localization_loss not in LOCALIZATION_LOSSES:
            raise ValueError(f"localization_loss must be one of {LOCALIZATION_LOSSES}. The historical loss is giou.")
        if self.background_floor < 1 or self.background_cap < self.background_floor:
            raise ValueError("background_cap must be at least background_floor, and the floor must be at least 1.")
        if not isinstance(self.quality_on_selected_negatives, bool):
            raise ValueError("quality_on_selected_negatives must be a boolean.")
        if self.ranking_loss not in RANKING_LOSSES:
            raise ValueError(f"ranking_loss must be one of {RANKING_LOSSES}. The historical loss is none.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assert_resolution_divisible(height: int, width: int) -> None:
    if height % 32 != 0 or width % 32 != 0 or height < 32 or width < 32:
        raise ValueError(f"Input {height}x{width} must be a multiple of 32 and at least 32.")
