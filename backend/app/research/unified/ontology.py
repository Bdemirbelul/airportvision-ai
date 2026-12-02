"""Versioned airport class registry.

A source label is usable in training only when its semantic approval is
``approved``. Case spelling is a formatting decision and does not approve a
canonical class. Background is never a detection class.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.research.unified import IGNORE_INDEX, ONTOLOGY_VERSION


@dataclass(frozen=True)
class CanonicalClass:
    class_id: int
    name: str
    role: str
    detection: bool
    segmentation: bool


@dataclass(frozen=True)
class SourceDecision:
    source: str
    raw: str
    written: tuple[str, ...]
    proposed_canonical: str | None
    ambiguity: str
    detection_eligible: bool
    segmentation_eligible: bool
    instance_semantics: str
    human_approval: str
    rationale: str


CLASSES: tuple[CanonicalClass, ...] = (
    CanonicalClass(0, "aircraft", "detection", True, True),
    CanonicalClass(1, "person", "detection", True, False),
    CanonicalClass(2, "car", "detection", True, False),
    CanonicalClass(3, "bus", "detection", True, False),
    CanonicalClass(4, "truck", "detection", True, False),
    CanonicalClass(5, "tug", "detection", True, True),
    CanonicalClass(6, "baggage-cart", "detection", True, False),
    CanonicalClass(7, "ground-support-vehicle", "detection", True, False),
    CanonicalClass(8, "emergency-vehicle", "detection", True, False),
    CanonicalClass(10, "boarding-bridge", "segmentation", False, True),
    CanonicalClass(11, "runway", "segmentation", False, True),
    CanonicalClass(12, "taxiway", "segmentation", False, True),
    CanonicalClass(13, "apron", "segmentation", False, True),
    CanonicalClass(14, "aircraft-stand", "segmentation", False, True),
    CanonicalClass(15, "terminal", "segmentation", False, True),
    CanonicalClass(16, "airport-building", "segmentation", False, True),
    CanonicalClass(17, "vegetation", "segmentation", False, True),
    CanonicalClass(18, "background", "segmentation", False, True),
    CanonicalClass(19, "connected-boarding-bridge", "detection", True, False),
    CanonicalClass(20, "cargo-loading-equipment", "detection", True, False),
    CanonicalClass(21, "connected-catering-truck", "detection", True, False),
    CanonicalClass(22, "connected-pushback-tug", "detection", True, False),
    CanonicalClass(23, "worker", "detection", True, True),
    CanonicalClass(24, "safety-vest", "detection", True, True),
    CanonicalClass(25, "cone", "detection", True, True),
    CanonicalClass(26, "baggage-truck", "detection", True, False),
    CanonicalClass(27, "catering-truck", "detection", True, False),
    CanonicalClass(28, "fuel-truck", "detection", True, False),
    CanonicalClass(29, "ground-power-unit", "detection", True, False),
    CanonicalClass(30, "jet-bridge", "detection", True, False),
    CanonicalClass(31, "ramp-loader", "detection", True, False),
    CanonicalClass(32, "rolling-stairway", "detection", True, False),
    CanonicalClass(33, "stairway", "detection", True, False),
    CanonicalClass(34, "tank-hose", "detection", True, False),
)

# Candidate names that no local approved annotation supports yet.
UNSUPPORTED_UNTIL_ANNOTATED = (
    "truck",
    "baggage-cart",
    "ground-support-vehicle",
    "emergency-vehicle",
    "taxiway",
    "aircraft-stand",
    "airport-building",
)


def _pending(
    raw: str,
    proposed: str | None,
    rationale: str,
    *,
    written: tuple[str, ...] | None = None,
    ambiguity: str = "needs-operator",
) -> SourceDecision:
    return SourceDecision(
        "avss",
        raw,
        written or (raw,),
        proposed,
        ambiguity,
        False,
        False,
        "not-established",
        "pending",
        rationale,
    )


def _case(raw: str, written: tuple[str, ...], proposed: str | None, rationale: str) -> SourceDecision:
    return SourceDecision(
        "avss",
        raw,
        written,
        proposed,
        "formatting",
        False,
        False,
        "not-established",
        "formatting-resolved",
        rationale,
    )


SOURCE_DECISIONS: tuple[SourceDecision, ...] = (
    _case("airport terminal", ("Airport terminal", "airport terminal"), "terminal", "Case spellings are one source label. Mapping that label to terminal is still pending."),
    _pending("airport terminal", "terminal", "Airport terminal is a candidate terminal label. The polygon is not verified."),
    _pending("apron", "apron", "The source word is apron. The polygon is not verified airport-surface ground truth."),
    _case("apron", ("Apron", "apron"), "apron", "Case spellings are one source label. Semantic approval is still pending."),
    _pending("background", "background", "The source word is background. It is not a detection box, and it is not the ignore index."),
    _pending("boarding bridge", "boarding-bridge", "The source word is boarding bridge. It is not boarding bridge car."),
    _case("boarding bridge car", ("Boarding bridge car", "boarding bridge car"), None, "Case spellings are one source label. It is not merged with boarding bridge or car."),
    _pending("boarding bridge car", None, "A boarding bridge car is not a boarding bridge and not a generic car."),
    _pending("bus", "bus", "The source word is bus. It is not automatically a passenger bus, and the polygon is not an approved instance."),
    _pending("car", "car", "Car stays car. It is not other car and not boarding bridge car."),
    _pending("container", None, "No canonical container class is approved."),
    _case("landmark", ("Landmark", "landmark"), None, "Case spellings are one source label. Landmark has no canonical class."),
    _pending("landmark", None, "Landmark is not infrastructure ground truth."),
    _case("lawn", ("Lawn", "lawn"), "vegetation", "Case spellings are one source label. Lawn is not automatically vegetation."),
    _pending("lawn", "vegetation", "Lawn may be broader or narrower than vegetation. The mapping stays pending."),
    _case("liaison road", ("Liaison road", "liaison road"), None, "Case spellings are one source label. Liaison road is not a taxiway."),
    _pending("liaison road", None, "Liaison road is not runway, taxiway, or apron."),
    _case("other car", ("Other Car", "other car"), None, "Case spellings are one source label. Other car is not merged with car."),
    _pending("other car", None, "Other car is a different source name from car."),
    _pending("person", "person", "Person is a candidate instance class. The polygon is not an approved detection box."),
    _pending("plane", "aircraft", "The source word is plane. AVSS polygons are not approved aircraft instances."),
    _case("pole", ("Pole", "pole"), None, "Case spellings are one source label. Pole has no canonical class."),
    _pending("pole", None, "Pole is not a detection or surface class."),
    _case("runway", ("Runway", "runway"), "runway", "Case spellings are one source label. The polygon is not verified runway ground truth."),
    _pending("runway", "runway", "A runway label is not assigned from a model or from a visual guess. This source polygon is still pending."),
    _pending("security post", None, "No canonical security-post class is approved."),
    _pending("signs", None, "Signs are not a detection class and not background."),
    _pending("sky", None, "Sky is not merged into background."),
    _pending("tractor", "tug", "A tractor may be a tug. The words are not treated as the same object."),
    SourceDecision(
        "aircraft-turnaround",
        "Aircraft",
        ("Aircraft",),
        "aircraft",
        "source-definition",
        True,
        False,
        "established",
        "approved",
        "The published class definition is the visible aircraft body, including wings and tail, excluding connected equipment.",
    ),
    SourceDecision(
        "aircraft-turnaround",
        "Connected Bridge",
        ("Connected Bridge",),
        "connected-boarding-bridge",
        "source-definition",
        True,
        False,
        "established",
        "approved",
        "The published rule annotates a boarding bridge only while it is attached. It is not the generic boarding-bridge class, because an unattached bridge is left unlabeled.",
    ),
    SourceDecision(
        "aircraft-turnaround",
        "Cargo Loading Equipment",
        ("Cargo Loading Equipment",),
        "cargo-loading-equipment",
        "source-definition",
        True,
        False,
        "established",
        "approved",
        "The published class is cargo equipment interfacing with the aircraft. It is not a baggage cart and not a generic ground-support vehicle.",
    ),
    SourceDecision(
        "aircraft-turnaround",
        "Connected Catering Truck",
        ("Connected Catering Truck",),
        "connected-catering-truck",
        "source-definition",
        True,
        False,
        "established",
        "approved",
        "The published rule annotates a catering truck only while it is connected. It is not the generic truck class.",
    ),
    SourceDecision(
        "aircraft-turnaround",
        "Connected Pushback Tug",
        ("Connected Pushback Tug",),
        "connected-pushback-tug",
        "source-definition",
        True,
        False,
        "established",
        "approved",
        "The published rule annotates a pushback tug only while it is connected. It is not the generic tug class.",
    ),
)

AEROSCAPES_SEGMENTATION = (
    "background",
    "person",
    "bike",
    "car",
    "drone",
    "boat",
    "animal",
    "obstacle",
    "construction",
    "vegetation",
    "road",
    "sky",
)


@dataclass(frozen=True)
class MappingRecord:
    source: str
    category_id: int | None
    raw: str
    canonical: str | None
    confidence: str
    evidence: str
    verification: str
    detection: bool
    segmentation: bool


def _verified(
    source: str,
    category_id: int,
    raw: str,
    canonical: str,
    evidence: str,
    *,
    segmentation: bool = False,
) -> MappingRecord:
    return MappingRecord(source, category_id, raw, canonical, "high", evidence, "verified", True, segmentation)


def _ambiguous(source: str, category_id: int | None, raw: str, evidence: str) -> MappingRecord:
    return MappingRecord(source, category_id, raw, None, "low", evidence, "ambiguous", False, False)


MAPPINGS: tuple[MappingRecord, ...] = (
    _verified("airport-ground-operations", 1, "aircraft", "aircraft", "The export label is aircraft.", segmentation=True),
    _verified("airport-ground-operations", 2, "airport tug", "tug", "The label says tug. It is not the connected-only pushback class.", segmentation=True),
    _verified("airport-ground-operations", 3, "cone", "cone", "The label is a traffic cone, which has no broader airport class.", segmentation=True),
    _ambiguous("airport-ground-operations", 4, "ground support equipment", "The label mixes unspecified ground equipment. It is not one vehicle class."),
    _verified("airport-ground-operations", 5, "safety vest", "safety-vest", "The project text separates the vest from the worker. It is not a person.", segmentation=True),
    _verified("airport-ground-operations", 6, "worker", "worker", "The label is worker. Passengers are not mentioned, so this is not the person class.", segmentation=True),
    _verified("diploma-2", 1, "airplane", "aircraft", "Airplane is the aircraft label in this export."),
    _verified("diploma-2", 2, "baggage_truck", "baggage-truck", "A baggage truck is not a baggage cart."),
    _verified("diploma-2", 3, "catering_truck", "catering-truck", "The label does not say the truck is connected, so it is not the connected-catering-truck class."),
    _verified("diploma-2", 4, "fuel_truck", "fuel-truck", "The label is a fuel truck."),
    _verified("diploma-2", 5, "ground_power", "ground-power-unit", "The label is ground power equipment."),
    _verified("diploma-2", 6, "jet_bridge", "jet-bridge", "A jet bridge is not merged into the unverified boarding-bridge segmentation class."),
    _ambiguous("diploma-2", 7, "person", "The export contains person boxes, and the README does not say whether every visible person was boxed."),
    _verified("diploma-2", 8, "ramp_loader", "ramp-loader", "A ramp loader is not relabeled as a belt loader or a cargo loader."),
    _verified("diploma-2", 9, "rolling_stairway", "rolling-stairway", "Rolling stairway stays separate from stairway."),
    _verified("diploma-2", 10, "stairway", "stairway", "Stairway stays separate from rolling stairway."),
    _verified("diploma-2", 11, "tank_hose", "tank-hose", "A hose is not a fuel truck."),
    _verified("diploma-2", 12, "tug", "tug", "The label is tug, without a connected-only rule."),
    _ambiguous("aircraft-turnaround", None, "person", "This detection export has no person class."),
    _ambiguous("avss", None, "person", "AVSS person polygons remain pending and the training license is unresolved."),
)


HIERARCHY_PROPOSALS: tuple[dict[str, str], ...] = (
    {
        "parent": "person",
        "child": "airport-worker",
        "source": "airport-ground-operations",
        "raw": "worker",
        "status": "pending-operator",
        "evidence": "The source label is worker. A worker box is not approved as a person until an operator accepts the hierarchy. The training label remains worker.",
    },
)


def mapping_for(source: str, raw: str) -> MappingRecord | None:
    folded = raw.casefold()
    matches = [item for item in MAPPINGS if item.source == source and item.raw.casefold() == folded]
    return matches[0] if matches else None


def class_by_name(name: str) -> CanonicalClass | None:
    return next((item for item in CLASSES if item.name == name), None)


def class_by_id(class_id: int) -> CanonicalClass | None:
    return next((item for item in CLASSES if item.class_id == class_id), None)


def decisions_for(raw: str) -> list[SourceDecision]:
    folded = raw.casefold()
    return [item for item in SOURCE_DECISIONS if item.raw.casefold() == folded or folded in {written.casefold() for written in item.written}]


def semantic_decision(raw: str) -> SourceDecision | None:
    matches = [item for item in decisions_for(raw) if item.ambiguity != "formatting"]
    return matches[0] if matches else None


def formatting_resolved(raw: str) -> bool:
    return any(item.human_approval == "formatting-resolved" for item in decisions_for(raw))


def approved_segmentation_aliases(decisions: tuple[SourceDecision, ...] | list[SourceDecision] | None = None) -> dict[str, int]:
    """Map written source labels to canonical ids only when a human approved them."""
    aliases: dict[str, int] = {}
    for item in decisions if decisions is not None else SOURCE_DECISIONS:
        if item.human_approval != "approved" or not item.segmentation_eligible or not item.proposed_canonical:
            continue
        canonical = class_by_name(item.proposed_canonical)
        if canonical is None or not canonical.segmentation:
            continue
        for written in item.written:
            aliases[written] = canonical.class_id
    return aliases


def registry_document() -> dict[str, object]:
    return {
        "ontologyVersion": ONTOLOGY_VERSION,
        "ignoreIndex": IGNORE_INDEX,
        "backgroundIsDetectionClass": False,
        "classes": [
            {
                "id": item.class_id,
                "name": item.name,
                "role": item.role,
                "detection": item.detection,
                "segmentation": item.segmentation,
            }
            for item in CLASSES
        ],
        "unsupportedUntilAnnotated": list(UNSUPPORTED_UNTIL_ANNOTATED),
        "aeroscapesSegmentationClasses": list(AEROSCAPES_SEGMENTATION),
        "aeroscapesNote": "AeroScapes road is not runway or taxiway. Sky is not background. Drone, boat, bike, and animal are not airport classes.",
        "hierarchyProposals": list(HIERARCHY_PROPOSALS),
        "mappings": [
            {
                "source": item.source,
                "categoryId": item.category_id,
                "raw": item.raw,
                "canonical": item.canonical,
                "confidence": item.confidence,
                "evidence": item.evidence,
                "verification": item.verification,
                "detection": item.detection,
                "segmentation": item.segmentation,
            }
            for item in MAPPINGS
        ],
        "decisions": [
            {
                "source": item.source,
                "raw": item.raw,
                "written": list(item.written),
                "proposedCanonical": item.proposed_canonical,
                "ambiguity": item.ambiguity,
                "detectionEligible": item.detection_eligible,
                "segmentationEligible": item.segmentation_eligible,
                "instanceSemantics": item.instance_semantics,
                "humanApproval": item.human_approval,
                "rationale": item.rationale,
            }
            for item in SOURCE_DECISIONS
        ],
    }
