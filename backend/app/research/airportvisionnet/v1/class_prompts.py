"""Text prompts for the 18 official classes.

A prompt is not a label. Exclusions stop a near name from becoming an
official class before a person reviews the box.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES


@dataclass(frozen=True)
class ClassGuide:
    name: str
    prompt: str
    synonyms: tuple[str, ...]
    exclusions: tuple[str, ...]
    rare: bool
    connected: bool = False
    unconnected: str | None = None


GUIDES: tuple[ClassGuide, ...] = (
    ClassGuide("aircraft", "airplane", ("aircraft", "aeroplane"), ("jet bridge", "vehicle"), False),
    ClassGuide("tug", "pushback tug tractor", ("tow tug", "pushback tractor"), ("baggage cart", "belt loader"), False),
    ClassGuide(
        "connected-boarding-bridge",
        "jet bridge connected to the aircraft",
        ("aerobridge connected",),
        ("mobile stairs", "building"),
        False,
        True,
        "jet-bridge",
    ),
    ClassGuide(
        "cargo-loading-equipment",
        "pallet cargo loader",
        ("cargo loader",),
        ("belt loader", "conveyor belt vehicle", "baggage cart"),
        False,
    ),
    ClassGuide(
        "connected-catering-truck",
        "catering truck connected to the aircraft",
        ("hi lift catering truck connected",),
        ("fuel truck",),
        False,
        True,
        "catering-truck",
    ),
    ClassGuide(
        "connected-pushback-tug",
        "pushback tug connected to the aircraft nose gear",
        ("tow tug connected",),
        ("fuel truck", "belt loader"),
        False,
        True,
        "tug",
    ),
    ClassGuide("worker", "airport ground crew worker", ("ramp agent",), ("passenger", "safety vest only"), False),
    ClassGuide("safety-vest", "high visibility safety vest", ("reflective vest",), ("the whole person", "cone"), False),
    ClassGuide("cone", "traffic cone", ("safety cone",), ("light pole", "sign"), False),
    ClassGuide("baggage-truck", "baggage truck", ("baggage lorry",), ("baggage cart", "baggage container", "tug cab only"), True),
    ClassGuide("catering-truck", "catering truck", ("hi lift catering truck",), ("fuel truck", "cargo container"), True),
    ClassGuide("fuel-truck", "fuel tanker truck", ("fuel bowser",), ("fuel hose", "water truck"), False),
    ClassGuide("ground-power-unit", "ground power unit", ("gpu cart", "aircraft power cart"), ("the aircraft", "fuel truck"), True),
    ClassGuide("jet-bridge", "passenger jet bridge", ("aerobridge", "passenger boarding bridge"), ("mobile stairs", "terminal building"), True),
    ClassGuide("ramp-loader", "cargo high loader", ("main deck loader",), ("belt loader", "conveyor loader", "baggage cart"), True),
    ClassGuide("rolling-stairway", "mobile passenger stairs", ("airstairs vehicle", "rolling stairs"), ("jet bridge", "fixed building stairs"), True),
    ClassGuide("stairway", "fixed stairway", ("built-in stairs",), ("mobile passenger stairs", "aircraft"), True),
    ClassGuide("tank-hose", "fuel hose", ("refuelling hose",), ("the whole fuel truck", "cable"), True),
)

_BY_NAME = {guide.name: guide for guide in GUIDES}
RARE_CLASS_NAMES = tuple(guide.name for guide in GUIDES if guide.rare)


def official_names() -> tuple[str, ...]:
    names = tuple(name for _class_id, name in DETECTION_CLASSES)
    if names != tuple(guide.name for guide in GUIDES):
        raise RuntimeError("The prompt catalog does not match the 18 detection classes.")
    return names


def grounding_text(names: tuple[str, ...] | None = None) -> str:
    selected = names or official_names()
    return ". ".join(_BY_NAME[name].prompt for name in selected)


def guide_for_phrase(phrase: str) -> ClassGuide | None:
    text = " ".join(phrase.casefold().replace("_", " ").replace("-", " ").split())
    if not text:
        return None
    for guide in GUIDES:
        blocked = any(exclusion in text for exclusion in guide.exclusions)
        if blocked:
            continue
        phrases = (guide.prompt, *guide.synonyms, guide.name.replace("-", " "))
        if any(item.casefold() in text for item in phrases):
            return guide
    return None


def apply_connection_rule(class_name: str, touches_aircraft: bool) -> str | None:
    guide = _BY_NAME[class_name]
    if guide.connected and not touches_aircraft:
        return guide.unconnected
    return class_name
