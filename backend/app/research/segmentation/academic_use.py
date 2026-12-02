"""Academic-use determination from retrieved source pages.

Operator statements are stored separately and are not treated as the permission
text. This module does not invent license wording, does not infer commercial or
redistribution rights, and does not mark a class map or a camera group verified.
"""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

GRANT_PATTERNS = (
    re.compile(r"students?\s+(?:may|can|are allowed to|are permitted to)\s+use", re.IGNORECASE),
    re.compile(r"(?:may|can)\s+be\s+used\s+for\s+(?:academic|non-?commercial)\s+research", re.IGNORECASE),
    re.compile(r"for\s+academic\s+research\s+only", re.IGNORECASE),
    re.compile(r"academic\s+use\s+only", re.IGNORECASE),
    re.compile(r"non-?commercial\s+research(?:\s+only)?", re.IGNORECASE),
    re.compile(r"available\s+for\s+(?:academic|non-?commercial)\s+(?:research|use)", re.IGNORECASE),
    re.compile(r"permitted\s+for\s+academic", re.IGNORECASE),
    re.compile(r"research\s+purposes\s+only", re.IGNORECASE),
    re.compile(r"only\s+for\s+(?:academic\s+)?research", re.IGNORECASE),
    re.compile(r"free\s+for\s+(?:academic|research)\s+use", re.IGNORECASE),
)
COMMERCIAL_FORBIDDEN = re.compile(
    r"non-?commercial|not\s+for\s+commercial|no\s+commercial\s+use|commercial\s+use\s+is\s+not",
    re.IGNORECASE,
)
COMMERCIAL_ALLOWED = re.compile(r"commercial\s+use\s+is\s+(?:allowed|permitted)", re.IGNORECASE)
REDISTRIBUTION_FORBIDDEN = re.compile(
    r"(?:may|must)\s+not\s+(?:redistribute|share|republish)|redistribution\s+is\s+(?:not|forbidden)",
    re.IGNORECASE,
)
REDISTRIBUTION_ALLOWED = re.compile(r"(?:may|can)\s+redistribute", re.IGNORECASE)
TAG = re.compile(r"<[^>]+>")
SCRIPT = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
STYLE = re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
SPACE = re.compile(r"\s+")
SENTENCE = re.compile(r".+?[.!?](?:\s|$)")


def visible_text(raw: str) -> str:
    stripped = COMMENT.sub(" ", STYLE.sub(" ", SCRIPT.sub(" ", raw)))
    return SPACE.sub(" ", html.unescape(TAG.sub(" ", stripped))).strip()


def academic_use_determination(
    pages: list[dict[str, object]],
    *,
    operator_statement: str,
    local_checks: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Judge academic use from page text only.

    ``pages`` entries need ``url`` and ``text``. ``sha256``, ``httpStatus``,
    and ``retrievedAt`` are copied into the evidence record when present.
    """

    reviewed = []
    grants = []
    for page in pages:
        text = visible_text(str(page.get("text") or ""))
        page_grants = _matching_sentences(text, GRANT_PATTERNS)
        grants.extend({"url": page.get("url"), "sentence": sentence} for sentence in page_grants)
        reviewed.append(
            {
                "url": page.get("url"),
                "retrievedAt": page.get("retrievedAt"),
                "httpStatus": page.get("httpStatus"),
                "sha256": page.get("sha256") or hashlib.sha256(str(page.get("text") or "").encode("utf-8")).hexdigest(),
                "bytes": page.get("bytes") if page.get("bytes") is not None else len(str(page.get("text") or "").encode("utf-8")),
                "grantSentences": page_grants,
                "descriptiveSentences": _descriptive_sentences(text),
            }
        )
    academic = bool(grants)
    combined = " ".join(item["sentence"] for item in grants)
    commercial = _explicit_flag(combined, COMMERCIAL_ALLOWED, COMMERCIAL_FORBIDDEN)
    redistribution = _explicit_flag(combined, REDISTRIBUTION_ALLOWED, REDISTRIBUTION_FORBIDDEN)
    missing = []
    if not academic:
        missing.append(
            "An explicit permission sentence, on the official AVSS pages or in a file shipped with the download, "
            "that permits students or academic researchers to use the dataset. "
            "A purpose statement that the dataset serves as a research resource is not that permission. "
            "The word students on these pages refers to people who created the ground truth."
        )
    if commercial == "unresolved":
        missing.append("An explicit commercial-use grant or prohibition. None was inferred from the academic-use question.")
    if redistribution == "unresolved":
        missing.append("An explicit redistribution grant or prohibition. None was inferred.")
    return {
        "academicUseAuthorized": academic,
        "academicTrainingUse": "allowed" if academic else "unresolved",
        "commercialUse": commercial,
        "redistribution": redistribution,
        "licenseText": grants[0]["sentence"] if grants else "",
        "grantSentences": grants,
        "operatorConfirmation": {
            "statement": operator_statement,
            "usedAsPermissionText": False,
            "note": "The operator statement is a lead. It is not the retrieved permission text.",
        },
        "pages": reviewed,
        "localChecks": local_checks or [],
        "mappingVerified": False,
        "officialAvssClassIds": False,
        "groupsConfirmed": False,
        "physicalCamerasKnown": False,
        "polygonApprovalsInvented": False,
        "trainingGateOpened": False,
        "trainingAuthorized": False,
        "missingEvidence": missing,
        "note": (
            "Academic use is authorized only when a retrieved page contains an explicit permission sentence. "
            "This record does not set a class map to verified, does not confirm cameras, and does not open the training gate."
            if not academic
            else "The retrieved text contains an explicit academic-use sentence. Commercial use and redistribution stay unresolved unless that sentence states them. The training gate stays closed until the dataset header is updated without forging verification."
        ),
    }


def determination_from_files(
    manifest: list[dict[str, object]],
    *,
    operator_statement: str,
    local_checks: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Load archived responses listed in a retrieval manifest."""

    pages = []
    for item in manifest:
        path = Path(str(item["path"]))
        raw = path.read_bytes()
        pages.append(
            {
                "url": item.get("url"),
                "retrievedAt": item.get("retrievedAt"),
                "httpStatus": item.get("httpStatus"),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "text": raw.decode("utf-8", errors="replace"),
            }
        )
    return academic_use_determination(pages, operator_statement=operator_statement, local_checks=local_checks)


def _matching_sentences(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    found = []
    for sentence in _sentences(text):
        if any(pattern.search(sentence) for pattern in patterns):
            found.append(sentence.strip())
    return found


def _descriptive_sentences(text: str) -> list[str]:
    markers = ("research resource", "students participated", "students were involved", "contact us for full dataset")
    found = []
    for sentence in _sentences(text):
        lowered = sentence.casefold()
        if any(marker in lowered for marker in markers):
            found.append(sentence.strip())
    return found


def _sentences(text: str) -> list[str]:
    if not text:
        return []
    return SENTENCE.findall(text)


def _explicit_flag(text: str, allowed: re.Pattern[str], forbidden: re.Pattern[str]) -> str:
    if not text:
        return "unresolved"
    if allowed.search(text):
        return "allowed"
    if forbidden.search(text):
        return "forbidden"
    return "unresolved"
