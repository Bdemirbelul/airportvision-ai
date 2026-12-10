"""Verified-negative alignment. The shipped ontology supplies none.

Training uses the masked objective

    L_masked = -z[y] + logsumexp(z[S])

where S is the source-supervised foreground classes plus the no-object logit.
``_log_probabilities`` writes a constant into every logit outside S before
the log-softmax, so those logits are not in the graph and their gradient is
exactly zero.

A verified negative would be a class that is known to be the wrong label for
that matched object. Ontology 0.4.0 and the source matrix do not contain that
relation. ``verified_negative_names`` therefore returns an empty list.
``accepted_negatives`` rejects any proposed negative, including the three
unproven object-state pairs and worker versus safety-vest.

``alignment_loss`` is the candidate softplus penalty. It is not called by the
trainer. An empty negative set returns zero and does not touch the graph.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.supervision import (
    RELATED_NOT_PROVEN_EXCLUSIVE,
    class_names,
    supervision_matrix,
)

PROTECTED_OVERLAP = (("worker", "safety-vest"),)
MARGIN = 1.0

# Fixed from the 128-image object counts before any alignment candidate is scored.
# A frequent class has at least 30 supervised boxes on that frozen manifest.
FREQUENT_SUPPORT = 30
SCREENING = {
    "unrestrictedAp50Gain": 0.03,
    "foreignWinnerRelativeDrop": 0.30,
    "precisionRecallDrop": 0.02,
    "ap50To95Drop": 0.02,
    "frequentClassAp50Drop": 0.03,
    "centerErrorIncrease": 0.10,
    "frequentSupport": FREQUENT_SUPPORT,
    "branchesRun": False,
    "reason": "Ontology 0.4.0 has no verified-negative relation, so E0, E1, and E2 were not trained.",
}


def _partners(class_name: str) -> set[str]:
    protected = set()
    for left, right in (*RELATED_NOT_PROVEN_EXCLUSIVE, *PROTECTED_OVERLAP):
        if class_name == left:
            protected.add(right)
        elif class_name == right:
            protected.add(left)
    return protected


def verified_negative_names(class_name: str) -> list[str]:
    """Classes proven to be the wrong label for one object of this class.

    The proof is not in the ontology. Every call returns an empty list.
    """
    if class_name not in class_names():
        raise KeyError(class_name)
    return []


def coverage() -> dict[str, object]:
    names = class_names()
    matrix = supervision_matrix()
    return {
        "ontologyVersion": "airportvision-ontology-0.4.0",
        "verifiedNegativeRelations": 0,
        "classesWithVerifiedNegatives": 0,
        "detectorClasses": len(names),
        "sourceCells": sum(len(row) for row in matrix.values()),
        "unknownCells": sum(1 for row in matrix.values() for state in row.values() if state == "unknown"),
        "verifiedForegroundCells": sum(
            1 for row in matrix.values() for state in row.values() if state == "verified-foreground"
        ),
        "protectedPairs": [list(pair) for pair in (*RELATED_NOT_PROVEN_EXCLUSIVE, *PROTECTED_OVERLAP)],
        "statesPresent": sorted({state for row in matrix.values() for state in row.values()}),
    }


def accepted_negatives(class_name: str, proposed: list[str]) -> list[str]:
    """Return verified negatives. Any current proposal is rejected."""
    if class_name not in class_names():
        raise KeyError(class_name)
    protected = _partners(class_name)
    verified = set(verified_negative_names(class_name))
    for name in proposed:
        if name not in class_names():
            raise KeyError(name)
        if name == class_name or name in protected:
            raise ValueError(f"{name} is protected from negative supervision on a {class_name} object.")
        if name not in verified:
            raise ValueError(f"{name} is not a verified negative of {class_name}.")
    return [name for name in proposed if name in verified]


def alignment_loss(
    logits: torch.Tensor,
    positive: int,
    negatives: list[int],
    *,
    margin: float = MARGIN,
) -> torch.Tensor:
    """Mean softplus(z[c] - z[y] + margin) for one matched query.

    ``negatives`` are foreground indexes. An empty list returns a detached zero.
    """
    if margin < 0:
        raise ValueError("The alignment margin cannot be negative.")
    if logits.ndim != 1:
        raise ValueError("Alignment expects one query logit vector.")
    foreground = int(logits.shape[0]) - 1
    if not negatives:
        return logits.detach().new_zeros(())
    if positive < 0 or positive >= foreground:
        raise ValueError("The positive class must be a foreground index.")
    if any(index < 0 or index >= foreground or index == positive for index in negatives):
        raise ValueError("A verified negative must be a different foreground class.")
    chosen = logits[list(negatives)]
    return nn.functional.softplus(chosen - logits[positive] + margin).mean()


def batch_alignment(
    logits: torch.Tensor,
    labels: torch.Tensor,
    negatives: list[list[int]],
    *,
    margin: float = MARGIN,
) -> torch.Tensor:
    """Mean alignment over matched objects that have at least one negative."""
    if int(labels.shape[0]) != len(negatives):
        raise ValueError("Each matched object needs one negative list.")
    terms = [
        alignment_loss(logits[index], int(labels[index]), row, margin=margin)
        for index, row in enumerate(negatives)
        if row
    ]
    if not terms:
        return logits.detach().new_zeros(())
    return torch.stack(terms).mean()


def total_with_alignment(
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    image_size: tuple[int, int],
    *,
    lambda_align: float = 0.0,
    margin: float = MARGIN,
    explicit_negatives: list[list[list[int]]] | None = None,
) -> torch.Tensor:
    """Original set loss plus an optional alignment term.

    ``lambda_align`` of zero, or an omitted negative list, returns the original
    total. The ontology path passes no negatives, so the added term is zero.
    """
    if lambda_align < 0:
        raise ValueError("Alignment weight cannot be negative.")
    base = set_criterion(outputs, targets, image_size, background_norm="matched")
    if lambda_align == 0.0 or not explicit_negatives:
        return base.total
    if len(explicit_negatives) != len(targets):
        raise ValueError("Alignment negatives must follow the batch.")
    terms = []
    for index, target in enumerate(targets):
        labels = target["labels"]
        assert isinstance(labels, torch.Tensor)
        groups = explicit_negatives[index]
        if len(groups) != int(labels.shape[0]):
            raise ValueError("Alignment negatives must follow the ground-truth objects.")
        roles = supervision_roles(
            outputs["logits"][index].float(),
            outputs["boxes"][index].float(),
            target,
            image_size,
        )
        chosen_groups = [groups[int(item)] for item in roles["target_index"].tolist()]
        if not any(chosen_groups):
            continue
        terms.append(
            batch_alignment(
                outputs["logits"][index].float()[roles["query_index"]],
                labels[roles["target_index"]],
                chosen_groups,
                margin=margin,
            )
        )
    if not terms:
        return base.total
    return base.total + lambda_align * torch.stack(terms).mean()
