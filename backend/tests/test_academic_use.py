from app.research.segmentation.academic_use import academic_use_determination
from app.research.segmentation.coverage import rank_painted_assignments

OPERATOR = (
    "The operator confirms that the source explicitly permits students to use the dataset for academic research."
)
RESEARCH_RESOURCE = (
    "AVSS serves both as a research resource for airport semantic segmentation and a robustness evaluation "
    "tool for segmentation algorithms in practical applications."
)
ANNOTATORS = (
    "A total of twenty-one students participated in the work of ground truth generation, which took several months."
)


def test_research_resource_sentence_does_not_authorize_training():
    decision = academic_use_determination(
        [{"url": "http://www.agvs-caac.com/avss/avss.html", "text": f"<p>{RESEARCH_RESOURCE} {ANNOTATORS}</p>"}],
        operator_statement=OPERATOR,
    )

    assert decision["academicUseAuthorized"] is False
    assert decision["academicTrainingUse"] == "unresolved"
    assert decision["licenseText"] == ""
    assert decision["commercialUse"] == "unresolved"
    assert decision["redistribution"] == "unresolved"
    assert decision["trainingAuthorized"] is False
    assert decision["trainingGateOpened"] is False
    assert decision["mappingVerified"] is False
    assert decision["officialAvssClassIds"] is False
    assert decision["groupsConfirmed"] is False
    assert decision["operatorConfirmation"]["usedAsPermissionText"] is False
    assert decision["operatorConfirmation"]["statement"] == OPERATOR
    assert any("research resource" in sentence for sentence in decision["pages"][0]["descriptiveSentences"])
    assert any("students participated" in sentence for sentence in decision["pages"][0]["descriptiveSentences"])
    assert decision["pages"][0]["grantSentences"] == []


def test_explicit_student_sentence_authorizes_academic_use_only():
    sentence = "Students may use this dataset for academic research."
    decision = academic_use_determination(
        [{"url": "http://example.test/terms", "text": f"<p>{sentence} Contact the authors for other uses.</p>"}],
        operator_statement=OPERATOR,
    )

    assert decision["academicUseAuthorized"] is True
    assert decision["academicTrainingUse"] == "allowed"
    assert decision["licenseText"] == sentence
    assert decision["commercialUse"] == "unresolved"
    assert decision["redistribution"] == "unresolved"
    assert decision["mappingVerified"] is False
    assert decision["groupsConfirmed"] is False
    assert decision["trainingGateOpened"] is False
    assert decision["officialAvssClassIds"] is False


def test_painted_split_prefers_shared_train_and_test_classes():
    painted = {
        "001": {1, 2, 6, 8, 9, 10, 12, 13, 14, 19},
        "002": {0, 1, 2, 6, 8, 9, 10, 13, 14, 15, 18},
        "003": {1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18},
        "004": {0, 1, 2, 3, 8, 9, 10, 11, 13, 14, 15, 18, 19},
        "006": {1, 2, 4, 6, 9, 12, 13, 14, 17, 18, 19},
    }
    frames = {"001": 755, "002": 735, "003": 199, "004": 239, "006": 668}
    ranked = rank_painted_assignments(painted, frames)
    best = ranked[0]

    assert best["train"] == ["001", "004", "006"]
    assert best["val"] == "002"
    assert best["test"] == "003"
    assert best["sequenceOverlap"] is False
    assert best["physicalCamerasKnown"] is False
    assert best["groupsConfirmed"] is False
    assert len(best["supervisedTestClasses"]) == 14
    assert best["missingClasses"]["train"] == [5, 7, 16]
    exported = next(item for item in ranked if item["train"] == ["001", "002", "003"] and item["test"] == "004")
    assert len(exported["supervisedTestClasses"]) < len(best["supervisedTestClasses"])
