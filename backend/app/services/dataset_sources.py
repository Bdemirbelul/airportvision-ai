"""Public dataset sources checked for this benchmark. Nothing here was downloaded."""

from app.schemas.evaluation import DatasetSource, DatasetSourceFile, DatasetSourceList

RETRIEVED_ON = "2026-11-20"

SOURCES = [
    DatasetSource(
        id="tartanaviation",
        name="TartanAviation vision",
        official_url="https://github.com/castacks/TartanAviation",
        license=(
            "Dataset: CC BY 4.0, as stated in the repository README. "
            "Download-script code: BSD 3-Clause, as stated in the repository LICENSE."
        ),
        access="Public download scripts. The README sample command does not ask for an account.",
        size_note=(
            "The README lists the vision Sample option as one KAGC video, 2.0 GB. "
            "The full vision set is listed as 3.5 TB. The sample was not downloaded."
        ),
        viewpoint="Fixed sensors at KAGC for the vision sequences. Speech and ADS-B also include KBTP.",
        annotations=(
            "Per-frame boxes in the form x1 y1 x2 y2 index distance manufacturer model type, plus ADS-B tracks. "
            "These are not parked, taxiing, takeoff, landing, or unknown interval labels."
        ),
        suitability="Useful later as fixed-camera footage. Not an activity-label set, and the smallest published video sample is 2.0 GB.",
        files=[DatasetSourceFile(name="1_2023-02-22-15-21-49", byte_count=None, sha256=None)],
    ),
    DatasetSource(
        id="mendeley-ga-frames",
        name="General Aviation Aircraft Labeled Image Dataset",
        official_url="https://data.mendeley.com/datasets/wbnsf4ydc5/2",
        license="CC BY 4.0, as stated on the Mendeley dataset page for DOI 10.17632/wbnsf4ydc5.2.",
        access="The public files listing for dataset id wbnsf4ydc5 returned downloadable archives. No extra application step was shown there.",
        size_note="The files listing returned two multi-gigabyte frame archives. They were not downloaded.",
        viewpoint="Runway ends and taxiway-runway connectors at non-towered airports. Contributor: Mohammad Farhadmanesh, University of Utah.",
        annotations="Labeled frames for object detection. The dataset page does not publish the five activity classes as interval labels.",
        suitability="Ground-camera aircraft frames, but the published files are large image archives rather than a small activity-labeled video.",
        files=[
            DatasetSourceFile(
                name="ALL_PNGs layout1.zip",
                byte_count=5_069_517_117,
                sha256="d0f541756da4bd639a228e4292581079b10b3f6ce1395fb01909ee38f72807bc",
            ),
            DatasetSourceFile(
                name="ALL_PNGs layout2.rar",
                byte_count=2_381_367_928,
                sha256="296f24c859fc3943f33cde1275671a12ed5f88d0b4fc1c98af5500831edcac4c",
            ),
        ],
    ),
    DatasetSource(
        id="agvs-t24",
        name="AGVS-T24",
        official_url="http://www.agvs-caac.com/AGVS-T/agvst24.html",
        license="Not stated on the dataset page or the download page retrieved on 2026-11-20. No license was assumed.",
        access=(
            "The paper abstract points to www.agvs-caac.com/AGVS-T/agvst24.html. "
            "The download page did not list a small sample or license terms in the text retrieved for this review."
        ),
        size_note=(
            "The dataset page says 51 long videos, 150,000 frames, and ground truth. "
            "The IEEE abstract says 53 videos and more than 150,000 frames. The set was not downloaded."
        ),
        viewpoint="Airport ground surveillance, including infrared and panoramic modes according to the paper abstract.",
        annotations=(
            "Manual multiple-aircraft tracking ground truth. The page describes takeoff, landing, taxiing, and similar motion "
            "as video content. It does not publish those words as the activity-label schema used here."
        ),
        suitability="Closest public ground-surveillance video set. Tracking boxes are not activity labels, and the license was not stated.",
        files=[],
    ),
]


def list_sources() -> DatasetSourceList:
    return DatasetSourceList(sources=SOURCES, retrieved_on=RETRIEVED_ON)
