# Airport ontology proposal

This is a proposal. It does not rewrite AeroScapes, AVSS, or the aircraft datasets. Ambiguous rows stay unmapped until an operator reviews them.

Background is a segmentation label. It is not a bounding-box class.

## Detection instances

aircraft, person, passenger-bus, car, truck, tug, baggage-cart, ground-support-vehicle, emergency-vehicle.

The current Dataset Studio still stores one class, aircraft. A box that is not an aircraft is deleted by the operator. The other names are not selectable yet, because guessing them from COCO or AVSS would merge different things.

## Segmentation and scene context

background, boarding-bridge, runway, taxiway, apron, aircraft-stand, terminal, grass, building.

These are pixel or scene labels. A segmentation class is not automatically a detection box.

## Source rows that are safe to keep distinct

| Source | Raw name | Decision |
| --- | --- | --- |
| COCO / YOLO | airplane | aircraft, detection |
| COCO / YOLO | person | person, detection. Not a passenger role. |
| COCO / YOLO | car | car. Not a tug and not a baggage cart. |
| Local recall | aircraft | aircraft, only after a human saves and approves the box |
| AeroScapes | background | background, segmentation |

## Rows held for review

| Source | Raw name | Why it is not mapped |
| --- | --- | --- |
| COCO / YOLO | bus | A bus is not automatically a passenger bus. |
| COCO / YOLO | truck | An airport truck may be a tug or a truck. |
| AeroScapes | person, car | Pixel classes, not approved detection boxes, and car is not ground-support equipment. |
| AeroScapes | road | Not runway, taxiway, or apron. |
| AeroScapes | vegetation | Not the same as grass. |
| AeroScapes | construction | Not a terminal or a boarding bridge. |
| AeroScapes | obstacle | Not infrastructure and not a vehicle. |
| AVSS | airplane | Mask candidate. Not an approved detection box. |
| AVSS | car, other car, boarding bridge car | The inventory already marks these pairs as needing approval. |
| AVSS | boarding bridge, boarding bridge car | Not the same object. |

## Rejected merges

| Source | Raw name | Rejection |
| --- | --- | --- |
| AeroScapes | drone | Not an aircraft. |
| AeroScapes | boat | Not an aircraft or a ground vehicle. |
| AeroScapes | bike, animal | No matching airport class. |
| AeroScapes | sky | Not folded into background. |

The machine-readable copy is `backend/app/research/detection/ontology.py`. `GET /api/research/ontology` returns it.
