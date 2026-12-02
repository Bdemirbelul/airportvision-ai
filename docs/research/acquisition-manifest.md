# Acquisition manifest

No dataset was downloaded for this manifest. Local data comes first. A missing class is not a reason to fetch an archive whose license is unresolved.

## Gaps in the data that is already here

| Need | What is on disk | Gap |
| --- | --- | --- |
| Approved aircraft boxes | 16,873 AVSS `plane` polygons, unapproved; 0 approved boxes | Polygons are not instance boxes until a person accepts that reading. |
| Recall benchmark | 24 frames, 0 approved, and they repeat AVSS S4 | Approving them evaluates S4. It does not add a new camera. |
| Person | 2,926 polygons, unapproved | No approved person boxes. |
| Car and other vehicles | `car`, `other car`, `boarding bridge car`, `bus` (21), `tractor` (832) | Names are unresolved. No approved boxes. |
| Truck, baggage cart, emergency vehicle | No source label | Unsupported until an annotation exists. |
| Boarding bridge | 956 polygons in the sequences that contain them | Not approved, and not the same as boarding bridge car. |
| Runway, apron, terminal | Polygons exist | Not verified surfaces. A model prediction cannot fill them in. |
| Taxiway and aircraft stand | No source label with that name | `liaison road` is not a taxiway. |
| Cameras and weather | Five sequences, S5 absent | Folder names are not confirmed cameras. The download-page weather sentences are commented out in the archived HTML and were not used. |

Frame count is not diversity. The 2,596 AVSS frames are five sequences, and one of those sequences is the recall scene.

## Candidates, not downloads

| Candidate | Why it is listed | License and next step |
| --- | --- | --- |
| Remaining AVSS sequences S5 and S7–S20 | The archived download page lists them. S5's sample prefix `057` is not local. | License text was not on the pages retrieved on 2026-11-23. Do not download until that permission is recorded. Estimated size is not invented here. |
| AeroScapes, already local | Aerial semantic classes, 3,269 pairs, CC BY-SA. | Already present. Road, sky, drone, boat, bike, and animal stay unmapped. |
| A general COCO airplane box | Would not be an airport ground camera. | Not requested and not downloaded. |

Anything else waits for a source page, a license, and an explicit approval to download.
