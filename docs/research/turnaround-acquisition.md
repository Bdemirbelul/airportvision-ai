# Turnaround acquisition

Sprint 9.0B downloaded one authorized airport detection set and left the other four sources behind the Roboflow login. No model was trained. Production weights were not changed. AVSS training flags were not changed.

## Sources

| Source | Page license | Images on the page | Result |
| --- | --- | ---: | --- |
| diploma-2, Airport GSE | CC BY 4.0 | 1,870 | Not downloaded. `.../dataset/1/download/coco` opens a login dialog. No Roboflow API key is configured. |
| Airport Ground Operations | CC BY 4.0 | 4,054 | Not downloaded. Same login wall. Version 2 also applies flips, rotation, brightness, blur, and noise, so its 6,892 count is not the raw image count. |
| aircraft-turnaround, Roboflow 100-VL | MIT | 1,002 | Downloaded. |
| test airport autonomous navigation | CC BY 4.0 | 190 | Not downloaded. Same login wall. Semantic segmentation, 36 classes. |
| Airport Semantic Segmentation, Yifan Gu | MIT | 91 | Not downloaded. Same login wall. No public archive was found. |

CC BY 4.0 permits academic use with attribution. The files themselves are not on disk, because the official export requires an account and there is no configured key.

## Downloaded set

The Universe zip requires a login. The same MIT project is in the public RF100-VL redistribution at `https://huggingface.co/datasets/LibreYOLO/rf100-vl`, file `aircraft-turnaround-dataset.tar`. The downloaded archive is 119,224,320 bytes and SHA-256 `fbc9c4ee8a39858fd7a6e3737a3287b1129e5ab269017c9a1d320161c1ab80b6`, which matches the published Git LFS object. The archive's own `README.dataset.txt` says `License: MIT`.

The extracted files are under `backend/data/external/sources/aircraft-turnaround/`. That directory is gitignored.

| Check | Result |
| --- | ---: |
| Images decoded | 1,002 |
| Unique SHA-256 | 1,002 |
| Unreadable images | 0 |
| Invalid boxes | 0 |
| Unknown classes | 0 |
| Images with at least one box | 1,002 |
| Semantic masks | 0 |
| Instance masks | 0 |

The COCO segmentation field is empty. Boxes were not painted into masks.

Publisher box counts:

| Canonical class | Boxes | Why it is separate |
| --- | ---: | --- |
| aircraft | 2,746 | The published definition is the visible aircraft. |
| connected-boarding-bridge | 640 | Annotated only while attached. Not the generic boarding-bridge class. |
| cargo-loading-equipment | 332 | Cargo equipment at the aircraft. Not a baggage cart. |
| connected-catering-truck | 240 | Annotated only while connected. Not the generic truck class. |
| connected-pushback-tug | 481 | Annotated only while connected. Not the generic tug class. |

An image that lacks one of these boxes is not a negative for person, car, or an unconnected tug. Those classes are outside this annotation protocol. Ontology `airportvision-ontology-0.3.0` adds the four conditional classes and keeps the earlier ids.

## Split

The published Roboflow split puts every named video into more than one partition. It was not used.

Frames that share a video name stay together. Screenshot filenames stay in one group of 388 images because they have no camera id. A 32×32 mean absolute error below 3 is required before two of those groups are treated as the same scene. No pair met that bar. Exact hash overlap with the 24 recall frames and with AVSS folder `004` (239 frames) is 0, and no thumbnail match was close enough to reserve a sequence.

| Partition | Detection images |
| --- | ---: |
| Train | 702 |
| Validation | 150 |
| Test | 150 |
| Segmentation | 0 |
| Multi-task | 0 |

The 388-image screenshot group is entirely in train. Validation and test are other videos, not a random cut of the same clip.

Training-eligible detection examples are the 702 training images. All 1,002 images are valid detection samples. None are segmentation samples.

Preview overlays, drawn from the publisher boxes, are in `backend/data/external/unified/airportvision-unified-0.2.0/previews/`.

Experiment B remains blocked because this sprint does not start training. Experiment C and D remain blocked: there is no segmentation mask in this package, and the integrated head is not implemented.
