# airport-unified-v1.0.0

The two COCO archives already in `backend/data/datasets` were extracted without changing the zip files. AVSS stays out of this release because its training license is unresolved and its class mappings are pending. No full training run was started. Production remains YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence 1.1.

## Measured sources

| Dataset | Images | Valid detection images | Classes used for training | Person annotations | Detection eligible | Segmentation eligible | License |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| Airport Ground Operations | 6,892 files, 4,054 source stems | 6,892 | aircraft, tug, cone, safety-vest, worker | 0 person boxes. 18,644 worker boxes, kept as worker | yes, boxes and instance polygons | no semantic mask | CC BY 4.0, stated in the archive README |
| diploma-2 | 1,870 | 1,822 with boxes, 48 empty | airplane as aircraft, plus the specific vehicle and stair classes below | 2,566 person boxes, quarantined | yes for verified classes | no polygons in the export | CC BY 4.0, stated in the archive README |
| aircraft-turnaround | 1,002 | 1,002 | aircraft and the connected-only classes | none | yes | no | MIT |
| AVSS | 2,596 | 0 approved | none | 2,926 pending polygons | no | no | unresolved |

Combined files in the release: 9,764. Distinct SHA-256 values: 9,761. Three files repeat a hash and stay in the same sequence. Semantic masks fabricated: 0. Instance-polygon images: 6,892, all from Ground Operations. Those polygons are not converted into a semantic background mask.

Ground Operations was resized to 640×640 and augmented inside the export: horizontal flip, small rotation, brightness, blur, and noise, producing two copies of each training stem. Those copies already share a sequence, so they stay in one split. Diploma-2's README says no augmentation was applied. The same source stem still appears in more than one publisher split, so the publisher split was not used.

## Classes

Verified training classes and box counts in the train, validation, and test partitions:

| Class | Boxes |
| --- | ---: |
| aircraft | 22,745 |
| worker | 18,644 |
| safety-vest | 12,296 |
| cone | 4,497 |
| tug | 1,542 |
| ramp-loader | 1,190 |
| fuel-truck | 773 |
| baggage-truck | 763 |
| stairway | 757 |
| jet-bridge | 646 |
| connected-boarding-bridge | 640 |
| ground-power-unit | 584 |
| rolling-stairway | 530 |
| connected-pushback-tug | 481 |
| cargo-loading-equipment | 332 |
| catering-truck | 291 |
| connected-catering-truck | 240 |
| tank-hose | 255 |

Not used as training classes:

- `ground support equipment` is a mixed label. Those boxes are omitted, not relabeled.
- `person` on diploma-2 has no coverage statement, so the 2,566 boxes are stored and are not training targets.
- `worker` is not person. A missing worker box is not a negative person.
- Turnaround's connected-only classes stay separate from tug, catering-truck, and jet-bridge.
- AVSS labels stay pending.

## Split

Sequences are not cut. The Ryanair Bratislava video in diploma-2 and the same-named turnaround video are one group. Overall detection images: train 6,825, validation 1,439, test 1,444. Ground Operations has only five sequence ids, and the smallest is 74 images, so that source cannot fill a 15 percent validation set by itself. Its validation count is 74 and its test count is 448. The overall percentages come from the other sources. Leakage across sequence ids is empty. Exact hash overlap with the 24 recall frames and AVSS folder 004 is zero.

## Loss that was checked

The readiness probe is not AirportVisionNet and does not load YOLO11m.

`L = m_det * L_det + m_seg * L_seg`

`m_seg` is 0 for every image in this release. A missing task adds nothing. The probe's backward pass produces a non-zero convolution gradient. That does not fit AirportVisionNet, because that network is still only specified.

## Decision

NO-GO FOR FULL TRAINING.

Licenses for the three included sources are recorded, verified mappings are separated from ambiguous ones, and the grouped split does not leak sequence ids. Full training is still blocked: AirportVisionNet is not implemented, person coverage is unverified, ground-support-equipment is unmapped, and Ground Operations cannot supply an independent 15 percent validation set from its five sequences.

Rebuild the release from the local zips:

```powershell
cd backend
.\.venv\Scripts\python -m app.research.unified.airport_v1
```

There is no full-training command in this sprint.
