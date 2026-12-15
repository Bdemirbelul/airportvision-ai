# airport-unified-v2.0.0

Not created.

`airport-unified-v1.0.0` is unchanged. The locked validation and test manifests are unchanged. No staging manifest of accepted training rows was written, because no external annotation passed the admission gates.

The NASA tree under `backend/data/external/sources/nasa-aeroconf` was inspected: 2,720 decoded images, 4,089 pseudo-label boxes, 0 overlaps with locked validation or test hashes, 0 accepted boxes. Its labels are automatic, its validation split repeats training, and its licence is CC BY-NC 4.0. That tree is gitignored and is not a versioned training release. The 3,721 training quarantine images remain pending human review. Reviewed boxes: 0.

The 18-class research editor exports a review JSON. Export does not merge into the training manifest. Aircraft YOLO saves stay on the aircraft studio path.

Training on v1.5 remains unauthorized. The parameter count stays 23,450,241. AP50 is not yet validated.
