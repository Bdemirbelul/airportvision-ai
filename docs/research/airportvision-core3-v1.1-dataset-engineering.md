# Core3 v1.1 dataset engineering

Parent manifest: airportvision-core3-v1.0.0. New manifest: airportvision-core3-v1.1.0. Decision: NO-GO.

The v1.0.0 manifest was not overwritten. Silver boxes remain 0. Training was not started.

## Baseline check

Discrepancies against the published v1.0.0 counts: none.

## After revision

- Images: 28606
- Splits: {'train': 25645, 'val': 2941, 'test': 20}
- Domains: {'airport': {'train': 6431, 'val': 2009, 'test': 20}, 'general': {'train': 19214, 'val': 932}}
- Retired annotations: {'source-side-below-2px': 2385, 'coco-crowd': 1480}
- Exact duplicate images removed: 5.
- ASS: {'decision': 'ADMITTED', 'license': 'CC BY 4.0', 'images': 1999, 'boxes': {'aircraft': 3465, 'truck': 1910, 'person': 2994}, 'rejected': {'class-index-disagrees-with-classes-txt': 6073, 'duplicate-or-locked-hash': 1}, 'class_files': {'airport_surface_panorama_surveillance_dataset': ['airplane', 'truck'], 'airport_surface_surveillance_dataset': ['airplane', 'person', 'truck']}, 'person_on_panorama': 'unknown; the class file does not contain person'}.
- Parameters: 23424306

Unusable aircraft boxes, those with a shortest source side below 2 pixels, left the positive set and became ignore regions. Their original coordinates remain on the record. The image was not converted into verified background.
