# Core3 annotation quality audit

Retired reasons: {'source-side-below-2px': 2385, 'coco-crowd': 1480}.

Invalid, zero-area, outside-image, and ontology-rejected boxes were removed from positive supervision and were not painted as ignore regions.
Aircraft boxes below 2 source pixels were removed from regression and painted as ignore regions.
COCO crowd annotations were matched on 1478 images.

Train scale after the revision: {'aircraft': {'under_2px': 0, 'small_2_32': 5753, 'medium_32_96': 2137, 'large_96': 7154}, 'person': {'under_2px': 0, 'small_2_32': 28969, 'medium_32_96': 21834, 'large_96': 17069}, 'truck': {'under_2px': 0, 'small_2_32': 852, 'medium_32_96': 1073, 'large_96': 966}}.

Machine proposals are not in the Gold set. The review queue is unverified.
