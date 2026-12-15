# Core3 airport-domain coverage

Domains: {'airport': {'train': 6431, 'val': 2009, 'test': 20}, 'general': {'train': 19214, 'val': 932}}.
Sequences: {'airport': {'train': 30, 'val': 5, 'test': 8}, 'general': {'train': 19214, 'val': 932}}.
Supervision: {'aircraft': {'verified-positive-with-ignore': 1591, 'verified-positive': 7861, 'verified-negative': 19154}, 'person': {'unknown': 6461, 'verified-negative': 3639, 'verified-positive': 17030, 'verified-positive-with-ignore': 1476}, 'truck': {'unknown': 6461, 'verified-positive': 2906, 'verified-negative': 19237, 'verified-positive-with-ignore': 2}}.
Positive images: {'aircraft': {'train': 7457, 'val': 1975, 'test': 20}, 'person': {'train': 16510, 'val': 1996}, 'truck': {'train': 1761, 'val': 1147}}.
Airport images containing a Gold box: {'aircraft': {'train': 6431, 'val': 1948, 'test': 20}, 'person': {'train': 0, 'val': 1300, 'test': 0}, 'truck': {'train': 0, 'val': 1080, 'test': 0}}.

The human review queue has 30 airport training images, one per existing training sequence. Verified additions from that queue: 0.

ASS surveillance uses one filename prefix, ZKongGuan, and the sampled frames show one fixed camera. The sequence hash placed all 1,999 eligible frames in validation. They are one scene, not 1,999 independent airports. Panorama frames were not admitted: their label indices do not match that folder's class file.

Airport training still has no verified person box and no verified truck box. Person and truck airport AP50 cannot be treated as a multi-scene result. The single validation camera can support only an exploratory readout.
