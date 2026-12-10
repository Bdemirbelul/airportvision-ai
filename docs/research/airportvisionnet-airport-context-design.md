# Airport context features

This note records a future ablation. No context feature was added to the detector in v0.3.1. The qualified forward is still class logits from the decoder hidden state and a box from attention coordinates plus the box MLP.

The v0.3.1 measurements bear on this design. The five mislabeled boxes are already localized to a fraction of a pixel or about one pixel, with IoU 0.88–0.96. Their correct class is ranked first once logits outside the image source are removed. A context feature is not required to name those objects inside the label set the source teaches. It might still help when two supervised classes are visually similar, which this sixteen-image slice does not demonstrate.

## What inference is allowed to use

A context feature at inference may come from the predicted boxes, the pixels, or an authorized camera configuration. It may not come from a ground-truth box or a ground-truth class. Using the ground-truth aircraft to compute “distance to aircraft” would leak the label into the score.

The image source is already an input to the training loss, through the supervised-class mask. Using that same source id to mask inference is a protocol decision, not a context feature, and it was not adopted. A camera id used as an embedding would be a shortcut: the sixteen-image cone class has one camera group in the full representative split, and worker has three. A model can then recognize the camera instead of the object.

## Feature groups

Single-image features can be computed from predicted boxes after the detector has produced them:

- normalized center x and y
- normalized width and height
- log aspect ratio
- distance and angle from the query to the highest-scoring predicted aircraft, or a missing-aircraft flag when no aircraft prediction passes the official threshold
- local density, the count of other predictions inside a fixed normalized radius

These eight numbers are the proposed `airport_context` vector. They are predictions, so their errors move with the detector. The ablation has to train a second head that sees them and a control head that does not, on the same images and the same seed.

Features that need a camera or a scene configuration:

- stand occupancy
- apron, runway, and taxiway region
- camera perspective
- distance in metres

None of these are in the current sample record as a verified calibration. They stay unspecified until a calibration file exists. Inventing a homography from the training images would bake in the camera.

Features that need video:

- temporal motion
- trajectory
- orientation estimated from a track

The training manifest is still image samples. A video head would be a different dataset contract. Tracks must not be built from ground-truth boxes at inference.

Features that need new verified annotations:

- an equipment-to-aircraft link
- a stand id

Co-occurrence in the representative split is not that link. Aircraft and worker share 3,428 images because both are common on the ground-operations cameras, not because a verified relation was drawn.

## Ablation

The future comparison is visual-only against visual-plus-context.

- Same manifest, seed, and exposure budget.
- Context is attached as a small MLP on the detached predicted box, added to the class logit only. The box head does not read it. That keeps a context gain from being a second geometry model.
- The aircraft used for distance is a predicted box from a stop-gradient, or there is no aircraft term. It is never the ground-truth aircraft.
- Report per-class AP, especially pairs that the confusion matrix actually swaps inside one source. The v0.3.1 swaps cross sources, so they are the wrong target for this ablation.
- Report a camera-held-out split. If context helps only on cameras seen in training, the feature is a shortcut.
- Do not add context in the same run as a new backbone width, a class-weight change, or a decode-mask change.

`backend/app/research/airportvisionnet/v2/context.py` names these groups. It is not imported by the model.

- Airport context design: READY
- Airport context integration: NOT RUN
