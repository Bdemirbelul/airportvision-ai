# Small-object representation

The neck is still the bidirectional fusion in `neck.py`: normalized top-down and bottom-up weights, a native residual, and context on P4 and P5. P2 is not passed through that context block. No second fusion module was added. A new fusion block would either spend parameters the head already uses or change the joint checkpoint shapes. Gradient interference in the fused maps was not established in the earlier probe.

Live counts that bear on small objects:

- Cone: 3,394 train, 289 val, all small, one training sequence.
- Worker: 15,432 train, 799 val, 13,731 small across splits, 3 training sequences, 74 validation images.
- Safety-vest: 10,207 train, 563 val, 12,259 small across splits, 74 validation images.

Those validation images are the 74 ground-source validation frames. Diploma and turnaround do not supervise worker, vest, or cone. A model can look accurate on aircraft and still miss the classes that make the 18-class mean.

The candidate does not change the feature pyramid. The capacity-neutral responses that are actually wired are the diagnostic small-box reservation, the sub-cell offset representation, and the sequence sampler that keeps rare-class frames inside long ground sequences. None of those is a measured AP50.
