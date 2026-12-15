# Sub-cell localization

A grid center sits at `(col + 0.5) * stride`. A box smaller than that spacing can contain none of them. Finest-stride eligibility does not create a center inside the box.

The fallback does not move the box onto the cell and does not clamp a negative side into range.

1. The nearest cell is chosen. The offset target is `(object center - cell center) / stride`. If that residual is outside `[-0.5, 0.5]`, the cell is rejected. The decoded offset is `tanh(logit) * 0.5`, so a stored residual inside that interval is representable.
2. The four distance targets are measured from the object center, not from the cell center. For a valid box they are the half-width and half-height in bin units. They are non-negative. They are not clamped. If any side is outside `[0, reg_max]`, the object stays unmatched.
3. Decode puts the reference at `cell center + offset * stride`. When the offset matches the target, that reference is the object center, and the side distances reconstruct the original box.

A 1-pixel box at `(100.2, 100.2, 101.2, 101.2)` on a 640 reference canvas is placed by the fallback, has no negative side, and reconstructs within 0.001 pixel from the stored targets. An extended box such as `[-900, 200, 1500, 440]` stays unrepresentable.

The auxiliary loss trains the decoded offset toward that target. Until the offset is correct, a distance distribution centered on the object-center sides is decoded from the wrong reference. That is the ordinary coupled objective, not a silent clamp. CIoU then compares the decoded box with the annotation. It does not add a second IoU weight on the class target. The class target in factorized mode is semantic presence. Quality uses detached IoU. The pairwise term uses the composed score and is capped at 1. IoU is not multiplied into both the class target and the rank term.
