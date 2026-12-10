# AirportVisionNet v0.2

Research architecture. This network is not production-ready, and it does not replace YOLO11m, AirportVision-Seg v2, or Scene Intelligence 1.1.

v0.1 remains in `app.research.airportvisionnet` as the grid-detector baseline. v0.2 lives in `app.research.airportvisionnet.v2` and does not load v0.1 detection heads or YOLO detection weights.

## Why the grid detector is retired

v0.1 assigned objects to cells. A positive-distance box could not represent a small object whose center fell outside its cell. A center offset removed that limit and still left one of 51 objects unassigned. A second slot assigned all 51 and lowered detection quality. Width and height passed through `exp(clamp(raw, -4, 4))`, which has a zero derivative at the floor. Removing the floor left GIoU, through the shared trunk, able to move a small cone after its size had recovered. Gradient clipping, loss weights, a GIoU cap, a stop at the stem, task-norm equalization, and conflict projection did not make seeds 4101, 4102, and 4103 stable together. The batch-1 batch-norm path also made the features seen by the loss differ from the features seen at evaluation.

v0.2 drops the grid, the offset limit, the exponential size map, and the post-clip quarantine prior.

## Diagram

```mermaid
flowchart LR
    image["RGB image, H and W divisible by 32"] --> encoder["GroupNorm encoder"]
    encoder --> s4["stride 4 features"]
    encoder --> s8["stride 8"]
    encoder --> s16["stride 16"]
    encoder --> s32["stride 32"]
    s8 --> project["1x1 projection, sine position, scale embedding"]
    s16 --> project
    s32 --> project
    s4 --> future["exposed for a future segmentation head"]
    project --> memory["visual tokens"]
    queries["64 learned queries"] --> decoder["2 pre-norm layers"]
    memory --> decoder
    decoder --> classes["class logits, 18 + no-object"]
    decoder --> boxes["sigmoid cx, cy, w, h"]
```

Stride-4 features are returned and are not tokenized. No segmentation loss is computed from detection boxes. Detection labels and segmentation masks stay separate.

## Encoder

The stem and three stages follow the v0.1 topology: a stride-2 convolution, then stages at 32, 64, and 96 channels with one residual block each. The pyramid is the existing sum of a 1×1 lateral, nearest upsampling, and a 3×3 output, producing 32 channels at strides 4, 8, 16, and 32.

Normalization is group norm with 8 groups and a learned scale and shift. There are no running statistics, so a batch of one image has the same features in train and eval. SiLU is out of place. Every width used here is divisible by 8.

## Query decoder

One configuration, chosen for a 640 px image on a 12 GB GPU and for scenes whose labeled object count stays under the query budget:

| Piece | Value |
| --- | ---: |
| Queries | 64 |
| Width | 128 |
| Heads | 4 |
| Layers | 2 |
| Feed-forward width | 256 |
| Tokenized strides | 8, 16, 32 |

At 320 px the memory is 40×40 + 20×20 + 10×10 = 2,100 tokens. At 640 px it is 8,400 tokens. Query count is not treated as a quality knob. If an image has more eligible ground-truth boxes than queries, matching raises `QueryCapacityError` and names both counts.

Each visual map is projected with a 1×1 convolution. A 2D sine-cosine table fills the channel axis in four equal bands, with frequency temperature 10,000. A learned vector for that scale is added. The three maps are concatenated along the token axis.

Queries are rows of a learned embedding, initialized from a normal distribution with standard deviation 0.02. Each layer is pre-norm:

1. Layer norm, multi-head self-attention, residual.
2. Layer norm, multi-head cross-attention onto the visual tokens, residual.
3. Layer norm, GELU feed-forward, residual.

A final layer norm feeds a linear class head and a two-layer box MLP. Attention uses separate query, key, and value projections and a softmax over the key axis. No detection weights are loaded.

## Set prediction

For query \(q\) the class head emits logits \(z_q \in \mathbb{R}^{C+1}\) with \(C = 18\). The last logit is the no-object state. The box head emits \(u_q \in \mathbb{R}^{4}\) and the box is

\[
b_q = \sigma(u_q) = (c_x, c_y, w, h) \in (0,1)^4
\]

relative to the network input. The map \(\sigma\) has a nonzero derivative at every finite logit, including a width near 0.01. There is no `exp(clamp)` floor and no `tanh` half-cell gate.

Foreground class biases start at −2 and the no-object bias starts at 0, so an untrained query prefers no-object. That is initialization, not a score threshold. The box MLP's last bias starts at 0, so the initial box is the center of the image with side 0.5.

Pixel corners of a normalized box on an input of height \(H\) and width \(W\) are

\[
(x_1, y_1, x_2, y_2) = \big((c_x \pm w/2)\,W,\; (c_y \pm h/2)\,H\big).
\]

## Hungarian matching

Eligible ground truth is the supervised boxes already selected by `prepare_detection`. A box whose class is outside that image's `supervised` mask raises. Nothing is dropped to make the match succeed.

The cost of assigning query \(q\) to ground-truth box \(g\) with class \(c_g\) is

\[
\mathcal{C}_{qg} = -\log p_q(c_g) + 5\,\|b_q - b_g\|_1 + 2\,\mathrm{GIoU\text{-}loss}(b_q, b_g).
\]

\(p_q\) is the softmax over the supervised classes and the no-object logit. Unsupervised logits are set to \(-10^{4}\) before the softmax, which is finite in fp16 and contributes no gradient. GIoU-loss is \(1 - \mathrm{GIoU}\) on normalized corners, the same function used by v0.1. The cost is detached and computed in fp32.

A fixed tie term \(10^{-6} q\) is added so the lower query index wins an equal cost. The rectangular cost is padded to a square with dummy columns whose cost is one above the largest real entry, so every real ground-truth column is cheaper than a dummy. The assignment is the standard \(O(n^3)\) minimum-cost algorithm, implemented in Python with no SciPy dependency. It is deterministic. After the assignment, the number of real pairs must equal the number of eligible boxes. A shortfall raises `RuntimeError`. An empty ground-truth list returns an empty assignment.

## Detection loss

On each image, matched queries contribute

\[
\mathcal{L}_{\text{match}} = \mathrm{mean}\,\mathrm{NLL}(p_q, c_g) + 5\,\mathrm{mean}\,\|b_q - b_g\|_1 + 2\,\mathrm{mean}\,\mathrm{GIoU\text{-}loss}.
\]

An unmatched query receives the no-object label only when two conditions hold: the image supervises at least one class, and the query center is outside every ignore box. Those terms are averaged and multiplied by 0.1, so the background term does not grow with unused queries. Queries whose centers lie inside an ignore box are left out of the loss. The batch loss is the mean of the image losses. Weights 1, 5, and 2 are the set-prediction formulation shared with the matcher. They were not searched after the runs.

The default no-object term is `0.1` times the mean over unmatched queries. The learning audit found that this mean shrinks the per-query gradient as the number of spare queries grows. `set_criterion(..., background_norm="matched")` divides the summed no-object loss by the matched-object count instead. That option is not the default. The audit records what it changed and what it left unresolved.

The forward may run in fp16 on CUDA. Logits and boxes are cast to fp32 before the cost and the loss.

There is no quarantine prior and no gradient rewrite after clipping.

## Partial-annotation limits

Ground-operations images supervise aircraft, tug, worker, safety-vest, and cone. The one-image cone sample further restricts supervision to cone. Other airport objects in the same frame are not labeled.

In a query detector that would matter in three places, and v0.2 treats them as follows.

- A class outside `supervised` is removed from the softmax. It is not a positive and it is not a negative. Its logit gets no gradient.
- A query whose center falls in a quarantine box is not given a no-object target. The source marked that region unresolved. Calling it background would invent a negative.
- Matched classification can only name a class the source actually annotated. A box that is present but unlabeled never enters the Hungarian problem, and the queries that land on it are not forced to no-object when that landing is inside an ignore region.

The result is not complete-scene average precision. The evaluator used here is the same ground-truth-first scorer as the v0.1 research (`match-then-suppress`, IoU 0.50, score 0.05). Unmatched predictions whose centers lie in a quarantine region are omitted from the counts. That protocol is unchanged. Scores from v0.2 are not an incremental patch of v0.1 and are not a frozen test-split score.

## Inference

Softmax is taken over all \(C+1\) logits. A query is kept when its best foreground probability is at least 0.05 and is at least the no-object probability. Class-wise non-maximum suppression at IoU 0.5 uses the same overlap as the v0.1 decoder, so the evaluator sees a comparable set. The threshold is the existing research gate. The decoded tensor is `(K, 6)`: x1, y1, x2, y2, score, compact class index.

## Parameters and checkpoints

| Group | Parameters |
| --- | ---: |
| Encoder, including the pyramid | 383,856 |
| Query decoder, heads included | 438,551 |
| Total | 822,407 |

Measured on the RTX 5070 Ti Laptop, eval mode, batch 1, three warmup forwards and ten timed forwards:

| Input | Latency | Peak allocated memory |
| --- | ---: | ---: |
| 320 px | 34.5 ms | 46.0 MiB |
| 640 px | 33.5 ms | 69.2 MiB |

The two timed means sit in the same range. Training peak allocation was 64.4 MiB for the cone image and 140 MiB for the four-image batch. The 12 GB budget is not approached by this configuration. The run log is in `airportvisionnet-v0.2-validation.md`.

A checkpoint stores `architecture = airportvisionnet-0.2`, `version = 0.2.0`, the query count, the class count, and the state dict. Loading refuses a bare tensor dict, a payload whose architecture is not v0.2, and a query-count or class-count mismatch. v0.1 checkpoints are not read.

## Training configuration

The controlled runs use one setting: AdamW, learning rate \(10^{-4}\), weight decay \(10^{-4}\), gradient clip 1.0, 300 steps, batch 1 for the cone image and batch 4 for the four images, seeds 4101, 4102, and 4103, input 320 px. CUDA training uses autocast in the forward only. 320 px keeps the letterboxed boxes on the same canvas as the earlier research. A separate eval-mode profile measures 320 px and 640 px latency and peak memory. No 16-image or full-dataset run is started from this configuration.

## Files

| Module | Role |
| --- | --- |
| `v2/encoder.py` | Group-norm backbone and pyramid |
| `v2/decoder.py` | Queries, attention, class and box heads |
| `v2/matcher.py` | Deterministic Hungarian assignment |
| `v2/boxes.py` | Normalized box conversion |
| `v2/criterion.py` | Masked set loss |
| `v2/decode.py` | Score threshold and class-wise NMS |
| `v2/checkpoint.py` | Versioned save and load |
| `v2/model.py` | `AirportVisionNetV2` |
| `v2/memorize.py` | One-image and four-image runs |
