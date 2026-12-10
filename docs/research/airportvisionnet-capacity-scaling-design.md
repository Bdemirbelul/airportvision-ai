# AirportVisionNet capacity family

This note specifies untrained research variants. The qualified detector remains AirportVisionNet v0.2.1 with 822,407 parameters, 64 queries, a 640 px input, and 8,400 attention tokens. `AirportVisionNetV2()` still builds that Nano model. Named variants live in `backend/app/research/airportvisionnet/v2/family.py` and are default-off. None of them was trained in v0.3.1.

The sixteen-image failure does not justify a larger model. The three zero-AP boxes already have IoU about 0.88–0.96, and a source-masked diagnostic ranks the correct class first. Parameter count is no longer treated as a permanent ceiling. It is also not the next experiment.

## Where the Nano parameters sit

Counts are `parameter.numel()` on a constructed model.

| Component | Parameters | Share |
|---|---:|---:|
| Encoder backbone | 340,336 | 41.4% |
| Decoder layers, including the final norm | 397,824 | 48.4% |
| Feature pyramid | 43,520 | 5.3% |
| Box head | 17,028 | 2.1% |
| Token projection | 12,672 | 1.5% |
| Query embedding | 8,192 | 1.0% |
| Class head | 2,451 | 0.3% |
| Scale embedding | 384 | 0.05% |
| Total | 822,407 | 100% |

The class head is `Linear(128, 19)`. Widening only that matrix cannot add a new visual feature. The representation that reaches it is the decoder hidden state, which is dominated by the two decoder layers. The box center does not pass through the class head. A wider class pathway (S1) and a wider visual tower (S2) are therefore separate experiments.

Query capacity on the sixteen-image set is not binding: the densest selected image has 27 objects and the eligible train-representative pool peaks at 46, both under 64 queries. The family keeps 64 queries and the 640 px input. Stride-4 stays computed and is not tokenized.

## Variants

| Name | Stem | Stages | Residual depth | Fused channels | Decoder dim | Heads | Layers | FFN | Parameters |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| nano | 16 | 32, 64, 96 | 1 | 32 | 128 | 4 | 2 | 256 | 822,407 |
| s1-classifier-small | 16 | 32, 64, 96 | 1 | 32 | 256 | 4 | 2 | 512 | 2,080,135 |
| s2-visual-small | 32 | 64, 128, 192 | 2 | 64 | 128 | 4 | 2 | 256 | 3,016,695 |
| small | 32 | 64, 96, 160 | 1 | 64 | 192 | 4 | 2 | 384 | 2,077,943 |
| medium | 48 | 96, 160, 256 | 1 | 96 | 256 | 8 | 3 | 512 | 5,301,735 |

S1 keeps the Nano encoder and widens the decoder that feeds both the class head and the box head. The box head grows because it reads the same hidden state. A future S1 run must report center error and size ratios so a classification gain is not confused with a geometry change.

S2 keeps the Nano decoder and widens the stem, stages, pyramid, and fused tokens. The class head stays at 2,451 parameters. If S2 does not move rare-class AP while S1 does, the bottleneck is the query representation. If neither moves it, capacity is the wrong hypothesis, which is what the masked ranking already suggests on sixteen images.

Small and Medium mix both expansions. They are the comparison models after S1 and S2, not instead of them. A Large variant near 10 million parameters was not instantiated.

## Compute estimate

The MAC figures are analytical counts for one 640 px image: 3×3 convolutions in the stem, stages, and pyramid, plus query self-attention, cross-attention over 8,400 tokens, the feed-forward, the token projection, and the two heads. They are not a profiler trace. Activation memory during training is larger than the attention-weight term below.

| Variant | Encoder MACs | Decoder MACs | Total MACs | FP32 weights | Attention weights, fp16 |
|---|---:|---:|---:|---:|---:|
| nano | 0.765e9 | 1.162e9 | 1.927e9 | 3.29 MB | 8.60 MB |
| s1-classifier-small | 0.765e9 | 3.469e9 | 4.234e9 | 8.32 MB | 8.60 MB |
| s2-visual-small | 4.181e9 | 1.196e9 | 5.377e9 | 12.07 MB | 8.60 MB |
| small | 2.618e9 | 2.224e9 | 4.841e9 | 8.31 MB | 8.60 MB |
| medium | 6.069e9 | 5.304e9 | 11.373e9 | 21.21 MB | 12.90 MB |

On the RTX 5070 Ti Laptop, the Nano diagnostic profile for four 640 px images peaked at 553,519,104 bytes allocated and 734,003,200 bytes reserved. Forward 10.944 ms, backward 32.329 ms, optimizer 1.871 ms. Weight storage is a few megabytes, so the reserved gigabyte is activation memory. A larger variant must be profiled. Memory will not be assumed to scale with the parameter ratio. Medium’s extra decoder layer and eight heads raise the attention-weight term from 8.60 MB to 12.90 MB; the encoder activations are the quantity that still has to be measured.

## Comparison protocol

When a variant is trained, the protocol is:

- The same frozen manifest for every variant. The first manifest is the proposed 128-image coverage list, not a set chosen from model scores.
- Independent random initialization. Nano does not donate weights to Small or Medium.
- The qualified recipe unless a written change is predeclared: AdamW learning rate 1e-4, betas (0.9, 0.999), weight decay 1e-4, clip 1, batch size 4, one reset after 300 updates.
- An exposure-matched budget. Sixteen images used 4,000 updates to reach 1,000 exposures per image. A 128-image run at batch size 4 has 32 steps per pass, so the same exposure is 32,000 updates. That budget is a specification, not a run.
- A second, shorter equal-update comparison may be reported beside it. The equal-update number is not the primary claim.
- One frozen endpoint. Seeds are not scored at their private best step.
- Metrics: macro AP50, AP50–95, precision, recall, per-class AP including singletons and rare classes, median center error, width and height ratios, wide and narrow recall, blank-image L1, and a split by camera sequence.
- Validation images stay unread until a predeclared validation protocol exists. Test images stay unread.
- Official Gate 3 stays UNDEFINED until a written numeric protocol exists.

No variant in this family was trained.

- Capacity scaling design: READY
- Capacity scaling training: NOT RUN
