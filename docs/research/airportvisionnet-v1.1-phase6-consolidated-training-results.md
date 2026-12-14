# AirportVisionNet v1.1 — Phase 6: Consolidated Training Results

The frozen campaign ran. Engineering success and research success are different results.

**Engineering: success.** v1.1 Large reached 8,000 optimizer updates with finite losses, the locked learning-rate trajectory, and 63,937 eligible images. v1.1 Base reached 2,000 updates on that same trajectory. Campaign B1 was not modified.

**Research: the predeclared gates fail.** The best Large checkpoint, which is also the final checkpoint, has source-space ranked AP50 0.019735836292842947 at 640. The locked source-space B1 baseline is 0.045923793407148646. A completed training run is not a successful detector.

The comparison values were written in `docs/research/airportvisionnet-v1.1-phase6-b1-source-space-baseline.json` at commit `d442cac` before either arm started. No threshold was changed after the results. Compact scores, component losses, and checkpoint hashes are in `docs/research/airportvisionnet-v1.1-phase6-metrics-summary.json`. Checkpoints and prediction caches remain under `backend/runs` and are not in git.

## 1. Training history

Both arms used the frozen command fingerprint `aa52c151753236c8b97f0ac0e740ca46f8ffe16486ddac52e9eadf1aecdac84a`. The run headers record git commit `d442cac9b71e376917bc91f43e90e9f9c8150580`, dataset fingerprint `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`, seed 4101, AdamW matrix decay, BF16, microbatch 1, accumulation 8, peak learning rate `1e-4`, warm-up 500, cosine length 8,000, floor `1e-5`, and the reference-cost canvases 640, 800, and 960.

| Arm | Profile | Parameters loaded from the checkpoints | Updates | Eligible images | `images_seen` | Unsupervised rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base | reference Base | 14,358,644 | 2,000 | 15,986 | 16,008 | 22 |
| Large | reference Large | 23,450,432 | 8,000 | 63,937 | 64,028 | 91 |

`images_seen` counts every loader fetch. Eligible images are the fetches that entered an accumulation window. Unsupervised rows are the difference. At the Large stop, `63937 + 91 = 64028`. The ten-row-per-epoch skip predicted before launch is the source of those 91 rows: nine completed epochs contribute 90, and the partial tenth epoch contributes one more. Base at 2,000 updates matches the preflight count of 15,986 eligible images.

Neither arm recorded a non-finite window. Neither arm was interrupted, so no resume was required. `recovery.pt` was rewritten every 250 updates. Early stopping did not fire. Large's 640 AP50 rose at updates 1,000, 2,000, 3,000, 5,000, 6,000, and 8,000, and fell at 4,000 and 7,000. The patience counter never reached 5.

The logged learning rate at update 2,000 is `9.141684104366056e-05` on both arms. That is the 8,000-step cosine at step 1,999. The Large learning rate at update 8,000 is `1.0000003947841705e-05`, the floor of that same cosine. The Base cosine was not compressed to 2,000 updates.

B1 `update-2000.pt` is still 172,687,781 bytes and SHA-256 `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a`.

## 2. Loss and validation curves

The loss columns are the accumulation window that closed that update. They are not epoch averages. Total loss is the logged training objective. Classification, DFL, and GIoU are its logged parts. Validation AP is source-space, ranked, with no confidence floor, on 1,439 eligible validation images.

Large:

| Update | Loss | Classification | DFL | GIoU | Learning rate | AP50 at 640 | AP50–95 at 640 | AP50 at 960 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1.244379 | 0.018760 | 1.166615 | 0.316392 | 9.902056e-05 | 0.008689 | 0.002055 | 0.007030 |
| 2,000 | 1.001551 | 0.012149 | 0.937568 | 0.255145 | 9.141684e-05 | 0.009844 | 0.002762 | 0.007363 |
| 3,000 | 0.950442 | 0.015886 | 0.879245 | 0.244095 | 7.751632e-05 | 0.012307 | 0.003336 | 0.010940 |
| 4,000 | 0.943386 | 0.010970 | 0.939932 | 0.227983 | 5.972253e-05 | 0.010318 | 0.002705 | 0.010572 |
| 5,000 | 0.800387 | 0.007912 | 0.752478 | 0.203090 | 4.111216e-05 | 0.015838 | 0.005037 | 0.015313 |
| 6,000 | 0.748864 | 0.004343 | 0.751262 | 0.183329 | 2.490313e-05 | 0.019486 | 0.006277 | 0.021064 |
| 7,000 | 0.614991 | 0.005589 | 0.685563 | 0.131684 | 1.389812e-05 | 0.017434 | 0.004587 | 0.020496 |
| 8,000 | 0.684227 | 0.005848 | 0.724410 | 0.157273 | 1.000000e-05 | 0.019736 | 0.005514 | 0.018376 |

Base, on the same schedule:

| Update | Loss | Classification | DFL | GIoU | Learning rate | AP50 at 640 | AP50–95 at 640 | AP50 at 960 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1.241832 | 0.019771 | 1.147540 | 0.319690 | 9.902056e-05 | 0.005795 | 0.001547 | 0.004111 |
| 2,000 | 0.997777 | 0.010858 | 0.923048 | 0.258476 | 9.141684e-05 | 0.007547 | 0.002073 | 0.006267 |

Loss fell and AP50 rose. The AP50 rise stays inside a band well below the source-space B1 baseline. The 960 series is not an early-stopping input. Its highest Large value is update 6,000, AP50 0.02106421827128447.

## 3. Best checkpoint

`best.json` selects the highest ranked source-space AP50 at 640.

Large best is update 8,000, AP50 0.019735836292842947.

- Path: `backend/runs/airportvisionnet-v1/v11-large-reference/update-8000.pt`
- Bytes: 281,838,357
- SHA-256: `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8`
- Parameters in the stored state: 23,450,432

Base best is update 2,000, AP50 0.00754652533257719.

- Path: `backend/runs/airportvisionnet-v1/v11-base-scratch/update-2000.pt`
- Bytes: 172,695,677
- SHA-256: `1e06b0ddc89d3ef628633b182de80a66fd6d5384b9cb14605979f23bfe6baa0d`

## 4. Final checkpoint

The Large final checkpoint is the best checkpoint. The budget ended at update 8,000, and that validation set the best score. The file above is both.

Base stopped at its budget of 2,000 updates. That file is both its final checkpoint and its best checkpoint.

## 5. Per-class detection performance

Source-space AP50 at 640. The B1 column is the locked re-evaluation, not the published canvas-space table.

| Class | B1 source | Base 2,000 | Large 2,000 | Large 8,000 |
| --- | ---: | ---: | ---: | ---: |
| Aircraft | 0.332119 | 0.041986 | 0.048290 | 0.142268 |
| Worker | 0.099901 | 0.051329 | 0.018730 | 0.015474 |
| Safety vest | 0.138900 | 0.011016 | 0.062552 | 0.051530 |
| Cone | 0.000240 | 0.000291 | 0.000347 | 0.002435 |

Large update 8,000, AP50 and AP50–95 for every class:

| Class | AP50 | AP50–95 |
| --- | ---: | ---: |
| Aircraft | 0.14226837512578488 | 0.02580298853949777 |
| Tug | 0.0007872937238296117 | 0.0002629704324514121 |
| Catering truck | 0.00431514266955642 | 0.000759929411224161 |
| Fuel truck | 0.007949936658384416 | 0.003523598499537456 |
| Ground power unit | 0.0002349493518608523 | 8.004140271214267e-05 |
| Jet bridge | 0.014760303711520598 | 0.003890576304817303 |
| Ramp loader | 0.0004741094872405965 | 7.77403542164654e-05 |
| Rolling stairway | 0.02799711741881689 | 0.021798589664712993 |
| Stairway | 0.003470689410386133 | 0.0009193144185664975 |
| Tank hose | 0.0009084914854595943 | 0.0002619451357297008 |
| Connected boarding bridge | 0.014245802661969313 | 0.002235909437765893 |
| Cargo loading equipment | 0.049295552212784394 | 0.011648057094492587 |
| Connected catering truck | 0.003545872793041439 | 0.0009082094744559047 |
| Connected pushback tug | 0.010867772200026804 | 0.0027909399562745765 |
| Worker | 0.015473559383339042 | 0.0052141048422239475 |
| Safety vest | 0.05153004834526339 | 0.015011613154047324 |
| Cone | 0.0024354614528380504 | 0.00046060049215542473 |
| Baggage truck | 0.004684575179070655 | 0.003612943993619696 |

Aircraft is the strongest class and is still far below B1. Cone AP50 is higher than B1 and remains near zero. Most equipment classes stay below 0.02.

## 6. Small-object performance

Size bins are areas in the source image: under `32²` small, under `96²` medium, otherwise large. These bins are not the published canvas-space bins.

| Checkpoint | Small AP50 | Medium AP50 | Large AP50 |
| --- | ---: | ---: | ---: |
| B1 source, 640 | 0.04415067771449237 | 0.039871374559465385 | 0.14326899027630488 |
| Base 2,000 | 0.03467817780104816 | 0.0008526965888088638 | 0.005333087187866203 |
| Large 2,000 | 0.049289411320042095 | 0.0013424821666788939 | 0.004443580038839428 |
| Large 8,000 | 0.013658938236841547 | 0.0022994235249684776 | 0.023902835610899967 |

Large's small-object AP50 at the matched update is above B1, then falls by update 8,000 to 0.013658938236841547, below the B1 source-space small AP50. The final detector did not hold the early small-object score. Medium and large remain far below B1.

## 7. Resolution robustness

Primary selection uses 640. The 960 file is a separate report.

| Checkpoint | AP50 at 640 | AP50 at 960 |
| --- | ---: | ---: |
| B1 source-space | 0.045923793407148646 | 0.013278190085761539 |
| Base 1,000 | 0.005794651100559045 | 0.004110713976167985 |
| Base 2,000 | 0.00754652533257719 | 0.006267281149707543 |
| Large 2,000 | 0.009844059047536931 | 0.007363192025295098 |
| Large 6,000 | 0.019486297126870514 | 0.02106421827128447 |
| Large 8,000 | 0.019735836292842947 | 0.018375551513882815 |

At 640, Large remains below B1. At 960, Large update 8,000 AP50 is 0.018375551513882815 and the source-space B1 number is 0.013278190085761539. That 960 comparison is not the selection metric and does not satisfy the 640 gates. The two resolutions stay in the same low band for v1.1. B1's own source-space score drops sharply from 640 to 960, which is the same shape as its historical canvas-space drop.

## 8. Base versus Large

Matched point: update 2,000, 15,986 eligible images, 22 unsupervised rows, 16,008 images seen, learning rate `9.141684104366056e-05`. The logged canvas at that update is 800 for both arms. The first ten updates used the same canvas sequence, beginning 800, 800, 640.

| Metric at 640 | Base 2,000 | Large 2,000 |
| --- | ---: | ---: |
| AP50 | 0.00754652533257719 | 0.009844059047536931 |
| AP50–95 | 0.0020728161767032136 | 0.0027616119754885907 |
| Aircraft AP50 | 0.04198611893585067 | 0.04828950354268913 |
| Cone AP50 | 0.0002910701540900087 | 0.00034652919588868466 |
| Worker AP50 | 0.05132939512820703 | 0.018730345480405353 |
| Safety-vest AP50 | 0.011016226281516323 | 0.06255203972082994 |
| Small AP50 | 0.03467817780104816 | 0.049289411320042095 |

Overall AP50 and AP50–95 are higher for Large. Worker AP50 is higher for Base. The capacity gap at matched exposure is small beside the gap from either arm to B1. Continuing Large from 2,000 to 8,000 raises AP50 from 0.009844 to 0.019736. That later gain is additional training of the larger model, not a matched capacity comparison. It still finishes below B1. Capacity does not account for a gain over B1, because the 640 AP50 does not exceed B1.

## 9. Candidate-filtering failure analysis

These recalls are localization recall at IoU 0.50 in the network canvas, where top-k and NMS decide. They are not average precision. The denominator is 7,436 objects on 1,439 eligible images, including 289 cones, 2,490 aircraft, 799 workers, and 563 safety vests. The official candidate budget is 300 per class per level.

| Model | Canvas | Pre-topk | Post-topk | Post-NMS | Cone pre-topk | Cone post-topk | Cone post-NMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 640 | 0.8977 | 0.7470 | 0.6545 | 0.6678 | 0.3460 | 0.2561 |
| Base 2,000 | 640 | 0.8300 | 0.5871 | 0.4888 | 0.5675 | 0.4671 | 0.3045 |
| Large 2,000 | 640 | 0.8369 | 0.6288 | 0.5578 | 0.4464 | 0.3010 | 0.2042 |
| Large 8,000 | 640 | 0.8866 | 0.6916 | 0.5904 | 0.5779 | 0.5190 | 0.3772 |
| B1 | 960 | 0.8566 | 0.6861 | 0.5508 | 0.7993 | 0.4913 | 0.3149 |
| Large 8,000 | 960 | 0.9255 | 0.6755 | 0.5459 | 0.7336 | 0.5744 | 0.5156 |

Full precision for the gate: B1 cone pre-topk at 640 is 0.6678200692041523. Large update 8,000 cone pre-topk at 640 is 0.5778546712802768, which is 167 of 289 cones.

Large's overall pre-topk recall at 640, 0.8866, is close to B1's 0.8977. Post-NMS recall is lower, 0.5904 against 0.6545. The AP50 gap is much larger than that localization gap. Aircraft post-NMS recall at 640 is 0.7618 for Large against 0.8076 for B1, while aircraft AP50 is 0.142 against 0.332. The boxes often overlap the aircraft. The ranking does not.

Cone shows the opposite mix. Pre-topk recall is worse than B1, so fewer cones have a same-class candidate before selection. Of the cones that do, a larger share survive top-k and NMS, and cone AP50 is higher than B1. The absolute AP50 is still 0.0024354614528380504.

False positives per image, source-space, IoU 0.50:

| Checkpoint | Ranked, no floor | Score ≥ 0.05 | Score ≥ 0.50 |
| --- | ---: | ---: | ---: |
| B1 | 4172.131341209173 | 2843.2738012508685 | 16.07991660875608 |
| Large 8,000 | 3242.3280055594164 | 2677.5510771369004 | 479.3015983321751 |

The ranked count is lower for Large. The count at score 0.50 is much higher. Raising a threshold is not a detection gain, and Large's high-score false positives are the ranking failure in operational form. Pooled precision at recall 0.50 is 0.002671817712757319 for Large update 8,000 and 0.0027783174664853315 for B1. Base update 2,000 does not reach pooled recall 0.50, so that precision is undefined.

## 10. GPU memory and computational cost

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU, torch 2.11.0+cu128, CUDA 12.8. Neither arm ran out of memory. The training log records allocated memory after the optimizer step, about 178–185 MB for Base and 294–301 MB for Large. That is not the forward peak. The Phase 4 measurement remains the peak figure: Large 960 reserved 5,681,184,768 bytes during one warmed micro-batch. This campaign did not repeat that probe.

Wall clock of the training processes, including validation:

| Process | Seconds |
| --- | ---: |
| B1 source-space scoring, 640 and 960 | 2,409 |
| Base training through update 2,000, including both validations | 12,963 |
| Large training through update 8,000, including all validations | 33,077 |
| Stage recall for the ten saved checkpoints, both canvases | 7,025 |

The Large log's elapsed field at update 8,000 is 32,283.8 seconds and includes the validations at updates 1,000 through 7,000. The final validation sits in the process time after that stamp.

Checkpoint bytes on disk: each Large file is 281,838,357 bytes except update 1,000 at 281,838,293. Eight Large files are about 2.25 GB. Each Base file is about 172.7 MB. The validation JSON files are larger than the checkpoints because they store the precision-recall curves. They stay under `backend/runs` and are not in git.

## 11. Research decision gates

Scored for Large update 8,000 against the locked source-space B1 baseline at 640.

| Gate | Baseline | Large 8,000 | Result |
| --- | ---: | ---: | --- |
| Ranked AP50 higher | 0.045923793407148646 | 0.019735836292842947 | Fail |
| AP50–95 higher | 0.015584799087996759 | 0.00551444847825007 | Fail |
| Aircraft AP50 not lower | 0.3321192345220738 | 0.14226837512578488 | Fail |
| Cone pre-topk recall not lower | 0.6678200692041523 | 0.5778546712802768 | Fail |
| Cone AP50 higher | 0.00024002252986090393 | 0.0024354614528380504 | Pass |
| Worker AP50 higher | 0.09990083655461197 | 0.015473559383339042 | Fail |
| Safety-vest AP50 higher | 0.1389003652117698 | 0.05153004834526339 | Fail |
| Small-object AP50 higher | 0.04415067771449237 | 0.013658938236841547 | Fail |
| False positives reported with recall | required | reported in section 9 | Reported |
| 960 AP50 reported, not required to match 640 | — | 0.018375551513882815 | Reported |
| Large and Base both reported at update 2,000 | — | section 8 | Reported |

One cone-AP50 comparison passes. The cone gate as declared also requires pre-topk recall to hold, and that part fails. The primary gate fails.

Historical canvas-space scores stay in the baseline file and are not reused as these gates. For the record, published B1 AP50 at 640 is 0.0458207155173772, Campaign A best is 0.038943736925136904, and Campaign B3 best is 0.025517309830397076. Those numbers used canvas coordinates and `align_corners=True`.

## 12. Remaining limitations

The test split was not opened and was not used for selection. The 18 average-hash twins remain inside primary AP. Sensitivity AP50 at Large update 8,000 is 0.01855183308873133, close to the primary 0.019735836292842947, so the headline is not carried by those 18 images.

Per-class positive IoU and regression saturation were computed inside the detection loss and then dropped by `multitask_loss` before the training log was written. The log has positive counts. The final Large window records 399 positives, and `mean_positive_iou` and `saturated_sides` are null. That is a monitoring gap. It does not change the loss that was optimized.

The campaign was not interrupted, so this run does not add a new resume drill. Recovery files were written. Exact resume remains the contract tested in Phase 5.

Large and Base were trained from fresh reference-frame initialization. B1 is a stride-frame continuation of earlier training. The matched Base arm separates capacity from the v1.1 recipe. It does not turn B1 into a fresh reference-frame model.

## 13. Verdict

Engineering success: the frozen protocol ran to its budgets, the exposure and learning-rate contracts matched the preflight, the checkpoints reload at the declared parameter counts, and B1 is intact.

Research failure: v1.1 Large is not a better detector than the source-space B1 baseline on the primary metric or on the declared class and size gates. The localization recall shows that the AP50 gap is mainly ranking and class calibration, with an additional cone pre-topk deficit. Extra capacity and the extra 6,000 updates improved Large over its own update 2,000 and over Base, and left it below B1.

No further campaign was started.
