# AirportVisionNet v1.2 — Large recovery results

The authorized campaign `v12-large-b1-learning-recovery` finished. It trained reference-frame Large only, kept 23,450,432 parameters, and stopped at 2,000 successful optimizer updates. The test split was not opened. Production YOLO11m was not replaced. No further experiment was started.

Final checkpoint: `backend/runs/airportvisionnet-v1/v12-large-b1-learning-recovery/update-2000.pt`. Validation fingerprint SHA-256 `8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81`. `best.json` selects update 2,000.

## What ran

Warm start from `v11-large-reference/update-8000.pt`, SHA-256 `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8`, checked before the first optimizer step. Fresh AdamW. Reference frame, canvas 640, seed 4101, BF16, micro-batch 1, accumulation 8, matrix decay, weight decay 0.05. Peak learning rate 1e-5, warmup 100, cosine length 2,000, floor 1e-6. Background `hard_negative_per_class` with ratio 3. Class balance `inverse_sqrt`, cap 8. Sampler `class_balanced`, repeat cap 4. The run header histogram is 6,808 images once, 23 twice, and 4 four times, the same 35 extra slots recorded for B1.

The process stopped after logged update 617. The last checkpoint on disk was update 500. Training resumed from `update-500.pt` with the saved AdamW state, the same cosine, and the same 2,000-update budget. Update 510 after the resume reproduced the pre-stop loss and learning rate. Updates 501–617 were recomputed. The metrics log was trimmed back to update 500 before the resume so the file is one sequence of 2,000 applied rows.

## Duration

| Clock | Time |
| --- | ---: |
| Optimizer elapsed at update 2,000 | 9,380.1 s |
| Resume process, including both validations | 5,821.4 s, 15:36:14Z to 17:13:16Z |
| Validation at 1,000, inference / score | 233.1 s / 53.2 s |
| Validation at 2,000, inference / score | 241.4 s / 53.8 s |

The first segment started at 14:11:18Z. Both validations are source-space, split `val`, resolution 640, ranked AP with no confidence floor.

## Headline

| | Update 1,000 | Update 2,000 | Large update 8,000 | B1 |
| --- | ---: | ---: | ---: | ---: |
| AP50 | 0.021740698414069195 | 0.023082340150016784 | 0.019735836292842947 | 0.045923793407148646 |
| AP50–95 | 0.007703781444889693 | 0.007964433075347572 | 0.00551444847825007 | 0.015584799087996759 |
| Aircraft AP50 | 0.12319545357172158 | 0.13310181160703766 | 0.14226837512578488 | 0.3321192345220738 |
| Worker AP50 | 0.05780503597872298 | 0.06569753646313269 | 0.015473559383339042 | 0.09990083655461197 |
| Safety-vest AP50 | 0.05505449338611813 | 0.05659270334665712 | 0.05153004834526339 | 0.1389003652117698 |
| Cone AP50 | 0.003052787296671539 | 0.0037423073448799313 | 0.0024354614528380504 | 0.00024002252986090393 |
| Small AP50 | 0.01481083718076801 | 0.014363867672534456 | 0.013658938236841547 | 0.04415067771449237 |
| Medium AP50 | 0.0036321917474901513 | 0.004173271174481458 | 0.0022994235249684776 | 0.039871374559465385 |
| Large-object AP50 | 0.01836749299779959 | 0.020441793494656614 | 0.023902835610899967 | 0.14326899027630488 |
| Precision at recall 0.50, pooled | 0.0019069062523240099 | 0.0018936491214313319 | 0.002671817712757319 | 0.0027783174664853315 |
| False positives / image, no floor | 3229.1959694232105 | 3330.496872828353 | 3242.3280055594164 | 4172.131341209173 |
| False positives / image, score ≥ 0.05 | 1997.8443363446838 | 2073.3578874218206 | 2677.5510771369004 | 2843.2738012508685 |
| False positives / image, score ≥ 0.25 | — | 447.72758860319664 | — | — |
| False positives / image, score ≥ 0.50 | 55.32661570535094 | 51.58790826963169 | 479.3015983321751 | 16.07991660875608 |

The 0.25 threshold is not stored by the official scorer, which records 0.05 and 0.50. It was counted from the saved update-2,000 boxes with the same IoU-0.50 unmatched-prediction rule. That recount reproduces the official 0.05 and 0.50 rates exactly, so the 0.25 rate uses the same match. Large update 8,000 and B1 were not rescored at 0.25.

Sensitivity AP50, with the 18 flagged validation twins removed, is 0.019731543639191787 at update 1,000 and 0.020772174337704966 at update 2,000. Large update 8,000 sensitivity AP50 was 0.01855183308873133.

## Every class at update 2,000

Index order is the v1.1 class list. Large update 8,000 is the source-space table in `airportvisionnet-v1.1-phase6-metrics-summary.json`. The locked B1 file records only the four focus classes, not this full vector.

| Class | Recovery AP50 | Recovery AP50–95 | Large 8,000 AP50 |
| --- | ---: | ---: | ---: |
| Aircraft | 0.13310181160703766 | 0.0314624567461342 | 0.14226837512578488 |
| Tug | 0.0006762610884701804 | 0.0001793699806670813 | 0.0007872937238296117 |
| Connected boarding bridge | 0.004111348792995974 | 0.0009280300960908176 | 0.014245802661969313 |
| Cargo loading equipment | 0.06247819317275069 | 0.014904748322297063 | 0.049295552212784394 |
| Connected catering truck | 0.00448380442043422 | 0.001111760974057062 | 0.003545872793041439 |
| Connected pushback tug | 0.014053365286557902 | 0.0033527232984107156 | 0.010867772200026804 |
| Worker | 0.06569753646313269 | 0.03216139828806615 | 0.015473559383339042 |
| Safety vest | 0.05659270334665712 | 0.022423360872236116 | 0.05153004834526339 |
| Cone | 0.0037423073448799313 | 0.0005556218107650993 | 0.0024354614528380504 |
| Baggage truck | 0.013113893637324089 | 0.01102632791154677 | 0.004684575179070655 |
| Catering truck | 0.002879029299741234 | 0.00046148302977463843 | 0.00431514266955642 |
| Fuel truck | 0.0051095096551652995 | 0.0023079230314788607 | 0.007949936658384416 |
| Ground power unit | 0.01262166302840088 | 0.004806856234030267 | 0.0002349493518608523 |
| Jet bridge | 0.003840782130773312 | 0.0006841751894410998 | 0.014760303711520598 |
| Ramp loader | 0.00045127746166554264 | 6.784677525405246e-05 | 0.0004741094872405965 |
| Rolling stairway | 0.012114314375151102 | 0.00991280385917406 | 0.02799711741881689 |
| Stairway | 0.008299755784668019 | 0.0036610212042480885 | 0.003470689410386133 |
| Tank hose | 0.012114565804496269 | 0.003351887732584173 | 0.0009084914854595943 |

## Ranking versus confidence

Saved boxes are the official post-NMS decode. Pre-topk and post-topk recall were not recorded, so those two stages are unavailable for this run. Post-NMS behavior is the table above.

On the 1,439 scored images and 4,886,493 decoded boxes at update 2,000:

| | Recovery 2,000 | Large 8,000 cached diagnostic |
| --- | ---: | ---: |
| Boxes / image | 3395.7560806115357 | 3309.687977762335 |
| Fraction of boxes with score ≥ 0.50 | 0.015726206913629057 | 0.15087710894572212 |
| Pearson, score vs best same-class IoU | 0.1209814598135543 | 0.141674800524105 |
| Mean score of IoU≥0.50 matches | 0.387901480045945 | 0.40261501532045396 |
| Mean score of other boxes | 0.11976758307262492 | 0.2558636035895812 |
| Objects whose first same-class IoU≥0.50 box is rank 1 | 0.0964228079612695 (717 / 7,436) | 0.03698224852071006 |
| Aircraft rank-1 fraction | 0.14859437751004015 (370 / 2,490) | 0.12449799196787148 |
| Worker rank-1 fraction | 0.07133917396745933 (57 / 799) | 0.07133917396745933 |
| Safety-vest rank-1 fraction | 0.10301953818827708 (58 / 563) | 0.10124333925399645 |
| Cone rank-1 fraction | 0 (0 / 289) | 0 |

The score mass moved down. Boxes at or above 0.50 fell from about 15.1% to 1.57%, and false positives per image at 0.50 fell from 479.3015983321751 to 51.58790826963169. That is confidence compression. It is not, by itself, a ranking gain.

The ranking evidence is mixed. The rank-1 fraction rose from 0.03698224852071006 to 0.0964228079612695, and aircraft rank-1 rose from 0.12449799196787148 to 0.14859437751004015. Pearson fell from 0.141674800524105 to 0.1209814598135543. Pooled precision at recall 0.50 fell from 0.002671817712757319 to 0.0018936491214313319. Unthresholded false positives per image stayed near 3,300. Ranked AP50, which has no confidence floor, rose by 0.003346503857173837. The gain survives a threshold-free metric, and it is small beside the B1 gap of 0.022841453257131862.

Aircraft AP50 moved from 0.14226837512578488 to 0.13310181160703766. Worker AP50 moved from 0.015473559383339042 to 0.06569753646313269. Cone AP50 moved from 0.0024354614528380504 to 0.0037423073448799313 and remains near zero. Cone rank-1 is still zero.

## Localization logged during training

These are window values from `metrics.jsonl`, not validation IoU. `mean_quality_target` equals `mean_positive_iou` because the positive classification target is that IoU. `saturated_sides` is 0 at every sampled update. The initializer's training log did not keep these fields, so there is no update-8,000 comparison.

| Update | Loss | Positive cls | Negative cls | Mean positive IoU | Offset L1 | Saturated sides | Positives | Hard negatives | Grad norm | Learning rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.7820526547729969 | 0.004234215948144993 | 0.1465716576203704 | 0.826239921383022 | 0.0019832481030067524 | 0 | 388 | 1485 | 9.099165916442871 | 1.0000000000000001e-07 |
| 100 | 0.8919140920042992 | 0.019540472829248756 | 0.030171849997714162 | 0.7873434498362297 | 0.0030382399814352936 | 0 | 548 | 1917 | 10.604796409606934 | 1e-05 |
| 250 | 0.7331678308546543 | 0.021737548201599566 | 0.03901571754249744 | 0.7916761341257992 | 0.00136868198776347 | 0 | 351 | 1398 | 11.802897453308105 | 9.864121795508741e-06 |
| 500 | 0.6483318097889423 | 0.02663878264138475 | 0.01748909702291712 | 0.8229635451213423 | 0.0028751145835113094 | 0 | 332 | 1335 | 6.224624156951904 | 9.055697555690607e-06 |
| 1,000 | 0.6932575069367886 | 0.016666054325469304 | 0.02541140664834529 | 0.8082248949142824 | 0.001707738644095609 | 0 | 332 | 1344 | 7.192795276641846 | 5.879021743976725e-06 |
| 1,500 | 0.6517706513404846 | 0.014392038200185198 | 0.03708244764129631 | 0.8347169495258394 | 0.0016281938675188586 | 0 | 303 | 1254 | 11.373997688293457 | 2.4577113291911627e-06 |
| 2,000 | 0.719848919659853 | 0.012589009595103562 | 0.017570312455063686 | 0.8064600222955935 | 0.0031497234123803322 | 0 | 378 | 1446 | 12.315263748168945 | 1.0000061514140843e-06 |

Positive IoU on the assigned cells stayed near 0.79–0.83 while ranked AP50 stayed near 0.02. The assigned boxes were already overlapping their targets. The validation gap is ranking and class calibration. Regression saturation did not appear in these windows.

## Research targets

AP50 improved on the Large update-8,000 reference and did not reach B1. High-confidence false positives fell by about an order of magnitude and are still above B1's 16.07991660875608 per image. Recall-matched precision did not improve. Cone AP50 rose and cone rank-1 did not. Aircraft AP50 fell. Worker AP50 rose and remains below B1.

The campaign is complete. The 2,000-update budget was not extended.
