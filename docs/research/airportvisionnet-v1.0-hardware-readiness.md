# AirportVisionNet v1.0 — Hardware readiness

Inspection was the local Windows machine during this preflight. No driver or package was reinstalled.

| Item | Measured |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| `nvidia-smi` | Driver 573.01, 12,227 MiB |
| Total VRAM from PyTorch | 12,226.6 MiB |
| Free VRAM at inspection | 10,940.0 MiB |
| Compute capability | 12.0 |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA build | 12.8 |
| CUDA available | Yes |
| FP16 | Supported |
| BF16 | Supported (`torch.cuda.is_bf16_supported()` is true) |
| Free disk on the repo volume | 243.56 GB |
| DataLoader | Windows default is 0 workers, `pin_memory` false, start method `spawn`, and the settings object does not start processes |

The installed PyTorch build sees this GPU and can allocate BF16 autocast tensors on it. That is the compatibility check. It is not a training run.

## Synthetic memory

Each selected profile received one forward and one backward on a random `1×3×640×640` tensor, in BF16 autocast, with weights left in FP32. No optimizer was constructed. No iteration was repeated. No airport image was used. Gradients were finite for every measured profile. Resolutions above 640, and batch sizes above 1, were not run. They are untested.

The backward high-water mark is `torch.cuda.max_memory_allocated` after `loss.backward()`. For Large and XL it equals the forward high-water mark. For Base it is 92,672 bytes higher. The backward pass did not need a second copy of the forward peak. That measurement does not include AdamW state.

| Profile | Parameters | Parameter bytes | Forward allocated | Forward and backward allocated | Reserved | Finite |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 14,358,116 | 57,432,464 | 1,622,808,064 | 1,622,900,736 | 1,753,219,072 | Yes |
| Large | 23,449,904 | 93,799,616 | 2,303,187,456 | 2,303,187,456 | 2,483,027,968 | Yes |
| XL | 40,880,624 | 163,522,496 | 3,142,775,808 | 3,142,775,808 | 3,229,614,080 | Yes |

These parameter counts match the RGB profiles. The optional segmentation, adapter, and temporal modules were not in these graphs.

## Estimated optimizer state

AdamW keeps two FP32 moment buffers, 8 bytes per parameter. This table is that product. It was not measured, because no optimizer was constructed.

| Profile | Estimated optimizer state | Forward/backward peak plus that estimate |
| --- | ---: | ---: |
| Base | 114,864,928 bytes | 1,737,765,664 bytes |
| Large | 187,599,232 bytes | 2,490,786,688 bytes |
| XL | 327,044,992 bytes | 3,469,820,800 bytes |

The right-hand column is a planning estimate. It adds the measured synthetic peak to the unmeasured moment buffers. It does not include optimizer-step workspace, a second live micro-batch, or the DataLoader. Synthetic profiling does not establish full-training memory.

At batch 1 and 640, all three profiles leave several gigabytes between the reserved figure and the 12,227 MiB card. That headroom was not used to search for a larger batch or a higher resolution.
