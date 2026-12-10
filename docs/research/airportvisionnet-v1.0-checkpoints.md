# AirportVisionNet v1.0 — Checkpoints

Training is prohibited. The registry writer stores an initialized state. It refuses to mark that state trained, evaluated, or research-approved.

Schema: `airportvisionnet-v1-registry-1`.

A file contains the architecture profile, stage, config, task configuration, dataset fingerprint, class-mapping version, git commit, epoch, update counter, RNG state, and optional slots for optimizer, scheduler, and AMP state. Those slots are null until a future authorized run fills them. `trained`, `validated`, and `production_approved` are stored false.

Readiness values:

| State | Meaning |
| --- | --- |
| `architecture-only` | No weights are claimed. The code exists. |
| `initialized` | A state dict from construction, not from an optimizer. |
| `trained-unvalidated` | Reserved. This writer raises if asked to use it. |
| `evaluated` | Reserved. This writer raises. |
| `research-approved` | Reserved. This writer raises. |

`save_research_checkpoint` writes a temporary file in the same directory and replaces the destination with `os.replace`. If the destination exists, it raises `FileExistsError` unless `allow_existing` is set. Historical files are not replaced by default.

`load_research_checkpoint` checks the schema and reports whether the profile matches. The load report forces `trained` and `validated` to false. `partial_load_report` lists missing and unexpected keys. It does not invent values for the missing ones.

`promote_to_production` raises. There is no automatic copy onto the production detector.

The older `save_detector` path, schema `airportvisionnet-v1`, still writes an RGB config and state dict and still omits an optimizer. A random RGB file from that path is not a trained checkpoint.
