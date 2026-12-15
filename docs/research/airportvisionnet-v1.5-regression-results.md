# v1.5 regression

Date: 2026-12-15. No optimizer update. No checkpoint write.

- `tests/test_airportvisionnet_v15.py`: 6 passed. Covers the 18-class contract, the diagnostic allocator, the zero-update resume and the shape rejection, sequence capping, the sub-cell round trip, the parameter ceiling, and the untrained joint copy.
- `tests/test_airportvisionnet_v1_integration.py::test_checkpoint_resume_rejects_a_shape_mismatch`: passed after the schedule contract change. A budget of zero loads the checkpoint and returns. A class-head shape mismatch still raises. The recorder's `step` was not called.
- Historical suites `test_airportvisionnet_v14.py`, `test_airportvisionnet_v13_phase3.py`, `test_airportvisionnet_v13_phase2.py`, `test_airportvisionnet_v13_supervision.py`, `test_airportvisionnet_v12.py`, `test_airportvisionnet_v12_large_recovery.py`, `test_airportvisionnet_v1_phase2.py`, `test_airportvisionnet_v1_phase3.py`, `test_airportvisionnet_v1_learning.py`, and `test_airportvisionnet_v1_integration.py`: passed, exit code 0.

The locked decoder tests still see selection `flat` and 300 candidates. Production promotion still raises. Training authorization still raises when the flag is absent.
