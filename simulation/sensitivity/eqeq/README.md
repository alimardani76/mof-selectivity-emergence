# Periodic EQeq and matched-pose charge sensitivity

The charge assignment is based on Wilmer et al., https://doi.org/10.1021/jz3008485. The reference parameters and regression fixtures are available at https://github.com/danieleongari/EQeq/tree/6490320942fde98ad92a2d5f679887e3480051f5. Obtain that exact checkout before reproducing the charge solver. `data/charge_sensitivity/scheme.json` records the parameter-file hashes; the full-precision alternative force fields and regression results are supplied here.

From the repository root:

```sh
python simulation/sensitivity/eqeq/periodic_eqeq.py --reference-dir /path/to/EQeq --out generated/eqeq
```

The matched-pose energy-scoring and uncertainty source is retained in `charge_runner.py` and `analyze_charges.py`. These routines require the original million-pose `poses.npy`, `native_reduced.npy`, `wca_reduced.npy` and associated JSON records for each of the 15 framework/seed streams, plus the compatible RASPALIB 3.0.29 fixed-position adapter and its runtime. Set `MOF_REPLAY_ROOT` to the input archive root, `MOF_SWITCHING_ARCHIVE` to the switching directory containing `traces/`, `backend.py`, `trace_worker.py`, `analyze.py` and its runtime launcher, and `MOF_CHARGE_OUTPUT` to an output directory containing the charge-validation tables and full-precision force fields. The original arrays and engine binary are not deposited here; this is an archival production source, not a standalone exact replay. The released seed-level tables support numerical reaggregation without the external arrays.
