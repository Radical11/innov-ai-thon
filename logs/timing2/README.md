# Round 2 taught merged: timing2 evaluation (28 December 2026)

Source: [private Kaggle timing notebook, version 1](https://www.kaggle.com/code/swathya17/notebooke356f26f9c). The CSVs here are the saved predictions from that run, not training data.

| Test | Predictions | Run info | Answered | Runtime (s) | Mean samples | Mean tokens/puzzle |
|---|---|---|---:|---:|---:|---:|
| 2,000-puzzle timing | `predictions.csv` | `run_info.json` | 1,942/2,000 (97.1%) | 6276.3 | 3.98 | 1728.0 |
| 600-puzzle mock | `predictions_mock.csv` | `run_info_mock.json` | 582/600 (97.0%) | 6283.5 | 10.37 | 5767.4 |

Both runs used one Tesla T4 each and the same 1,720,574,976-parameter merged model (weight checksum recorded in both run-info files). Both inference times were below the 105-minute target. Coverage is not accuracy.

## Verify the mock score without a GPU

From the repository root:

```sh
python kit/evaluate.py logs/timing2/predictions_mock.csv data/mock/mock_test.jsonl --details
```

The predictions contain all 600 unique mock IDs and match the committed label IDs exactly. With the repository's official metric this gives objective **0.3413**, seen 0.5350, harder 0.2150, unseen 0.3445; 219/600 answers correct before family macro-averaging. This agrees with the existing rounded row in `report/results.csv`. The timing CSV also contains all 2,000 unique IDs; full timing-set accuracy is not established here.

The original Kaggle scoring step could not open `/tmp/repo/report/results.csv`, but the inference outputs were saved. The scoring code on main now creates the directory; the timing notebook also directs the report to `/kaggle/working/report/results.csv` for future runs so Kaggle preserves it with the notebook outputs.

## Round 4 output locations

The Round 4 training notebook uses a different testing script, `eval/quick_test.py`, which calls `solve.write_answers` to create the requested output directory. After a successful commit, retrieve:
- `round4/test_taught_think/predictions.csv` and `generations.jsonl`
- `round4/test_short_think/predictions.csv` and `generations.jsonl`
- their associated `logs/round4_test*.log` and training summaries
- merged weights in `merged_taught_think/base/` and `merged_short_think/base/` (keep in private storage, not ordinary Git)

All paths above are relative to `/kaggle/working`. This documents the intended paths; the ongoing run's outputs have not yet been verified.
