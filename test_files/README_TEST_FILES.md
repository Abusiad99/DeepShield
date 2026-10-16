# test_files/ — hand-made upload files (input validation only)

These small CSVs were written by hand for the original project. They are
**not real network traffic** and are **not** CIC-IDS-2017 data. They are
kept because they exercise the upload path and its error handling.

## Important: since this version they are rejected — by design

The original model used 13 features and silently filled everything else.
The current model uses the **77 CIC-IDS-2017 flow features** and accepts
an upload only if at least 90 % of them are present
(`MIN_FEATURE_COVERAGE`). Files 01–08 have only 13 feature columns, so
the app answers:

> HTTP 400 — *Prediction is not possible: the file contains only 13 of the
> model's 77 flow features …*

This is intentional: predicting from 13 real values and 64 invented ones
produced meaningless results (in the previous version the "DDoS" and
"PortScan" files were classified as `Normal`).

| File | Intended content | Result now |
|---|---|---|
| `test_01_normal_traffic.csv` … `test_08_unlabeled_traffic.csv` | hand-made rows (13 columns) | HTTP 400, too few features |
| `test_09_invalid_empty.csv` | header only | HTTP 400, no data rows |
| `test_10_invalid_missing_columns.csv` | unrelated columns | HTTP 400, too few features |
| `test_11_invalid_not_csv.txt` | wrong extension | HTTP 400, only `.csv` accepted |

(Without a trained model every upload returns HTTP 503 "No trained model
is available" first.)

## Files for testing real detection

- **After training on your computer:** `outputs/samples/heldout_<class>.csv`
  contains real CIC-IDS-2017 flows from the **test split** (never used for
  training), with their `Label` column; the result page compares the
  predictions with those labels.
- **Your own traffic:** a CSV exported by CICFlowMeter (Java V4 or Python
  `cicflowmeter`), or `python -m src.live --pcap capture.pcap`.

## How to try

```powershell
.\run.ps1
curl.exe -F "file=@test_files\test_10_invalid_missing_columns.csv" http://localhost:5000/predict
curl.exe -F "file=@outputs\samples\heldout_PortScan.csv" http://localhost:5000/predict
```
