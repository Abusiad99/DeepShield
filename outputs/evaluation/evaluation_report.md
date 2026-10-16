# DeepShield evaluation — Test split (re-evaluated)

Generated: 2026-10-16T11:24:55+00:00  
Model version: 20261016-112005  
Rows evaluated: 385,505  
Attack decision threshold (calibrated on validation): 0.5104

## Overall (multiclass, with the calibrated threshold)

| Metric | Value |
|---|---|
| Accuracy | 0.9894 |
| Macro F1 | 0.7493 |
| Weighted F1 | 0.9913 |
| Macro precision / recall | 0.6889 / 0.9679 |

## Attack vs benign

| Metric | Value |
|---|---|
| Attack detection rate (recall) | 99.48 % |
| False-positive rate (benign flagged) | 1.12 % |
| False-negative rate (attacks missed) | 0.52 % |
| ROC-AUC | 0.9995 |
| PR-AUC | 0.9966 |

## Per class

| Class | Precision | Recall | F1 | Support | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| Normal | 0.9991 | 0.9888 | 0.9939 | 331,964 | 0.9995 |
| DoS | 0.9850 | 0.9838 | 0.9844 | 19,276 | 0.9999 |
| DDoS | 0.9976 | 0.9995 | 0.9986 | 18,287 | 1.0000 |
| PortScan | 0.9385 | 0.9988 | 0.9677 | 13,619 | 0.9995 |
| Brute Force | 0.8661 | 0.9910 | 0.9243 | 1,547 | 0.9996 |
| Web Attack | 0.3800 | 0.9925 | 0.5496 | 268 | 0.9999 |
| Bot | 0.2132 | 0.9554 | 0.3486 | 538 | 0.9992 |
| Other | 0.1316 | 0.8333 | 0.2273 | 6 | 0.9925 |

## Weak attack categories

- **Web Attack** — F1 0.5496, support 268 (F1 below 0.8)
- **Bot** — F1 0.3486, support 538 (F1 below 0.8)
- **Other** — F1 0.2273, support 6 (few test samples (<50))

## Detection by original CIC-IDS-2017 label

| Original label | Class | Rows | Flagged as attack | Correct class |
|---|---|---|---|---|
| BENIGN | Normal | 331,964 | 1.12 % | 98.88 % |
| Bot | Bot | 538 | 95.54 % | 95.54 % |
| DDoS | DDoS | 18,287 | 99.96 % | 99.95 % |
| DoS GoldenEye | DoS | 3,060 | 98.66 % | 98.66 % |
| DoS Hulk | DoS | 15,948 | 98.74 % | 98.32 % |
| DoS slowloris | DoS | 268 | 99.63 % | 98.51 % |
| FTP-Patator | Brute Force | 1,090 | 100.00 % | 98.99 % |
| Infiltration | Other | 6 | 83.33 % | 83.33 % |
| PortScan | PortScan | 13,619 | 99.96 % | 99.88 % |
| SSH-Patator | Brute Force | 457 | 100.00 % | 99.34 % |
| Web Attack � Brute Force | Web Attack | 268 | 100.00 % | 99.25 % |

## Inference performance

- Single flow: 60.37 ms
- Batch of 4096: 19718.2 flows/s
- Process memory: 2306.6 MB

## Confusion matrix (rows = true, columns = predicted)

| | Normal | DoS | DDoS | PortScan | Brute Force | Web Attack | Bot | Other |
|---|---|---|---|---|---|---|---|---|
| **Normal** | 328,239 | 271 | 44 | 836 | 232 | 413 | 1,897 | 32 |
| **DoS** | 243 | 18,963 | 0 | 54 | 3 | 13 | 0 | 0 |
| **DDoS** | 7 | 0 | 18,278 | 1 | 0 | 0 | 0 | 1 |
| **PortScan** | 5 | 4 | 0 | 13,603 | 0 | 7 | 0 | 0 |
| **Brute Force** | 0 | 13 | 0 | 0 | 1,533 | 1 | 0 | 0 |
| **Web Attack** | 0 | 0 | 0 | 0 | 2 | 266 | 0 | 0 |
| **Bot** | 24 | 0 | 0 | 0 | 0 | 0 | 514 | 0 |
| **Other** | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
