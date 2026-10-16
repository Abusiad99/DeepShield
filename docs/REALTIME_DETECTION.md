# Real-time / live traffic detection

## The problem this solves

The model learns from **CICFlowMeter flow features** (77 statistics per
bidirectional flow: durations and inter-arrival times in microseconds,
packet-length statistics, flag counts, rates, active/idle times, …). It
cannot classify raw packets, and it gives meaningless results if live
traffic is turned into different or approximated features.

Before this version, DeepShield had **no network capture at all** (only CSV
uploads). The pipeline is now:

```
packets ─► flow assembly + CICFlowMeter features ─► same 77 features, same order
(scapy)    (Python cicflowmeter, inside src/live.py)    (name mapping, coverage + drift check)
        ─► saved preprocessing ─► LSTM over the 10 most recent flows ─► calibrated decision
        ─► SQLite (dashboard "Live monitor detections") + alerts (rate-limited)
```

No feature is invented: if a flow record does not provide ≥ 90 % of the
model's features it is rejected (counted as "rejected"); otherwise
missing values are filled with training medians and reported.

## Install (optional component)

```powershell
.\setup.ps1 -Live          # or: pip install -r requirements-live.txt
```

Windows additionally needs **Npcap** (https://npcap.com, tick "WinPcap API
compatible mode") and an **Administrator** PowerShell for live capture.

## Use

```powershell
python -m src.live --list-interfaces                 # find the interface name
python -m src.live --interface "Ethernet"            # live capture (Ctrl+C to stop)
python -m src.live --interface "Wi-Fi" --duration 300
python -m src.live --pcap capture.pcap               # analyse a capture file (Wireshark etc.)
python -m src.live --watch-dir C:\cicflowmeter\out   # score CSVs written by the Java CICFlowMeter
```

Options: `--no-store` (don't write to the database), `--no-alerts`,
`--once` (watch-dir: process existing files and exit). Detections appear
in the dashboard (`streamlit run dashboard.py`, section "Live monitor
detections") and alerts use the same Email/Telegram/Firebase settings as
the web app (risk = attack probability × 100 > `RISK_ALERT_THRESHOLD`,
at most one alert per class and source IP every 5 minutes).

Flows are scored when they end: TCP flows ~1 s after FIN/RST, other flows
after 120 s idle (CIC-IDS-2017's flow timeout), all open flows when the
capture stops.

## What was verified (in a Linux test environment)

| Check | Result |
|---|---|
| pcap with 10 TCP sessions, 40 SYN-scan probes, 5 DNS exchanges → flows | 55 flows extracted and scored, none rejected |
| Feature mapping of the Python cicflowmeter output | all 77 model features present (automated test) |
| Live capture on the loopback interface while making 10 HTTP requests | 10 flows scored ~2 s after the traffic |
| Detections written to the database and shown by the dashboard | yes (automated tests) |
| Java CICFlowMeter V4 CSV headers (watch-dir / upload) | all 77 features mapped (automated test) |
| Alerting path | same provider code as the web app (Email verified end-to-end earlier with a local SMTP server) |

Two compatibility bugs in the third-party tool had to be fixed for this to
work at all, and are handled in `src/live.py`: `cicflowmeter 0.2.0` uses
a packet hook that scapy ≥ 2.6 never calls (it silently produced 0
flows), and it only emitted a flow after 240 s of inactivity (too late for
live alerts).

## What is NOT verified — read before relying on it

- **Detection accuracy on live traffic is unknown.** The model's metrics
  come from the CIC-IDS-2017 test split. The Python `cicflowmeter` is a
  re-implementation of the Java CICFlowMeter-V3 that produced the dataset;
  some features (header lengths, flag counters, bulk and active/idle
  statistics) are computed differently, and your network differs from the
  2017 lab network. Every batch therefore reports the fraction of feature
  values outside the training range; frequent "outside the training range"
  warnings mean predictions are unreliable.
- For the most faithful features, run the official **Java CICFlowMeter**
  (https://github.com/ahlashkari/CICFlowMeter) and use `--watch-dir` on its
  output folder, or upload its CSVs in the web app.
- Not tested on Windows/Npcap in this audit (no Windows machine), and not
  tested against real attack traffic.
- Throughput depends on the Python flow builder; it is meant for a host or
  small network, not a high-speed link.

To validate on your network: capture known-benign traffic and run
`python -m src.live --pcap benign.pcap`; the false-positive count tells you
how the model behaves there. With labelled flow CSVs use
`python -m src.evaluate --csv flows.csv`.
