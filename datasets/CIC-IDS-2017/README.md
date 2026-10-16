# datasets/CIC-IDS-2017 — put the real dataset here

This folder is where `python -m src.train` looks for the **real
CIC-IDS-2017** data. It is intentionally empty in the repository: the
dataset (~1 GB) is never committed to Git (see `.gitignore`), and
DeepShield never uses sample or synthetic data for training.

## 1. Download

From the Canadian Institute for Cybersecurity (University of New Brunswick):

- Dataset page: https://www.unb.ca/cic/datasets/ids-2017.html
- File to download: **`MachineLearningCSV.zip`** (≈ 224 MB), direct link:
  http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/CIC-IDS-2017/CSVs/MachineLearningCSV.zip

Or, if your network allows it, from the project folder:

```powershell
python download_dataset.py
```

## 2. Place the files

Extract the zip and copy the CSV files into **this folder**. Either layout
works — sub-folders are searched automatically and nothing needs to be
merged or renamed:

```
datasets/CIC-IDS-2017/
├── README.md
└── MachineLearningCVE/                                  (folder from the zip, or put the CSVs directly here)
    ├── Monday-WorkingHours.pcap_ISCX.csv                 (benign only)
    ├── Tuesday-WorkingHours.pcap_ISCX.csv                (FTP/SSH-Patator)
    ├── Wednesday-workingHours.pcap_ISCX.csv              (DoS Hulk/GoldenEye/slowloris/Slowhttptest, Heartbleed)
    ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv     (Web attacks)
    ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv (Infiltration)
    ├── Friday-WorkingHours-Morning.pcap_ISCX.csv          (Bot)
    ├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    └── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

Use all 8 files: each attack type is in only one of them. The
"GeneratedLabelledFlows / TrafficLabelling" variant of the dataset is also
accepted (its identifier columns such as IPs and timestamps are ignored).

## 3. Check and train

```powershell
python -m src.train
```

Before anything is loaded, every file is checked and listed as `[OK ]` or
`[BAD]` with the reason (unreadable, no `Label` column, missing flow
columns, sample/synthetic file name). Missing official files are listed as
a warning. Rows with NaN/Infinity and exact duplicate rows are removed and
counted per file. If the folder is empty, training stops with instructions
— nothing in `models/` is changed.

A different location can be used without editing code: set
`DATA_DIR=D:\path\to\csvs` in `.env`, or run
`python -m src.train --data-dir D:\path\to\csvs`.

## Citation

Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, "Toward Generating
a New Intrusion Detection Dataset and Intrusion Traffic Characterization",
ICISSP 2018. Check the dataset's terms of use on the CIC website before
redistributing any part of it.
