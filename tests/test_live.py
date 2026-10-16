"""
Tests for src/live.py (network capture -> flows -> features -> model).

* integration: a pcap generated here with scapy (normal TCP sessions, a
  SYN port scan, DNS) is processed by the real `cicflowmeter` flow
  builder and scored by a tiny model trained on TEST-ONLY synthetic data.
  This verifies the mechanics (packet -> flow -> feature mapping ->
  windows -> decision -> database), NOT detection quality.
* live_network: a real capture on the loopback interface, only when
  DEEPSHIELD_LIVE_TESTS=1 (needs administrator/root rights).
"""

import os
import subprocess
import sys
import threading
import time

import pandas as pd
import pytest

from src import config, db

pytest.importorskip("scapy")
pytest.importorskip("cicflowmeter")


def _write_pcap(path):
    from scapy.all import IP, TCP, UDP, Raw, wrpcap

    pk, t = [], [1700000000.0]

    def add(p, dt=0.005):
        t[0] += dt
        p.time = t[0]
        pk.append(p)

    for s in range(10):  # 10 complete TCP sessions
        sp = 40000 + s
        add(IP(src="10.0.0.2", dst="10.0.0.9") / TCP(sport=sp, dport=80, flags="S", window=64240))
        add(IP(src="10.0.0.9", dst="10.0.0.2") / TCP(sport=80, dport=sp, flags="SA", window=65160))
        add(IP(src="10.0.0.2", dst="10.0.0.9") / TCP(sport=sp, dport=80, flags="PA") / Raw(b"GET / HTTP/1.1\r\n\r\n"))
        add(IP(src="10.0.0.9", dst="10.0.0.2") / TCP(sport=80, dport=sp, flags="PA") / Raw(b"x" * 900))
        add(IP(src="10.0.0.2", dst="10.0.0.9") / TCP(sport=sp, dport=80, flags="FA"))
        add(IP(src="10.0.0.9", dst="10.0.0.2") / TCP(sport=80, dport=sp, flags="FA"))
    for port in range(1, 41):  # 40 SYN-scan probes
        add(IP(src="10.0.0.66", dst="10.0.0.9") / TCP(sport=55555, dport=port, flags="S"), 0.001)
        add(IP(src="10.0.0.9", dst="10.0.0.66") / TCP(sport=port, dport=55555, flags="RA"), 0.001)
    for q in range(5):         # 5 DNS exchanges
        add(IP(src="10.0.0.2", dst="8.8.8.8") / UDP(sport=50000 + q, dport=53) / Raw(b"q" * 30))
        add(IP(src="8.8.8.8", dst="10.0.0.2") / UDP(sport=53, dport=50000 + q) / Raw(b"a" * 80))
    wrpcap(str(path), pk)
    return 10 + 40 + 5


class _Recorder:
    def __init__(self):
        self.lines = []

    def __call__(self, msg):
        self.lines.append(msg)


@pytest.mark.integration
@pytest.mark.slow
def test_pcap_flows_are_extracted_mapped_and_scored(trained_models_dir, tmp_path, temp_db_path):
    from src import live, predict

    expected_flows = _write_pcap(tmp_path / "t.pcap")
    bundle = predict.get_bundle()
    scorer = live.FlowScorer(bundle, source="pcap", out=_Recorder(), send_alerts=False)
    captured = []
    original_score = scorer.score

    def spy(df):
        captured.append(df)
        return original_score(df)

    scorer.score = spy
    stats = live.run_capture(scorer, pcap=str(tmp_path / "t.pcap"))
    assert stats["flows"] == expected_flows                 # every flow scored
    assert stats["rejected"] == 0
    frame = pd.concat(captured)
    _X, details = __import__("src.pipeline", fromlist=["x"]).frame_to_model_input(frame, bundle)
    assert details["missing_columns"] == []                # cicflowmeter provides all 77 model features
    assert set(frame["dst_port"]) >= {80, 53}


@pytest.mark.integration
@pytest.mark.slow
def test_detections_are_stored_for_the_dashboard(trained_models_dir, tmp_path, temp_db_path, monkeypatch):
    from src import live, predict

    bundle = predict.get_bundle()
    scorer = live.FlowScorer(bundle, source="test", out=_Recorder(), send_alerts=False)
    # force every flow to be called an attack, to test storage independent of the tiny model
    monkeypatch.setattr(type(bundle), "attack_threshold", property(lambda self: 0.0))
    _write_pcap(tmp_path / "t.pcap")
    live.run_capture(scorer, pcap=str(tmp_path / "t.pcap"))
    rows = db.get_live_detections(1000)
    assert len(rows) == scorer.stats["attacks"] > 0
    assert {"src_ip", "dst_port", "predicted_class", "attack_probability", "model_version"} <= set(rows[0])


@pytest.mark.integration
@pytest.mark.slow
def test_watch_dir_scores_cicflowmeter_v4_csv_once(trained_models_dir, tmp_path, synthetic_flows_csv, temp_db_path):
    from src import features, live, predict

    df = pd.read_csv(synthetic_flows_csv)
    v4 = {canon: alias for alias, canon in features._CICFLOWMETER_NAMES.items()}
    df = df.rename(columns=lambda c: v4.get(c.strip(), c))
    (tmp_path / "out").mkdir()
    df.to_csv(tmp_path / "out" / "flows.csv", index=False)
    scorer = live.FlowScorer(predict.get_bundle(), source="watch", out=_Recorder(), send_alerts=False)
    stats = live.watch_directory(scorer, str(tmp_path / "out"), once=True)
    assert stats["flows"] == len(df)


@pytest.mark.integration
def test_live_command_without_model_explains(tmp_path):
    env = dict(os.environ, PYTHONPATH=config.BASE_DIR, MODEL_DIR=str(tmp_path), TF_CPP_MIN_LOG_LEVEL="3")
    r = subprocess.run([sys.executable, "-m", "src.live", "--pcap", "x.pcap"], cwd=config.BASE_DIR, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 1 and "no usable trained model" in r.stdout


@pytest.mark.live_network
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("DEEPSHIELD_LIVE_TESTS") != "1",
                    reason="set DEEPSHIELD_LIVE_TESTS=1 (needs admin/root) to capture real packets")
def test_live_capture_on_loopback(trained_models_dir, temp_db_path):
    import http.server
    import socketserver
    import urllib.request

    from src import live, predict

    handler = http.server.SimpleHTTPRequestHandler
    server = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def traffic():
        time.sleep(2)
        for _ in range(8):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
            time.sleep(0.2)

    threading.Thread(target=traffic, daemon=True).start()
    iface = "lo" if sys.platform.startswith("linux") else None
    scorer = live.FlowScorer(predict.get_bundle(), source="live", out=_Recorder(), send_alerts=False)
    stats = live.run_capture(scorer, interface=iface, duration=8)
    server.shutdown()
    assert stats["flows"] >= 8
