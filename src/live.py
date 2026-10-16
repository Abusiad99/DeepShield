"""
live.py
-------
Network traffic -> flows -> CIC-IDS-2017 features -> trained model ->
attack decisions -> SQLite (dashboard) + alerts.

DeepShield's model consumes CICFlowMeter flow features, so live traffic
must be turned into the SAME features first. This module uses the
open-source Python `cicflowmeter` package (a re-implementation of the
CICFlowMeter tool that produced CIC-IDS-2017) to assemble packets into
bidirectional flows and compute their statistics (durations in
microseconds, like the dataset). No feature is invented: flows are mapped
onto the model's feature order by name, and the same coverage and
out-of-range (drift) checks as for uploads are applied.

Modes:
    python -m src.live --pcap capture.pcap            # offline capture file
    python -m src.live --interface "Ethernet"         # live capture (admin / root;
                                                      #  Windows needs Npcap)
    python -m src.live --watch-dir flows_out          # CSVs written by the Java
                                                      #  CICFlowMeter (most faithful)
    python -m src.live --list-interfaces

Requires the optional packages in requirements-live.txt (scapy,
cicflowmeter) for --pcap / --interface.

IMPORTANT limitation: the Python cicflowmeter is not byte-for-byte
identical to the Java CICFlowMeter-V3 used for CIC-IDS-2017 (e.g. header
lengths, flag counters, active/idle and bulk statistics). Detection
quality on live traffic is therefore NOT the same as the test-split
metrics and has not been validated; every scored batch reports how many
feature values fall outside the training range.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src import alerts, config, db, features
from src.artifacts import ArtifactError
from src.sequence_builder import build_inference_windows

logger = logging.getLogger(__name__)

_ID_FIELDS = {"Source IP": "src_ip", "Destination IP": "dst_ip", "Source Port": "src_port",
              "Destination Port": "dst_port", "Protocol": "protocol"}


def _timestamped_print(message: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {message}", flush=True)


class FlowScorer:
    """
    Buffers completed flows and scores them in batches with the trained
    model. Each flow is scored as the last element of a window made of
    the flows that completed just before it (same convention as training).
    """

    def __init__(self, bundle, source: str = "live", out=None, store: bool = True,
                 send_alerts: bool = True):
        self.bundle = bundle
        self.source = source
        self.out = out or _timestamped_print
        self.store = store
        self.send_alerts = send_alerts
        self.pending: List[Dict] = []
        self.context = deque(maxlen=bundle.timesteps - 1)
        self.lock = threading.Lock()
        self.last_flush = time.time()
        self.last_alert: Dict[tuple, float] = {}
        self.stats = {"flows": 0, "attacks": 0, "rejected": 0, "batches": 0,
                      "by_class": {}, "max_drift": 0.0}

    # cicflowmeter "output writer" interface
    def write(self, flow: dict) -> None:
        with self.lock:
            self.pending.append(flow)
            due = (len(self.pending) >= config.LIVE_BATCH_FLOWS
                   or time.time() - self.last_flush >= config.LIVE_FLUSH_SECONDS)
        if due:
            self.flush()

    def flush_if_due(self) -> None:
        with self.lock:
            due = bool(self.pending) and time.time() - self.last_flush >= config.LIVE_FLUSH_SECONDS
        if due:
            self.flush()

    def flush(self) -> List[dict]:
        with self.lock:
            batch, self.pending = self.pending, []
            self.last_flush = time.time()
        if not batch:
            return []
        return self.score(pd.DataFrame(batch))

    def score(self, df: pd.DataFrame) -> List[dict]:
        from src.pipeline import frame_to_model_input

        try:
            X, details = frame_to_model_input(df, self.bundle)
        except ValueError as exc:  # InsufficientDataError: not CICFlowMeter-style flows
            self.stats["rejected"] += len(df)
            self.out(f"[live] {len(df)} flow(s) rejected: {exc}")
            return []
        ctx = np.array(self.context, dtype=np.float32).reshape(-1, X.shape[1])
        windows = build_inference_windows(np.vstack([ctx, X]), self.bundle.timesteps)[len(ctx):]
        probs = self.bundle.predict_windows(windows)
        cls, p_attack = self.bundle.decide(probs)
        for row in X:
            self.context.append(row)

        drift = self.bundle.preprocessor.out_of_range_fraction(X)
        classes = self.bundle.classes
        normal_idx = classes.index(config.NORMAL_CLASS)
        ids = self._identifiers(df)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        detections = []
        for i in range(len(X)):
            name = classes[cls[i]]
            self.stats["by_class"][name] = self.stats["by_class"].get(name, 0) + 1
            if cls[i] == normal_idx:
                continue
            det = {"timestamp": now, **ids[i], "predicted_class": name,
                   "attack_probability": round(float(p_attack[i]), 4),
                   "model_version": self.bundle.version, "drift": round(float(drift[i]), 3),
                   "source": self.source}
            detections.append(det)
        self.stats["flows"] += len(X)
        self.stats["attacks"] += len(detections)
        self.stats["batches"] += 1
        self.stats["max_drift"] = max(self.stats["max_drift"], float(drift.mean()))

        if detections:
            for d in detections:
                self.out(f"[live] ATTACK {d['predicted_class']:<11} p={d['attack_probability']:.3f} "
                         f"{d['src_ip']}:{d['src_port']} -> {d['dst_ip']}:{d['dst_port']} ({d['protocol']})"
                         + (f"  [out-of-range features {d['drift'] * 100:.0f}%]" if d['drift'] > config.DRIFT_WARNING_FRACTION else ""))
            if self.store:
                db.save_live_detections(detections)
            if self.send_alerts:
                self._alert(detections)
        if details.get("drift_warning"):
            self.out(f"[live] WARNING: {details['out_of_range_fraction'] * 100:.0f} % of feature values in "
                     f"this batch are outside the training range - predictions may be unreliable.")
        return detections

    @staticmethod
    def _identifiers(df: pd.DataFrame) -> List[dict]:
        cols = {}
        for col in df.columns:
            canon = features.canonical_name(col)
            if canon in _ID_FIELDS and _ID_FIELDS[canon] not in cols:
                cols[_ID_FIELDS[canon]] = col
        out = []
        for _, row in df.iterrows():
            rec = {}
            for key in ("src_ip", "dst_ip", "src_port", "dst_port", "protocol"):
                v = row[cols[key]] if key in cols else None
                if key in ("src_port", "dst_port"):
                    try:
                        v = int(v)
                    except (TypeError, ValueError):
                        v = None
                elif v is not None:
                    v = str(v)
                rec[key] = v
            out.append(rec)
        return out

    def _alert(self, detections: List[dict]) -> None:
        for d in detections:
            risk = d["attack_probability"] * 100
            if risk <= config.RISK_ALERT_THRESHOLD:
                continue
            key = (d["predicted_class"], d["src_ip"])
            if time.time() - self.last_alert.get(key, 0) < config.LIVE_ALERT_COOLDOWN_SECONDS:
                continue
            self.last_alert[key] = time.time()
            alerts.send_alerts(
                filename=f"live {d['src_ip']}:{d['src_port']} -> {d['dst_ip']}:{d['dst_port']}",
                predicted_class=d["predicted_class"], confidence=d["attack_probability"],
                risk_score=round(risk, 2), timestamp=d["timestamp"],
            )

    def summary(self) -> str:
        s = self.stats
        return (f"[live] flows scored: {s['flows']}, classified as attack: {s['attacks']}, "
                f"rejected: {s['rejected']}, per class: {s['by_class']}")


# --------------------------------------------------------------------------
# Packet capture (Python cicflowmeter + scapy)
# --------------------------------------------------------------------------
def _require_capture_libs():
    import importlib.util

    missing = [m for m in ("scapy", "cicflowmeter") if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(
            "Packet capture needs the optional live-capture packages:\n"
            "    pip install -r requirements-live.txt\n"
            "On Windows also install Npcap (https://npcap.com) and run the terminal as Administrator.\n"
            f"(not installed: {', '.join(missing)})"
        )


_session_lock = threading.Lock()


def _session_class(sink: FlowScorer):
    from cicflowmeter.flow_session import FlowSession

    class DeepShieldFlowSession(FlowSession):
        # "url" mode only creates an unused HTTP session object; the real
        # output writer is replaced by the scorer below.
        output_mode = "url"
        output = "http://127.0.0.1:9/unused"
        fields = None
        verbose = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.output_writer = sink

        # cicflowmeter 0.2.0 implements the scapy < 2.6 hook
        # `on_packet_received`; scapy >= 2.6 only calls `process()`, so
        # without this bridge no packet ever reaches the flow builder and
        # zero flows are produced (silently).
        def process(self, pkt):
            with _session_lock:
                self.on_packet_received(pkt)
            return None

        def flush_all(self):
            """Emit every flow still open (end of capture file / capture stopped)."""
            with _session_lock:
                self.garbage_collect(None)

        def collect_finished(self, now: float) -> int:
            """
            Emits flows that are finished, so live detections are not delayed:
            TCP flows that saw FIN or RST and have been quiet for
            LIVE_FIN_GRACE_SECONDS, and any flow idle for LIVE_IDLE_TIMEOUT_SECONDS
            or longer than LIVE_IDLE_TIMEOUT_SECONDS in total (CIC-IDS-2017
            used a 120 s flow timeout). The stock cicflowmeter only emits a
            flow after 240 s of inactivity.
            """
            emitted = 0
            with _session_lock:
                for key in list(self.flows.keys()):
                    flow = self.flows.get(key)
                    if flow is None or not flow.packets:
                        continue
                    idle = now - float(flow.latest_timestamp)
                    ended = any("TCP" in p and (p["TCP"].flags & 0x05) for p, _ in flow.packets[-3:])
                    if ((ended and idle >= config.LIVE_FIN_GRACE_SECONDS)
                            or idle >= config.LIVE_IDLE_TIMEOUT_SECONDS
                            or float(flow.latest_timestamp - flow.start_timestamp) >= config.LIVE_IDLE_TIMEOUT_SECONDS):
                        self.output_writer.write(flow.get_data(self.fields))
                        del self.flows[key]
                        emitted += 1
            return emitted

    return DeepShieldFlowSession


def _is_ip_tcp_udp(pkt) -> bool:
    from scapy.layers.inet import IP, TCP, UDP

    return IP in pkt and (TCP in pkt or UDP in pkt)


def run_capture(scorer: FlowScorer, pcap: Optional[str] = None, interface: Optional[str] = None,
                duration: Optional[float] = None) -> dict:
    _require_capture_libs()
    from scapy.sendrecv import AsyncSniffer

    session = _session_class(scorer)()   # an instance, so open flows can be flushed at the end
    # Packet filtering is done in Python (lfilter) rather than with a BPF
    # filter, which would require libpcap/tcpdump to compile.
    kwargs = dict(lfilter=_is_ip_tcp_udp, prn=None, session=session, store=False)
    if pcap:
        sniffer = AsyncSniffer(offline=pcap, **kwargs)
    else:
        sniffer = AsyncSniffer(iface=interface, **kwargs)
    sniffer.start()
    stop_collector = threading.Event()

    def _collector():  # live capture: emit finished flows every second
        while not stop_collector.wait(1.0):
            session.collect_finished(time.time())
            scorer.flush_if_due()

    collector = None
    if not pcap:
        collector = threading.Thread(target=_collector, daemon=True, name="flow-collector")
        collector.start()
    try:
        if duration:
            sniffer.join(timeout=duration)
            if sniffer.running:
                sniffer.stop()
        sniffer.join()
    except KeyboardInterrupt:
        if sniffer.running:
            sniffer.stop()
        sniffer.join()
    stop_collector.set()
    if collector:
        collector.join(timeout=5)
    session.flush_all()
    scorer.flush()
    return scorer.stats


def list_interfaces() -> List[str]:
    _require_capture_libs()
    from scapy.all import get_if_list

    return list(get_if_list())


# --------------------------------------------------------------------------
# Watch a folder of CICFlowMeter CSV output
# --------------------------------------------------------------------------
def watch_directory(scorer: FlowScorer, folder: str, poll_seconds: float = 2.0,
                    once: bool = False) -> dict:
    """Scores new rows appended to *.csv files in `folder` (e.g. Java CICFlowMeter output)."""
    from src.cleaning import load_and_prepare_for_inference
    from src.cleaning import InsufficientDataError

    seen: Dict[str, int] = {}
    while True:
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if not name.lower().endswith(".csv"):
                continue
            path = os.path.join(folder, name)
            try:
                df = load_and_prepare_for_inference(path)
            except InsufficientDataError:
                continue
            new = df.iloc[seen.get(path, 0):]
            if len(new):
                seen[path] = len(df)
                scorer.score(new.reset_index(drop=True))
        if once:
            return scorer.stats
        time.sleep(poll_seconds)


def main(argv=None):
    from src.logging_config import setup_logging
    from src.predict import get_bundle

    parser = argparse.ArgumentParser(description="DeepShield live / offline flow monitoring.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pcap", help="analyse a capture file (.pcap / .pcapng)")
    group.add_argument("--interface", help="capture live traffic on this network interface")
    group.add_argument("--watch-dir", help="score CICFlowMeter CSV files written to this folder")
    group.add_argument("--list-interfaces", action="store_true", help="show capture interfaces")
    parser.add_argument("--duration", type=float, help="stop live capture after N seconds")
    parser.add_argument("--no-store", action="store_true", help="do not write detections to the database")
    parser.add_argument("--no-alerts", action="store_true", help="do not send alerts")
    parser.add_argument("--once", action="store_true", help="--watch-dir: process existing files once and exit")
    args = parser.parse_args(argv)
    setup_logging()

    if args.list_interfaces:
        for name in list_interfaces():
            print(name)
        return 0
    try:
        bundle = get_bundle()
    except ArtifactError as exc:
        print(f"ERROR: no usable trained model: {exc}\n{exc.hint}")
        return 1
    db.init_db()
    source = "pcap" if args.pcap else ("watch" if args.watch_dir else "live")
    scorer = FlowScorer(bundle, source=source, store=not args.no_store, send_alerts=not args.no_alerts)
    print(f"[live] model {bundle.version}, attack threshold {bundle.attack_threshold:.3f}; source: {source}")
    print("[live] NOTE: live-traffic accuracy is not validated; see docs/REALTIME_DETECTION.md")
    try:
        if args.watch_dir:
            watch_directory(scorer, args.watch_dir, once=args.once)
        else:
            run_capture(scorer, pcap=args.pcap, interface=args.interface, duration=args.duration)
    except KeyboardInterrupt:
        scorer.flush()
    except PermissionError:
        print("ERROR: capturing packets needs administrator/root rights.")
        return 1
    print(scorer.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
