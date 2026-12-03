#!/usr/bin/env python3
"""Nebula-OCR Live Training & Benchmark Control Room server.

Zero external dependencies (Python stdlib only). Serves live training telemetry,
GPU/CPU hardware stats, real-time OCR prediction diffs, and benchmark leaderboards.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DASH_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NEBULA_OCR_ROOT", str(DASH_DIR.parent)))
BENCH_FILE = DASH_DIR / "benchmarks.json"
MODELS_DIR = ROOT / "models"
LOG_DIR = ROOT / "experiments" / "logs"
TERMINALS_DIR = Path(
    os.environ.get(
        "NEBULA_TERMINALS_DIR",
        str(Path.home() / ".cursor" / "projects" / "home-ubuntu-nebula-ocr" / "terminals"),
    )
)

STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s*\|\s*w=\s*(\d+)\s+bs=\s*(\d+)\s*\|\s*"
    r"loss=\s*([0-9.]+)\s*\(ema=\s*([0-9.]+)\)\s*\|\s*lr=([0-9.eE+-]+)\s*\|\s*"
    r"([0-9.]+)\s*steps/s\s*\|\s*([0-9.]+)s"
)
PHASE5_STEP_RE = re.compile(
    r"step=\s*(\d+)/(\d+)\s+loss=\s*([0-9.]+)\s+lr=([0-9.eE+-]+)\s+elapsed=([0-9.]+)s"
)
PHASE5_VAL_RE = re.compile(
    r"\[VAL step=(\d+)\]\s*CER=([0-9.]+)%\s*\|\s*Exact=([0-9.]+)%"
)
EVAL_BOTH_RE = re.compile(
    r"\[EVAL step=(\d+)\]\s*(?:REAL_CER|REAL_VAL_CER)=([0-9.]+)%\s*\(exact=([0-9.]+)%\)\s*\|\s*"
    r"(?:SYNTH_CER|LATINEXT_VAL_CER)=([0-9.]+)%\s*\(exact=([0-9.]+)%\)"
)
EVAL_SYNTH_RE = re.compile(
    r"\[EVAL step=(\d+)\]\s*SYNTH_CER=([0-9.]+)%\s*\(exact=([0-9.]+)%\)"
)
EXPORT_RE = re.compile(r"\[EXPORT\]\s*New best\s*\((?:score|comb)=([0-9.]+)%\).*?(?:Saved\s+|->\s*)(\S+)")
DONE_RE = re.compile(r"(?:\[(?:nebula-train|nebula-v1\.3|nebula-v1\.4|nebula-v1\.5-seqkd|v2\.3-chart|nebula-layout-1c)\]\s*DONE in\s*([0-9.]+)s\s*\|\s*(?:best_combined_CER|best_score|best_comb)=([0-9.]+)%|\[DONE\]\s*(.+))")
INIT_RE = re.compile(r"(?:Initialized\s+(.+?)\s+on\s+CUDA|\[(?:nebula-v1\.3|nebula-v1\.4|nebula-v1\.5-seqkd|v2\.3-chart|nebula-layout-1c)\]\s*(?:Model|Student)\s+(.+)|\[(Nebula\S+)\]\s*(params=.+))")

GPU_HISTORY: deque[dict] = deque(maxlen=90)
GPU_LOCK = threading.Lock()
_PREV_CPU = [0, 0]


def sample_gpu_and_sys() -> dict:
    gpu = {
        "name": "NVIDIA L4",
        "util_gpu": 0.0,
        "util_mem": 0.0,
        "mem_used_mib": 0.0,
        "mem_total_mib": 23034.0,
        "power_w": 0.0,
        "power_limit_w": 72.0,
        "temp_c": 0.0,
        "clock_sm_mhz": 0.0,
        "available": False,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,"
                "power.draw,power.limit,temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 9:
            gpu = {
                "name": parts[0],
                "util_gpu": float(parts[1]),
                "util_mem": float(parts[2]),
                "mem_used_mib": float(parts[3]),
                "mem_total_mib": float(parts[4]),
                "power_w": float(parts[5]),
                "power_limit_w": float(parts[6]),
                "temp_c": float(parts[7]),
                "clock_sm_mhz": float(parts[8]),
                "available": True,
            }
    except Exception:
        pass

    cpu_pct = 0.0
    try:
        with open("/proc/stat") as f:
            vals = [int(x) for x in f.readline().split()[1:8]]
        idle = vals[3] + vals[4]
        total = sum(vals)
        d_total = total - _PREV_CPU[0]
        d_idle = idle - _PREV_CPU[1]
        if d_total > 0 and _PREV_CPU[0] > 0:
            cpu_pct = round(100.0 * (1.0 - d_idle / d_total), 1)
        _PREV_CPU[0], _PREV_CPU[1] = total, idle
    except Exception:
        pass

    ram_used_gb, ram_total_gb = 0.0, 0.0
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
        ram_total_gb = round(mem.get("MemTotal", 0) / (1024 * 1024), 1)
        ram_avail_gb = mem.get("MemAvailable", 0) / (1024 * 1024)
        ram_used_gb = round(ram_total_gb - ram_avail_gb, 1)
    except Exception:
        pass

    return {
        "ts": time.time(),
        "gpu": gpu,
        "cpu_pct": cpu_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
    }


def gpu_poller() -> None:
    while True:
        snap = sample_gpu_and_sys()
        with GPU_LOCK:
            GPU_HISTORY.append(snap)
        time.sleep(1.5)


VERSION_MAP = {
    "nebula-nano-v2-rust": "v0.2 · exp3a",
    "nebula-nano-v3-rust-real": "v0.3 · exp3b",
    "nebula-nano-v4-rust-111k": "v0.4 · exp3c",
    "exp4_nebula_sota_v1": "v1.0-SOTA · exp4",
    "nebula-sota-v1": "v1.0-SOTA · exp4",
    "exp5_nebula_turbo_v1_1": "v1.1-Turbo · exp5",
    "exp5_nebula_hyperturbo_1c": "v1.1-HyperTurbo-1C · exp5",
    "nebula-turbo-v1.1": "v1.1-Turbo · exp5",
    "nebula-hyperturbo-1c": "v1.1-HyperTurbo-1C · exp5",
    "exp6_chart_math_v2": "v2.0-ChartMath · exp6",
    "nebula-chartmath-v2": "v2.0-ChartMath · exp6",
    "exp7_math_v2_1": "v2.1-Math · exp7",
    "nebula-math-v2.1": "v2.1-Math · exp7",
    "exp8_hyperturbo_v1_2": "v1.2-HyperTurbo-1C · exp8",
    "nebula-hyperturbo-1c-v1.2": "v1.2-HyperTurbo-1C · exp8",
    "exp9_chart_v2_2": "v2.2-Chart · exp9",
    "nebula-chart-v2.2": "v2.2-Chart · exp9",
    "nebula-hyperturbo-1c-v1.3": "v1.3-LatinExt · exp10",
    "nebula-chart-v2.3": "v2.3-Chart · exp11",
    "nebula-layout-1c": "NebulaLayout-1C v1 · exp12",
    "nebula-layout-1c-v2": "NebulaLayout-1C v2 · exp12b",
    "nebula-hyperturbo-1c-v1.4": "v1.4-Distill-SOTA · exp13",
    "nebula-hyperturbo-1c-v1.5": "v1.5-SeqKD-SOTA · exp14",
    "nebula-layout-1c-v3": "NebulaLayout-1C v3-FlashSOTA · exp15",
}


def infer_version(label: str) -> str:
    if label in VERSION_MAP:
        return VERSION_MAP[label]
    m = re.search(r"(v\d+(?:\.\d+)?)", label)
    return m.group(1) if m else "dev"


def parse_log_file(path: Path, run_id: str, label: str) -> dict:
    try:
        text = path.read_text(errors="replace")
    except Exception:
        text = ""

    lines = text.splitlines()
    steps = []
    evals = []
    samples = []
    exports = []
    model_desc = ""
    status = "idle"
    done_cer = None
    done_sec = None
    last_gt = None

    for line in lines:
        m_init = INIT_RE.search(line)
        if m_init:
            if m_init.lastindex and m_init.lastindex >= 4 and m_init.group(3):
                model_desc = f"{m_init.group(3)} ({m_init.group(4)})".strip()
            else:
                model_desc = (m_init.group(1) or m_init.group(2) or "").strip()

        m_step = STEP_RE.search(line)
        if m_step:
            steps.append(
                {
                    "step": int(m_step.group(1)),
                    "total_steps": int(m_step.group(2)),
                    "w": int(m_step.group(3)),
                    "bs": int(m_step.group(4)),
                    "loss": float(m_step.group(5)),
                    "ema": float(m_step.group(6)),
                    "lr": float(m_step.group(7)),
                    "sps": float(m_step.group(8)),
                    "elapsed_s": float(m_step.group(9)),
                }
            )
            continue

        m_p5 = PHASE5_STEP_RE.search(line)
        if m_p5:
            st, tot = int(m_p5.group(1)), int(m_p5.group(2))
            ls, lr_v, el = float(m_p5.group(3)), float(m_p5.group(4)), float(m_p5.group(5))
            steps.append(
                {
                    "step": st,
                    "total_steps": tot,
                    "w": 384,
                    "bs": 96,
                    "loss": ls,
                    "ema": ls,
                    "lr": lr_v,
                    "sps": round(st / max(1e-3, el), 2),
                    "elapsed_s": el,
                }
            )
            continue

        m_p5v = PHASE5_VAL_RE.search(line)
        if m_p5v:
            evals.append(
                {
                    "step": int(m_p5v.group(1)),
                    "real_cer": float(m_p5v.group(2)),
                    "real_exact": float(m_p5v.group(3)),
                    "synth_cer": float(m_p5v.group(2)),
                    "synth_exact": float(m_p5v.group(3)),
                }
            )
            continue

        m_eb = EVAL_BOTH_RE.search(line)
        if m_eb:
            evals.append(
                {
                    "step": int(m_eb.group(1)),
                    "real_cer": float(m_eb.group(2)),
                    "real_exact": float(m_eb.group(3)),
                    "synth_cer": float(m_eb.group(4)),
                    "synth_exact": float(m_eb.group(5)),
                }
            )
            samples = []  # keep freshest eval's examples
            continue

        m_es = EVAL_SYNTH_RE.search(line)
        if m_es:
            evals.append(
                {
                    "step": int(m_es.group(1)),
                    "real_cer": None,
                    "real_exact": None,
                    "synth_cer": float(m_es.group(2)),
                    "synth_exact": float(m_es.group(3)),
                }
            )
            samples = []
            continue

        if "    GT  : " in line:
            last_gt = line.split("    GT  : ", 1)[1]
        if "GT  : " in line:
            last_gt = line.split("GT  : ", 1)[1]
        elif "PRED: " in line and last_gt is not None:
            pred = line.split("PRED: ", 1)[1]
            samples.append({"gt": last_gt, "pred": pred, "exact": last_gt == pred})
            last_gt = None

        m_exp = EXPORT_RE.search(line)
        if m_exp:
            exports.append({"score": float(m_exp.group(1)), "path": m_exp.group(2)})

        m_done = DONE_RE.search(line)
        if m_done:
            if m_done.group(1) and m_done.group(2):
                done_sec = float(m_done.group(1))
                done_cer = float(m_done.group(2))
            else:
                done_cer = 0.0
                done_sec = steps[-1]["elapsed_s"] if steps else 0.0

    mtime = path.stat().st_mtime if path.exists() else 0.0
    age = time.time() - mtime
    active_tmux = _get_active_tmux_sessions()
    is_tmux_live = (label in active_tmux) or (run_id.split(":", 1)[-1] in active_tmux)
    if done_cer is not None or "exit_code: 0" in text[-400:]:
        status = "completed"
    elif "exit_code:" in text[-400:] and "exit_code: 0" not in text[-400:]:
        status = "failed"
    elif is_tmux_live or ((steps or "Pre-rendering" in text or "Loaded ChartX" in text or "Loaded PP-DocLayoutV3" in text or "SynthTablesV1" in text or "NebulaWorld" in text) and age < 120):
        status = "running"
    elif steps:
        status = "paused"

    cur = steps[-1] if steps else None
    eta_s = None
    if cur and status == "running" and cur["sps"] > 0:
        eta_s = max(0.0, (cur["total_steps"] - cur["step"]) / cur["sps"])

    tail = [
        ln
        for ln in lines[-60:]
        if not ln.startswith("pid:") and not ln.startswith("running_for_ms:")
    ]

    return {
        "id": run_id,
        "version": infer_version(label),
        "label": label,
        "path": str(path),
        "mtime": mtime,
        "status": status,
        "model_desc": model_desc or "NebulaRecNano v2 (0.72M params, 2.73 MB FP32)",
        "current": cur,
        "eta_s": eta_s,
        "done_cer": done_cer,
        "done_sec": done_sec,
        "best_export": exports[-1] if exports else None,
        "steps": steps,
        "evals": evals,
        "samples": samples,
        "log_tail": tail[-40:],
    }


def _get_active_tmux_sessions() -> set[str]:
    try:
        out = subprocess.check_output(["tmux", "list-sessions", "-F", "#{session_name}"], text=True, timeout=1.0, stderr=subprocess.DEVNULL)
        return {ln.strip() for ln in out.splitlines() if ln.strip()}
    except Exception:
        return set()


def discover_runs() -> list[dict]:
    candidates: list[tuple[float, str, str, Path]] = []
    skip_stems = {"dashboard", "phase5_data"}

    if LOG_DIR.exists():
        for p in LOG_DIR.glob("*.log"):
            if p.stem in skip_stems:
                continue
            candidates.append((p.stat().st_mtime, f"log:{p.stem}", p.stem, p))

    if MODELS_DIR.exists():
        for p in MODELS_DIR.glob("*/train.log"):
            candidates.append((p.stat().st_mtime, f"model:{p.parent.name}", p.parent.name, p))

    if TERMINALS_DIR.exists():
        for p in TERMINALS_DIR.glob("*.txt"):
            try:
                head = p.read_text(errors="replace")[:2000]
            except Exception:
                continue
            if "nebula-train train" in head or "[nebula-train] Initialized" in head:
                m_out = re.search(r"--out-dir\s+\S+/([^\s/]+)", head)
                lbl = m_out.group(1) if m_out else f"run-{p.stem}"
                candidates.append((p.stat().st_mtime, f"term:{p.stem}", lbl, p))

    # Sort newest first and deduplicate by resolved path + label
    candidates.sort(key=lambda x: x[0], reverse=True)
    seen_paths: set[str] = set()
    seen_labels: set[str] = set()
    runs = []
    for _, rid, lbl, p in candidates:
        try:
            rpath = str(p.resolve())
        except Exception:
            rpath = str(p)
        if rpath in seen_paths or lbl in seen_labels:
            continue
        seen_paths.add(rpath)
        seen_labels.add(lbl)
        parsed = parse_log_file(p, rid, lbl)
        if parsed["status"] == "running" or parsed["steps"] or parsed["evals"]:
            runs.append(parsed)
    # Always put actively running jobs at the very top
    runs.sort(key=lambda r: (0 if r["status"] == "running" else 1, -r["mtime"]))
    return runs


def load_benchmarks() -> list[dict]:
    try:
        return json.loads(BENCH_FILE.read_text())
    except Exception:
        return []


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, obj: object, code: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (DASH_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            req_id = qs.get("run", [None])[0]
            runs = discover_runs()
            active = None
            if req_id:
                active = next((r for r in runs if r["id"] == req_id), None)
            if active is None and runs:
                active = next((r for r in runs if r["status"] == "running"), runs[0])

            with GPU_LOCK:
                gpu_hist = list(GPU_HISTORY)
            latest_sys = gpu_hist[-1] if gpu_hist else sample_gpu_and_sys()

            self._send_json(
                {
                    "server_ts": time.time(),
                    "sys": latest_sys,
                    "gpu_history": [
                        {
                            "ts": h["ts"],
                            "util": h["gpu"]["util_gpu"],
                            "vram_pct": round(
                                100.0
                                * h["gpu"]["mem_used_mib"]
                                / max(1.0, h["gpu"]["mem_total_mib"]),
                                1,
                            ),
                            "power": h["gpu"]["power_w"],
                        }
                        for h in gpu_hist
                    ],
                    "runs": [
                        {
                            "id": r["id"],
                            "version": r["version"],
                            "label": r["label"],
                            "status": r["status"],
                            "step": r["current"]["step"] if r["current"] else 0,
                            "total_steps": r["current"]["total_steps"] if r["current"] else 0,
                            "best_cer": r["best_export"]["score"] if r["best_export"] else r["done_cer"],
                        }
                        for r in runs
                    ],
                    "active_run": active,
                    "benchmarks": load_benchmarks(),
                }
            )
            return

        self.send_response(404)
        self.end_headers()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Nebula-OCR Live Control Room")
    parser.add_argument("--host", default=os.environ.get("NEBULA_DASH_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("NEBULA_DASH_PORT", "8080")))
    args = parser.parse_args()
    t = threading.Thread(target=gpu_poller, daemon=True)
    t.start()
    time.sleep(0.2)
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[nebula-dashboard] Live Control Room running at http://{args.host}:{args.port} (http://localhost:{args.port})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
