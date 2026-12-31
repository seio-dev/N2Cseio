#!/usr/bin/env python3
"""Autonomous WSL2 Colab CLI GPU Orchestrator for novel2comic Stage 3 rendering.

Follows `colab-cli-gpu-orchestrator` rules:
- Pure Python stdlib (zero third-party dependencies in WSL2 Ubuntu system Python).
- Tiered GPU acquisition: A100 -> G4 (RTX PRO 6000) -> L4 -> T4 (--high-mem, 4-bit NF4).
- Zero interactive Drive OAuth: transfers storyboard, anchors, manifest, and panels
  directly via Jupyter Contents HTTP API (`colab upload` / `colab download` / `colab rm`).
- Live panel streaming with pure-stdlib PNG integrity validation & atomic commits.
- Background higher-tier GPU upgrade poller when on L4 (polls A100/G4) or T4
  (polls A100/G4/L4) with 4-step zero-collision handoff.
- Live session reuse on restart, WebSocket disconnect auto-recovery, Telegram alerts,
  and guaranteed `colab stop` cleanup on exit/signal.
"""

from __future__ import annotations

import argparse
import atexit
import fcntl
import json
import os
import queue
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

COLAB_BIN = str(Path.home() / ".local" / "bin" / "colab")
REMOTE_JOB_ROOT = "/content/novel2comic_job"
REMOTE_REPO_DIR = f"{REMOTE_JOB_ROOT}/repo"
REMOTE_WS_DIR = f"{REMOTE_JOB_ROOT}/ws"
REMOTE_SENTINEL = f"{REMOTE_JOB_ROOT}/STOP_AFTER_PANEL"
REMOTE_TOKEN_FILE = f"{REMOTE_JOB_ROOT}/.hf_token"
DEFAULT_REPO_URL = "https://github.com/seio-dev/N2Cseio.git"
TELEGRAM_CFG_PATH = Path("/mnt/c/Users/Seio/.gemini/config/telegram-notifier-config.json")

# Priority order: A100 -> G4 -> L4 -> T4 (--high-mem, 4-bit NF4 fallback)
TIER_MARKERS: dict[str, tuple[str, ...]] = {
    "A100": ("A100",),
    "G4": ("RTX PRO 6000", "Blackwell"),
    "L4": ("L4",),
    "T4": ("T4",),
}
FATAL_PATTERNS = (
    "insufficient",
    "compute unit",
    "invalid_grant",
    "unauthorized",
    "forbidden",
    "account suspended",
    "abuse",
    "enter the authorization code",
)
CONCURRENT_PATTERNS = (
    "toomanyassignmentserror",
    "412 precondition",
    "precondition failed",
    "too many active sessions",
    "too many sessions",
    "concurrent session",
)
TRANSIENT_503_PATTERNS = (
    "503 service unavailable",
    "service unavailable",
    "502 bad gateway",
    "504 gateway timeout",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def verify_png_bytes(path: Path) -> bool:
    """Pure-stdlib PNG integrity verification (magic header + IEND trailer + non-black size)."""
    if not path.exists():
        return False
    size = path.stat().st_size
    # A real 1024x1024 / 1280x768 rendered PNG is hundreds of KB; < 10 KB indicates solid black/NaN
    if size < 10_000:
        return False
    with open(path, "rb") as f:
        header = f.read(8)
        if header != b"\x89PNG\r\n\x1a\n":
            return False
        f.seek(max(0, size - 32))
        tail = f.read()
        return b"IEND" in tail


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_hf_token(repo_root: Path) -> str | None:
    """Read HF_TOKEN from env, repo .env, or HuggingFace cache (never printed)."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    dotenv = repo_root / ".env"
    if dotenv.exists():
        for raw_line in dotenv.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "HF_TOKEN":
                tok = v.strip().strip('"').strip("'")
                if tok:
                    return tok
    for candidate in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path("/mnt/c/Users/Seio/.cache/huggingface/token"),
    ):
        if candidate.exists():
            tok = candidate.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def send_telegram(text: str) -> None:
    """Best-effort Telegram status notification using existing user config if present."""
    if not TELEGRAM_CFG_PATH.exists():
        return
    try:
        cfg = json.loads(TELEGRAM_CFG_PATH.read_text(encoding="utf-8"))
        token = cfg.get("bot_token") or cfg.get("token")
        chat_id = cfg.get("chat_id")
        if not token or not chat_id:
            return
        payload = json.dumps({"chat_id": str(chat_id), "text": text}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass


def run_colab(
    args: list[str],
    timeout: int = 120,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_BIN, *args]
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def run_colab_exec(
    session: str,
    code: str,
    exec_timeout: int = 90,
    proc_timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Execute Python code in a Colab session via `--file` (compatible with colab-cli 0.8.1+)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        return run_colab(
            ["exec", "-s", session, "--timeout", str(exec_timeout), "--file", str(tmp_path)],
            timeout=proc_timeout,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def clean_colab_output(text: str) -> str:
    """Strip [colab] update banner lines so real error tails stay visible in logs."""
    lines = [
        ln
        for ln in text.splitlines()
        if not ln.startswith("[colab] A new version")
        and not ln.startswith("[colab] Run 'colab update'")
        and not ln.startswith("[colab] To silence this check")
    ]
    return "\n".join(lines).strip()


def device_matches_tier(device_name: str, tier: str) -> bool:
    upper = device_name.upper()
    return any(marker.upper() in upper for marker in TIER_MARKERS.get(tier, ()))


def is_fatal_error(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in FATAL_PATTERNS)


def is_concurrent_limit(text: str) -> bool:
    low = text.lower()
    if (
        any(p in low for p in TRANSIENT_503_PATTERNS)
        and "toomanyassignmentserror" not in low
        and "412" not in low
    ):
        return False
    return any(p in low for p in CONCURRENT_PATTERNS)


class Novel2ComicOrchestrator:
    def __init__(
        self,
        project: str,
        repo_root: Path,
        repo_url: str,
        allow_g4: bool = True,
        allow_t4: bool = True,
        max_minutes: int = 90,
        session_prefix: str = "n2c",
    ) -> None:
        self.project = project
        self.repo_root = repo_root
        self.repo_url = repo_url
        self.allow_g4 = allow_g4
        self.g4_disabled = not allow_g4
        self.allow_t4 = allow_t4
        self.max_minutes = max_minutes
        self.session_prefix = f"{session_prefix}-{project}"

        self.project_dir = repo_root / "workspace" / "projects" / project
        self.storyboard_path = self.project_dir / "storyboard.json"
        self.manifest_path = self.project_dir / "manifest.json"
        self.panels_dir = self.project_dir / "panels"
        self.anchors_dir = self.project_dir / "anchors"
        self.status_path = self.project_dir / "colab_render_status.json"
        self.panels_dir.mkdir(parents=True, exist_ok=True)

        self.storyboard = json.loads(self.storyboard_path.read_text(encoding="utf-8"))
        self.all_panel_ids: list[str] = [
            panel["panel_id"]
            for page in sorted(self.storyboard["pages"], key=lambda p: p["page_num"])
            for panel in page["panels"]
        ]
        self.hf_token = read_hf_token(repo_root)

        self.active_sessions: set[str] = set()
        self.sessions_lock = threading.Lock()
        self.manifest_lock = threading.Lock()
        self.handoff_lock = threading.Lock()

        self.all_done_event = threading.Event()
        self.stop_requested = threading.Event()
        self.migrated_to: tuple[str, str] | None = None  # (session, tier)

        self.dl_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        self.dl_thread: threading.Thread | None = None
        self.current_gpu: str = "NONE"
        self.current_session: str | None = None
        self.state_label: str = "initializing"
        self.last_error: str | None = None

    def register_session(self, session: str) -> None:
        with self.sessions_lock:
            self.active_sessions.add(session)

    def stop_session(self, session: str) -> None:
        log(f"Stopping Colab session: {session}")
        try:
            run_colab(["stop", "-s", session], timeout=60)
        except Exception as exc:
            log(f"Warning: colab stop failed for {session}: {exc}")
        finally:
            with self.sessions_lock:
                self.active_sessions.discard(session)

    def cleanup_all(self) -> None:
        with self.sessions_lock:
            sessions = list(self.active_sessions)
        for sess in sessions:
            self.stop_session(sess)

    def load_local_manifest(self) -> dict[str, Any]:
        with self.manifest_lock:
            if self.manifest_path.exists():
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return {"version": 1, "project_id": self.storyboard.get("project_id"), "panels": {}}

    def completed_panel_ids(self) -> set[str]:
        manifest = self.load_local_manifest()
        done: set[str] = set()
        for pid, rec in manifest.get("panels", {}).items():
            if rec.get("status") == "done":
                png = self.panels_dir / f"{pid}.png"
                if verify_png_bytes(png):
                    done.add(pid)
        return done

    def remaining_panel_ids(self) -> list[str]:
        done = self.completed_panel_ids()
        return [pid for pid in self.all_panel_ids if pid not in done]

    def write_status(self) -> None:
        done = self.completed_panel_ids()
        status = {
            "project": self.project,
            "state": self.state_label,
            "gpu_tier": self.current_gpu,
            "session": self.current_session,
            "done_count": len(done),
            "total_panels": len(self.all_panel_ids),
            "done_panels": sorted(done),
            "remaining_panels": [p for p in self.all_panel_ids if p not in done],
            "last_error": self.last_error,
            "updated_at": now_iso(),
        }
        atomic_write_json(self.status_path, status)

    def start_downloader(self) -> None:
        def _worker() -> None:
            while True:
                item = self.dl_queue.get()
                if item is None:
                    self.dl_queue.task_done()
                    break
                session, event = item
                pid = event["panel_id"]
                remote_path = event["remote_path"]
                content_hash = event["hash"]
                final_path = self.panels_dir / f"{pid}.png"
                tmp_path = self.panels_dir / f"{pid}.tmp.png"
                ok = False
                for attempt in range(1, 4):
                    try:
                        res = run_colab(
                            ["download", "-s", session, remote_path, str(tmp_path)],
                            timeout=180,
                        )
                        if res.returncode == 0 and verify_png_bytes(tmp_path):
                            os.replace(tmp_path, final_path)
                            ok = True
                            break
                        log(f"[DL] Attempt {attempt}/3 failed for {pid}: rc={res.returncode} {res.stderr.strip()}")
                    except Exception as exc:
                        log(f"[DL] Attempt {attempt}/3 exception for {pid}: {exc}")
                    time.sleep(2 * attempt)

                if ok:
                    with self.manifest_lock:
                        manifest = (
                            json.loads(self.manifest_path.read_text(encoding="utf-8"))
                            if self.manifest_path.exists()
                            else {"version": 1, "project_id": self.storyboard.get("project_id"), "panels": {}}
                        )
                        manifest["panels"][pid] = {
                            "status": "done",
                            "hash": content_hash,
                            "file": final_path.name,
                            "updated_at": now_iso(),
                        }
                        atomic_write_json(self.manifest_path, manifest)
                    log(f"[DL] Verified & saved {pid}.png ({final_path.stat().st_size:,} bytes)")
                    # Best-effort remote cleanup to keep VM disk lean
                    try:
                        run_colab(["rm", "-s", session, remote_path], timeout=30)
                    except Exception:
                        pass
                    self.write_status()
                else:
                    log(f"[DL] ERROR: Failed to download verified PNG for {pid}")
                    self.last_error = f"Download integrity failed for {pid}"
                    self.write_status()
                self.dl_queue.task_done()

        self.dl_thread = threading.Thread(target=_worker, name="panel-downloader", daemon=True)
        self.dl_thread.start()

    def probe_session(self, session: str) -> tuple[str | None, bool]:
        """Verify live session GPU tier (A100/G4/L4) and whether job dirs exist."""
        code = (
            "import os, subprocess; "
            "r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True); "
            "line = r.stdout.strip().splitlines()[0] if (r.returncode == 0 and r.stdout.strip()) else ''; "
            "parts = [x.strip() for x in line.split(',')]; "
            "name = parts[0] if len(parts) >= 2 else 'NONE'; "
            "vram = float(parts[1]) / 1024.0 if len(parts) >= 2 else 0.0; "
            f"os.makedirs('{REMOTE_WS_DIR}/projects/{self.project}/anchors', exist_ok=True); "
            f"os.makedirs('{REMOTE_WS_DIR}/projects/{self.project}/panels', exist_ok=True); "
            f"os.makedirs('{REMOTE_WS_DIR}/projects/{self.project}/pages', exist_ok=True); "
            f"unpacked = os.path.exists('{REMOTE_REPO_DIR}/src/stage3_render.py'); "
            "print(f'PROBE_OK|{name}|{vram:.1f}|{unpacked}')"
        )
        try:
            res = run_colab_exec(session, code, exec_timeout=150, proc_timeout=180)
        except Exception as exc:
            log(f"[PROBE] {session} failed: {exc}")
            return None, False
        if res.returncode != 0:
            log(f"[PROBE] {session} rc={res.returncode}: {res.stderr.strip()[:200]}")
            return None, False
        m = re.search(r"PROBE_OK\|([^|\n]+)\|([0-9.]+)\|(True|False)", res.stdout)
        if not m:
            log(f"[PROBE] Unexpected output on {session}: {res.stdout.strip()[:200]}")
            return None, False
        dev_name, vram_str, unpacked_str = m.group(1), m.group(2), m.group(3)
        for tier in ("A100", "G4", "L4", "T4"):
            if device_matches_tier(dev_name, tier):
                log(f"[PROBE] {session} verified: {tier} ({dev_name}, {vram_str} GB VRAM, repo={unpacked_str})")
                return tier, unpacked_str == "True"
        log(f"[PROBE] Rejecting unsupported GPU on {session}: {dev_name}")
        return None, False

    def check_active_assignments(self) -> int | None:
        """Fast 1-2s check of Colab account active assignments via `colab usage`."""
        try:
            res = run_colab(["usage"], timeout=20)
            if res.returncode != 0:
                return None
            m = re.search(r"Active assignments:\s*(\d+)", res.stdout)
            return int(m.group(1)) if m else None
        except Exception:
            return None

    def try_acquire_tier(self, tier: str, assign_retries: int = 0) -> str | None:
        """Attempt to acquire a single GPU tier with fast-fail streaming.

        For T4, always requests `--high-mem` (51 GB system RAM) so 4-bit NF4 quantization
        does not OOM host memory during model loading.
        Sets official `COLAB_CLI_ASSIGN_RETRIES` (default 0 -> ~31s on 503 instead of 3m15s)
        and streams output via `Popen` to immediately terminate on 412 / TooManyAssignmentsError.
        """
        if tier == "G4" and self.g4_disabled:
            return None
        if tier == "T4" and not self.allow_t4:
            return None
        sess = f"{self.session_prefix}-{tier.lower()}-{int(time.time())}"
        t0 = time.monotonic()
        cmd = [COLAB_BIN, "new", "--gpu", tier, "-s", sess]
        if tier == "T4":
            cmd.append("--high-mem")
        label = f"{tier} (--high-mem)" if tier == "T4" else tier
        log(f"[ACQUIRE] Requesting {label} session '{sess}' (assign_retries={assign_retries})...")

        env = os.environ.copy()
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(assign_retries)
        env["COLAB_CLI_RETRY_BACKOFF"] = "5"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        output_lines: list[str] = []
        early_abort: str | None = None
        assert proc.stdout is not None
        deadline = t0 + (90 + assign_retries * 90)
        try:
            for raw_line in proc.stdout:
                output_lines.append(raw_line)
                low = raw_line.lower()
                if (
                    "toomanyassignmentserror" in low
                    or "precondition failed" in low
                    or "too many active sessions" in low
                    or "412" in low
                ):
                    early_abort = "CONCURRENT_LIMIT"
                    proc.terminate()
                    break
                if time.monotonic() > deadline:
                    early_abort = "TIMEOUT"
                    proc.terminate()
                    break
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            log(f"[ACQUIRE] {tier} timed out after {time.monotonic() - t0:.1f}s.")
            return None

        elapsed = time.monotonic() - t0
        combined = clean_colab_output("".join(output_lines))
        tail_msg = combined[-240:].replace("\n", " | ") if combined else "(no output)"

        if early_abort == "CONCURRENT_LIMIT":
            log(f"[ACQUIRE] Concurrent assignment limit on {tier} ({elapsed:.1f}s): {tail_msg}")
            return "CONCURRENT_LIMIT"
        if early_abort == "TIMEOUT":
            log(f"[ACQUIRE] {tier} exceeded deadline ({elapsed:.1f}s): {tail_msg}")
            return None

        if proc.returncode != 0:
            if is_fatal_error(combined):
                if tier == "G4":
                    log(f"[ACQUIRE] G4 entitlement/fatal error ({elapsed:.1f}s); disabling G4: {tail_msg}")
                    self.g4_disabled = True
                    return None
                raise RuntimeError(f"Fatal Colab account error on {tier}: {tail_msg}")
            if is_concurrent_limit(combined):
                log(f"[ACQUIRE] Concurrent session limit on {tier} ({elapsed:.1f}s): {tail_msg}")
                return "CONCURRENT_LIMIT"
            log(f"[ACQUIRE] {tier} unavailable ({elapsed:.1f}s): {tail_msg}")
            return None

        self.register_session(sess)
        verified_tier, _ = self.probe_session(sess)
        if verified_tier != tier:
            log(f"[ACQUIRE] Hardware mismatch (wanted {tier}, got {verified_tier}); stopping {sess}")
            self.stop_session(sess)
            return None
        return sess

    def find_reusable_session(self) -> tuple[str, str] | None:
        """Inspect `colab sessions` for matching healthy sessions (preferring A100 > G4 > L4)."""
        try:
            res = run_colab(["sessions"], timeout=30)
        except Exception:
            return None
        if res.returncode != 0:
            return None
        candidates = sorted(set(re.findall(rf"\b({re.escape(self.session_prefix)}-[a-z0-9-]+)\b", res.stdout)))
        if not candidates:
            return None

        healthy: list[tuple[int, str, str]] = []
        tier_rank = {"A100": 0, "G4": 1, "L4": 2, "T4": 3}
        for sess in candidates:
            tier, _ = self.probe_session(sess)
            if tier:
                self.register_session(sess)
                healthy.append((tier_rank[tier], sess, tier))
            else:
                self.stop_session(sess)
        if not healthy:
            return None
        healthy.sort()
        _, best_sess, best_tier = healthy[0]
        for _, surplus, _ in healthy[1:]:
            self.stop_session(surplus)
        # Terminate any orphaned remote stage3_render process
        run_colab_exec(
            best_sess,
            "import os; os.system('pkill -f stage3_render || true')\n",
            exec_timeout=30,
            proc_timeout=45,
        )
        log(f"[REUSE] Resuming healthy existing {best_tier} session: {best_sess}")
        return best_sess, best_tier

    def acquire_gpu(self) -> tuple[str, str]:
        reused = self.find_reusable_session()
        if reused:
            return reused

        round_num = 0
        while not self.stop_requested.is_set():
            round_num += 1
            tiers = ["A100"]
            if not self.g4_disabled:
                tiers.append("G4")
            tiers.append("L4")
            if self.allow_t4:
                tiers.append("T4")
            active = self.check_active_assignments()
            log(f"[ACQUIRE] Round {round_num} (order: {' -> '.join(tiers)}, active_assignments={active})...")
            hit_concurrent = False
            for tier in tiers:
                sess = self.try_acquire_tier(tier, assign_retries=0)
                if sess == "CONCURRENT_LIMIT":
                    hit_concurrent = True
                    log(f"[ACQUIRE] Short-circuiting round {round_num} due to CONCURRENT_LIMIT.")
                    break
                if sess:
                    return sess, tier
                time.sleep(3)
            if hit_concurrent:
                backoff = random.randint(120, 180)
                log(f"[ACQUIRE] Concurrent limit hit; backing off {backoff}s before next round...")
            else:
                backoff = 45 + random.randint(-15, 15)
                log(f"[ACQUIRE] No {'/'.join(tiers)} available in round {round_num}; sleeping {backoff}s...")
            time.sleep(backoff)
        raise RuntimeError("Stop requested before GPU acquired.")

    def prepare_session(self, session: str) -> None:
        """Upload inputs + sync repo + install Colab deps (streaming output, uv-first)."""
        remote_proj = f"{REMOTE_WS_DIR}/projects/{self.project}"
        log(f"[SETUP] Syncing repo & installing dependencies on {session}...")
        setup_code = f"""
import os, shutil, subprocess, sys
def _run_stream(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout:
        print(ln, end='', flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed (rc={{rc}}): {{cmd}}')

os.makedirs({remote_proj!r} + '/anchors', exist_ok=True)
os.makedirs({remote_proj!r} + '/panels', exist_ok=True)
os.makedirs({remote_proj!r} + '/pages', exist_ok=True)
repo = {REMOTE_REPO_DIR!r}
print('[setup] syncing git repo...', flush=True)
if os.path.exists(os.path.join(repo, '.git')):
    _run_stream(['git', '-C', repo, 'pull', '--ff-only'])
else:
    _run_stream(['git', 'clone', '--depth', '1', {self.repo_url!r}, repo])
req = os.path.join(repo, 'requirements-colab.txt')
uv_bin = shutil.which('uv')
if uv_bin:
    print('[setup] installing deps via uv pip...', flush=True)
    cmd = [uv_bin, 'pip', 'install', '--system', '-r', req]
else:
    print('[setup] installing deps via pip...', flush=True)
    cmd = [sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--upgrade-strategy', 'only-if-needed', '-r', req]
_run_stream(cmd)
print('SETUP_DONE', flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(setup_code)
            tmp_script = Path(tf.name)
        saw_done = False
        tail_lines: list[str] = []
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(
                [COLAB_BIN, "exec", "-s", session, "--timeout", "0", "--file", str(tmp_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line:
                    tail_lines.append(line)
                    tail_lines = tail_lines[-20:]
                    if line == "SETUP_DONE":
                        saw_done = True
                    log(f"[SETUP:{session}] {line}")
                if time.monotonic() - t0 > 600:
                    proc.terminate()
                    raise RuntimeError(f"Setup exceeded 600s deadline on {session}")
            rc = proc.wait(timeout=30)
            if rc != 0 or not saw_done:
                raise RuntimeError(f"Setup failed on {session} (rc={rc}): {' | '.join(tail_lines[-5:])}")
        finally:
            tmp_script.unlink(missing_ok=True)

        # Upload storyboard.json, current manifest.json (if present), and all required anchor images
        uploads: list[tuple[Path, str]] = [
            (self.storyboard_path, f"{remote_proj}/storyboard.json"),
        ]
        if self.manifest_path.exists():
            uploads.append((self.manifest_path, f"{remote_proj}/manifest.json"))

        anchor_rels: set[str] = set()
        for char in self.storyboard.get("characters", {}).values():
            anchor_rels.add(char["anchor_image"])
            for rel in char.get("anchor_overrides", {}).values():
                anchor_rels.add(rel)
        for rel in sorted(anchor_rels):
            local_img = self.project_dir / rel
            if not local_img.exists():
                raise FileNotFoundError(f"Missing local anchor image: {local_img}")
            uploads.append((local_img, f"{remote_proj}/{rel}"))

        for local_src, remote_dst in uploads:
            up = run_colab(["upload", "-s", session, str(local_src), remote_dst], timeout=120)
            if up.returncode != 0:
                raise RuntimeError(f"Upload failed {local_src.name} -> {remote_dst}: {up.stderr.strip()}")

        # Upload HF_TOKEN securely via temp file (never echoed to stdout)
        if self.hf_token:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
                tf.write(self.hf_token)
                tmp_tok = Path(tf.name)
            try:
                up = run_colab(["upload", "-s", session, str(tmp_tok), REMOTE_TOKEN_FILE], timeout=60)
                if up.returncode != 0:
                    raise RuntimeError(f"Failed uploading HF token file to {session}")
            finally:
                tmp_tok.unlink(missing_ok=True)
        log(f"[SETUP] Ready on {session} ({len(uploads)} files uploaded, hf_token={'set' if self.hf_token else 'unset'}).")

    def upload_manifest(self, session: str) -> None:
        if not self.manifest_path.exists():
            return
        remote_manifest = f"{REMOTE_WS_DIR}/projects/{self.project}/manifest.json"
        with self.manifest_lock:
            run_colab(["upload", "-s", session, str(self.manifest_path), remote_manifest], timeout=60)

    def signal_graceful_stop(self, session: str) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write("stop\n")
            tmp_path = Path(tf.name)
        try:
            run_colab(["upload", "-s", session, str(tmp_path), REMOTE_SENTINEL], timeout=60)
        finally:
            tmp_path.unlink(missing_ok=True)

    def launch_remote_worker(self, session: str, order: str) -> tuple[subprocess.Popen[str], Path]:
        remote_code = f"""
import os, subprocess, sys
tok_file = {REMOTE_TOKEN_FILE!r}
env = os.environ.copy()
if os.path.exists(tok_file):
    env['HF_TOKEN'] = open(tok_file, encoding='utf-8').read().strip()
env['PYTHONUNBUFFERED'] = '1'
cmd = [
    sys.executable, '-u', '-m', 'src.stage3_render',
    '--project', {self.project!r},
    '--workspace', {REMOTE_WS_DIR!r},
    '--max-minutes', {str(self.max_minutes)!r},
    '--order', {order!r},
    '--stop-sentinel', {REMOTE_SENTINEL!r},
    '--emit-events',
]
try:
    proc = subprocess.Popen(
        cmd,
        cwd={REMOTE_REPO_DIR!r},
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
finally:
    if os.path.exists(tok_file):
        try:
            os.remove(tok_file)
        except OSError:
            pass
if rc != 0:
    raise RuntimeError(f'stage3_render exited with code {{rc}}')
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(remote_code)
            tmp_script = Path(tf.name)
        proc = subprocess.Popen(
            [COLAB_BIN, "exec", "-s", session, "--timeout", "0", "--file", str(tmp_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        return proc, tmp_script

    def start_upgrade_poller(
        self,
        current_session: str,
        current_tier: str,
        stop_poller: threading.Event,
    ) -> threading.Thread:
        def _poller() -> None:
            if stop_poller.wait(30):
                return
            attempt = 0
            while not stop_poller.is_set() and not self.all_done_event.is_set():
                attempt += 1
                tiers = ["A100"]
                if not self.g4_disabled:
                    tiers.append("G4")
                if current_tier == "T4":
                    tiers.append("L4")
                log(f"[BG-UPGRADE] Attempt #{attempt} (on {current_tier}) polling {' -> '.join(tiers)}...")
                hit_concurrent = False
                for tier in tiers:
                    if stop_poller.is_set() or self.all_done_event.is_set():
                        return
                    new_sess = self.try_acquire_tier(tier)
                    if new_sess == "CONCURRENT_LIMIT":
                        hit_concurrent = True
                        break
                    if not new_sess:
                        time.sleep(3)
                        continue

                    if self.all_done_event.is_set() or not self.remaining_panel_ids():
                        log(f"[BG-UPGRADE] Work already done; releasing newly acquired {tier} ({new_sess})")
                        self.stop_session(new_sess)
                        return

                    with self.handoff_lock:
                        if self.migrated_to is not None or self.all_done_event.is_set():
                            self.stop_session(new_sess)
                            return
                        log(f"[HANDOFF] Acquired {tier} ({new_sess})! Initiating 4-step live migration from {current_tier} ({current_session})...")
                        send_telegram(f"novel2comic ({self.project}): Upgrading {current_tier} -> {tier} ({new_sess})")
                        # Step 1: Signal current session graceful stop
                        self.signal_graceful_stop(current_session)
                        # Step 2: Prepare upgraded tier in parallel while current finishes its in-flight panel
                        try:
                            self.prepare_session(new_sess)
                            self.migrated_to = (new_sess, tier)
                            return
                        except Exception as exc:
                            log(f"[HANDOFF] Failed preparing {tier} ({new_sess}): {exc}")
                            self.stop_session(new_sess)
                            return

                wait_s = random.randint(300, 480) if hit_concurrent else (120 + random.randint(-25, 25))
                if stop_poller.wait(wait_s):
                    return

        t = threading.Thread(target=_poller, name="bg-upgrade-poller", daemon=True)
        t.start()
        return t

    def stream_worker(self, session: str, order: str) -> int:
        proc, tmp_script = self.launch_remote_worker(session, order=order)
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line.startswith("@@PANEL_DONE@@ "):
                    payload = json.loads(line[len("@@PANEL_DONE@@ ") :])
                    self.dl_queue.put((session, payload))
                elif line:
                    log(f"[VM:{session}] {line}")
            return proc.wait()
        finally:
            tmp_script.unlink(missing_ok=True)

    def run(self) -> None:
        self.start_downloader()
        self.state_label = "starting"
        self.write_status()
        order_label = "A100->G4->L4->T4(NF4)" if self.allow_t4 else "A100->G4->L4"
        send_telegram(
            f"novel2comic ({self.project}): Starting Colab CLI Stage 3 "
            f"({len(self.remaining_panel_ids())}/{len(self.all_panel_ids)} panels remaining, {order_label})"
        )

        try:
            next_session: tuple[str, str] | None = None
            next_order = "forward"
            zero_progress_streak = 0

            while not self.stop_requested.is_set():
                rem = self.remaining_panel_ids()
                if not rem:
                    log("All panels are already verified locally!")
                    break
                before_done_count = len(self.completed_panel_ids())

                if next_session is not None:
                    session, tier = next_session
                    next_session = None
                    # Step 4 of handoff: push final manifest containing L4's final panel
                    self.upload_manifest(session)
                else:
                    self.state_label = "acquiring_gpu"
                    self.write_status()
                    session, tier = self.acquire_gpu()
                    try:
                        self.prepare_session(session)
                    except Exception as exc:
                        log(f"[RECOVER] Setup failed on {session}: {exc}; stopping and retrying...")
                        self.last_error = str(exc)
                        self.write_status()
                        self.stop_session(session)
                        time.sleep(15)
                        continue
                    next_order = "forward"

                self.current_session = session
                self.current_gpu = tier
                self.state_label = f"rendering_{tier.lower()}"
                self.write_status()
                log(f"[RUN] Rendering on {tier} ({session}) order={next_order}, remaining={len(rem)}")
                send_telegram(f"novel2comic ({self.project}): Acquired {tier} ({session}), rendering {len(rem)} panels")

                stop_poller = threading.Event()
                poller_thread: threading.Thread | None = None
                if tier in ("L4", "T4"):
                    poller_thread = self.start_upgrade_poller(session, tier, stop_poller)

                rc = self.stream_worker(session, order=next_order)
                stop_poller.set()
                self.dl_queue.join()

                # Check if live handoff to A100/G4 happened
                with self.handoff_lock:
                    target = self.migrated_to
                    self.migrated_to = None

                if target is not None:
                    # Step 3: drain complete -> immediately stop L4
                    self.stop_session(session)
                    next_session = target
                    next_order = "reverse"
                    continue

                if not self.remaining_panel_ids():
                    self.all_done_event.set()
                    self.stop_session(session)
                    break

                # Disconnect or partial failure -> stop session and re-enter acquisition loop
                after_done_count = len(self.completed_panel_ids())
                if after_done_count > before_done_count:
                    zero_progress_streak = 0
                else:
                    zero_progress_streak += 1
                log(
                    f"[RECOVER] Session {session} ended (rc={rc}) with {len(self.remaining_panel_ids())} "
                    f"panels left (progress={after_done_count - before_done_count}, zero_streak={zero_progress_streak})..."
                )
                self.stop_session(session)
                if poller_thread is not None:
                    poller_thread.join(timeout=5)
                if zero_progress_streak >= 3:
                    raise RuntimeError(
                        f"Circuit breaker tripped: {zero_progress_streak} consecutive GPU sessions made 0 panel progress. Stopping to prevent compute-unit waste."
                    )
                time.sleep(15)

            self.all_done_event.set()
            self.state_label = "done" if not self.remaining_panel_ids() else "incomplete"
            self.current_session = None
            self.current_gpu = "NONE"
            self.write_status()
            done_n = len(self.completed_panel_ids())
            total_n = len(self.all_panel_ids)
            log(f"[COMPLETE] Verified panels: {done_n}/{total_n}")
            send_telegram(f"novel2comic ({self.project}): Finished Stage 3 ({done_n}/{total_n} panels verified)")

        except Exception as exc:
            self.state_label = "error"
            self.last_error = str(exc)
            self.write_status()
            log(f"[FATAL] {exc}")
            send_telegram(f"novel2comic ({self.project}) FATAL: {str(exc)[:250]}")
            raise
        finally:
            self.all_done_event.set()
            self.dl_queue.put(None)
            if self.dl_thread is not None:
                self.dl_thread.join(timeout=30)
            self.cleanup_all()
            self.current_session = None
            self.current_gpu = "NONE"
            self.write_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="WSL2 Colab CLI GPU Orchestrator for novel2comic")
    parser.add_argument("--project", required=True, help="Project folder name, e.g. leeway_ep01")
    parser.add_argument(
        "--repo-root",
        default="/mnt/f/202611_antigravity_Test/novel2comic",
        help="WSL path to local novel2comic repo",
    )
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git remote URL for Colab clone/pull")
    parser.add_argument("--no-g4", action="store_true", help="Disable G4 RTX PRO 6000 tier")
    parser.add_argument("--no-t4", action="store_true", help="Disable T4 --high-mem 4-bit NF4 fallback tier")
    parser.add_argument("--max-minutes", type=int, default=90, help="Per-session safety timeout in minutes")
    args = parser.parse_args()

    repo_root = Path(args.repo_root)
    lock_path = repo_root / "workspace" / "projects" / args.project / ".colab_orchestrator.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Another orchestrator instance is already running for {args.project}. Exiting.", file=sys.stderr)
        sys.exit(1)
    lock_file.write(f"{os.getpid()}\n")
    lock_file.flush()

    orch = Novel2ComicOrchestrator(
        project=args.project,
        repo_root=repo_root,
        repo_url=args.repo_url,
        allow_g4=not args.no_g4,
        allow_t4=not args.no_t4,
        max_minutes=args.max_minutes,
    )

    def _handle_signal(signum: int, _frame: Any) -> None:
        log(f"Received signal {signum}; cleaning up active Colab sessions...")
        orch.stop_requested.set()
        orch.cleanup_all()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    atexit.register(orch.cleanup_all)

    orch.run()


if __name__ == "__main__":
    main()
