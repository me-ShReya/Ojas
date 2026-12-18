"""Native desktop application launcher for Ojas — Machine Failure & Anomaly Prediction System."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from api.server import app

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    shutil.which("msedge") or "",
]


def find_free_port(preferred: int = 8520) -> int:
    """Return preferred port if free, otherwise allocate an available ephemeral port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return 8520


def find_edge_executable() -> str | None:
    """Locate Microsoft Edge for standalone Chromium app-window mode."""
    for candidate in EDGE_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def wait_for_backend(url: str, timeout_sec: float = 60.0) -> bool:
    """Block until /api/health returns HTTP 200 or timeout expires."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def launch_tkinter_fallback(url: str, server: uvicorn.Server) -> None:
    """Provide a lightweight Tkinter desktop controller if standalone Edge app mode isn't available."""
    import tkinter as tk

    webbrowser.open(url)
    root = tk.Tk()
    root.title("Ojas — Machine Failure & Anomaly Prediction System")
    root.geometry("430x180")
    root.configure(bg="#0d1424")
    root.resizable(False, False)

    tk.Label(
        root,
        text="OJAS · Machine Health Engine",
        fg="#eef4ff",
        bg="#0d1424",
        font=("Segoe UI", 13, "bold"),
    ).pack(pady=(18, 2))
    tk.Label(
        root,
        text="Machine Failure & Anomaly Prediction System",
        fg="#67e8f9",
        bg="#0d1424",
        font=("Segoe UI", 9),
    ).pack(pady=(0, 8))
    tk.Label(
        root,
        text=f"Local Workspace: {url}",
        fg="#22d3ee",
        bg="#0d1424",
        font=("Segoe UI", 9),
    ).pack(pady=(0, 14))

    btn_frame = tk.Frame(root, bg="#0d1424")
    btn_frame.pack()

    tk.Button(
        btn_frame,
        text="Open Dashboard",
        command=lambda: webbrowser.open(url),
        bg="#06b6d4",
        fg="#ffffff",
        relief="flat",
        padx=14,
        pady=6,
    ).pack(side="left", padx=6)

    def shutdown() -> None:
        server.should_exit = True
        root.destroy()

    tk.Button(
        btn_frame,
        text="Stop Application",
        command=shutdown,
        bg="#334155",
        fg="#ffffff",
        relief="flat",
        padx=14,
        pady=6,
    ).pack(side="left", padx=6)

    root.protocol("WM_DELETE_WINDOW", shutdown)
    root.mainloop()


def main() -> int:
    port = int(os.environ.get("OJAS_PORT", os.environ.get("AEGIS_PORT", find_free_port(8520))))
    url = f"http://127.0.0.1:{port}"
    headless = "--server-only" in sys.argv

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    print(f"[Ojas] Starting local ML engine & telemetry API at {url} ...")
    if not wait_for_backend(url, timeout_sec=90.0):
        print("[Ojas] Error: Backend failed to respond within timeout.", file=sys.stderr)
        server.should_exit = True
        return 1

    print(f"[Ojas] Backend ready at {url}")
    if headless:
        try:
            while srv_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
        return 0

    edge = find_edge_executable()
    if edge:
        profile_dir = Path(tempfile.gettempdir()) / "ojas_edge_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                edge,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--window-size=1440,920",
                "--no-first-run",
                "--no-default-browser-check",
            ]
        )
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        finally:
            server.should_exit = True
            srv_thread.join(timeout=3.0)
        return 0

    launch_tkinter_fallback(url, server)
    srv_thread.join(timeout=3.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
