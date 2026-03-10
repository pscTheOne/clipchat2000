#!/usr/bin/env python3
"""
ClipChat2000 — Pi Video Playback Service (persistent mpv IPC).

HTTP server that receives play commands and drives a persistent mpv instance
via JSON IPC socket on HDMI output.

Start mpv first:
    mpv --idle --fullscreen --force-window=immediate --no-osc \
        --drm-device=/dev/dri/card1 --audio-device=alsa/hdmi:CARD=vc4hdmi0,DEV=0 \
        --input-ipc-server=/tmp/clipchat2000-mpv.sock

Then run this service:
    python player.py [--port 5000]
"""

import json
import logging
import os
import socket
import tempfile
import threading
import time

from flask import Flask, request, jsonify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pi-player")

app = Flask(__name__)

VIDEO_BASE = os.getenv("VIDEO_BASE", "/home/twistedtv/videos")
MPV_SOCKET = os.getenv("MPV_SOCKET", "/tmp/clipchat2000-mpv.sock")

_SUB_FILE = None


def make_sub_file(
    start: float, end: float,
    user_text: str | None, llm_text: str | None, clip_text: str | None,
) -> str | None:
    """Generate an ASS subtitle file with user speech (top/cyan), LLM response (bottom/yellow),
    and clip dialog (bottom-left/green)."""
    global _SUB_FILE

    if not user_text and not llm_text and not clip_text:
        return None

    if _SUB_FILE and os.path.exists(_SUB_FILE):
        try:
            os.unlink(_SUB_FILE)
        except OSError:
            pass

    def _ts(secs: float) -> str:
        h = int(secs // 3600)
        m = int((secs % 3600) // 60)
        s = secs % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    start_ts = _ts(start)
    end_ts = _ts(end + 2)

    ass = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: UserSpeech,Arial,36,&H00FFFF00,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,2,1,8,40,40,30,1\n"
        "Style: LLMResponse,Arial,42,&H0000FFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,2,1,2,40,40,50,1\n"
        "Style: ClipDialog,Arial,32,&H0000FF00,&H000000FF,&H00000000,&H80000000,"
        "0,1,0,0,100,100,0,0,1,2,1,1,40,40,120,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def _esc(text):
        return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")

    if user_text:
        ass += f"Dialogue: 0,{start_ts},{end_ts},UserSpeech,,0,0,0,,{_esc(user_text)}\n"
    if llm_text:
        ass += f"Dialogue: 0,{start_ts},{end_ts},LLMResponse,,0,0,0,,{_esc(llm_text)}\n"
    if clip_text:
        ass += f"Dialogue: 0,{start_ts},{end_ts},ClipDialog,,0,0,0,,{_esc(clip_text)}\n"

    fd, path = tempfile.mkstemp(suffix=".ass", prefix="clipchat2000_")
    with os.fdopen(fd, "w") as f:
        f.write(ass)

    _SUB_FILE = path
    return path


class MpvController:
    """Controls a persistent mpv instance via its JSON IPC socket."""

    def __init__(self, socket_path: str = MPV_SOCKET):
        self.socket_path = socket_path
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._buf = b""
        self._request_id = 0

    def _connect(self) -> bool:
        """Connect to mpv IPC socket if not already connected."""
        if self._sock:
            return True
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(5)
            s.connect(self.socket_path)
            self._sock = s
            self._buf = b""
            logger.info("Connected to mpv IPC at %s", self.socket_path)
            return True
        except OSError as e:
            logger.warning("mpv IPC connect failed: %s", e)
            return False

    def _send(self, command: list) -> dict | None:
        """Send a command to mpv and return the response, skipping async events."""
        with self._lock:
            if not self._connect():
                return None

            self._request_id += 1
            rid = self._request_id
            msg = json.dumps({"command": command, "request_id": rid}) + "\n"

            try:
                self._sock.sendall(msg.encode())

                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    while b"\n" in self._buf:
                        line, self._buf = self._buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            resp = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if resp.get("request_id") == rid:
                            return resp

                    self._sock.settimeout(max(0.1, deadline - time.monotonic()))
                    try:
                        chunk = self._sock.recv(4096)
                        if not chunk:
                            raise ConnectionError("mpv closed connection")
                        self._buf += chunk
                    except socket.timeout:
                        continue

                logger.warning("mpv IPC: timed out waiting for response")
                return None

            except OSError as e:
                logger.warning("mpv IPC error: %s — will reconnect", e)
                self._sock = None
                self._buf = b""
                return None

    def is_idle(self) -> bool | None:
        """Check if mpv is idle. Returns None if unreachable."""
        resp = self._send(["get_property", "idle-active"])
        if resp and resp.get("error") == "success":
            return resp.get("data", True)
        return None

    def is_connected(self) -> bool:
        """Check if we can talk to mpv."""
        resp = self._send(["get_property", "mpv-version"])
        return resp is not None and resp.get("error") == "success"

    def stop(self):
        """Stop current playback (return to idle)."""
        self._send(["stop"])

    def play(self, video_url: str, start: float, end: float,
             user_text: str | None = None, llm_text: str | None = None,
             clip_text: str | None = None):
        """Load a clip into the running mpv instance with optional subtitle overlay.

        The clip plays with audio from start to end, then fades volume and keeps
        playing video so the scene continues visually while listening.
        """
        start = max(0, start + 0.15)
        end = end + 0.8
        duration = end - start

        sub_path = make_sub_file(start, end, user_text, llm_text, clip_text)

        options = {
            "start": f"{start:.1f}",
            "cache": "yes",
            "demuxer-max-bytes": "50MiB",
            "af": "loudnorm",
        }
        if sub_path:
            options["sub-file"] = sub_path
            options["sid"] = "1"
            options["sub-visibility"] = "yes"

        resp = self._send(["loadfile", video_url, "replace", -1, options])
        if resp and resp.get("error") == "success":
            logger.info("mpv loading: %s [%.1f-%.1fs]", video_url, start, end)
            if not self._wait_for_playback(timeout=10):
                logger.warning("mpv did not start playback in time")
                return
            self._send(["set_property", "volume", 100])
            logger.info("mpv playback started, waiting %.1fs for dialog", duration)
            time.sleep(max(0, duration))
            self._fade_volume(100, 0, 2.0)
            logger.info("mpv faded out — continuing video silently")
        else:
            logger.error("mpv loadfile failed: %s", resp)

    def _wait_for_playback(self, timeout: float = 10) -> bool:
        """Poll mpv until time-pos is valid, meaning playback has started."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp = self._send(["get_property", "time-pos"])
            if resp and resp.get("error") == "success" and resp.get("data") is not None:
                return True
            time.sleep(0.1)
        return False

    def _fade_volume(self, from_vol: int, to_vol: int, duration: float, steps: int = 20):
        """Smoothly fade mpv volume over duration seconds."""
        step_time = duration / steps
        for i in range(steps + 1):
            t = i / steps
            vol = from_vol + (to_vol - from_vol) * t
            self._send(["set_property", "volume", round(vol)])
            if i < steps:
                time.sleep(step_time)


# Global controller instance
player = MpvController(MPV_SOCKET)


@app.route("/health")
def health():
    connected = player.is_connected()
    idle = player.is_idle()
    return jsonify({
        "status": "ok" if connected else "mpv_unreachable",
        "mpv_connected": connected,
        "idle": idle,
    })


@app.route("/status")
def status():
    idle = player.is_idle()
    return jsonify({
        "playing": idle is False,
        "idle": idle,
        "mpv_connected": idle is not None,
    })


@app.route("/play", methods=["POST"])
def play():
    data = request.json
    if not data or not data.get("video_path"):
        return jsonify({"error": "video_path required"}), 400
    if data.get("end") is None:
        return jsonify({"error": "end time required"}), 400

    video_path = data["video_path"]
    is_url = video_path.startswith("http://") or video_path.startswith("https://")
    if not is_url and not os.path.isabs(video_path):
        video_path = os.path.join(VIDEO_BASE, video_path)

    threading.Thread(
        target=player.play,
        args=(
            video_path,
            data.get("start", 0),
            data["end"],
        ),
        kwargs={
            "user_text": data.get("transcript"),
            "llm_text": data.get("llm_response"),
            "clip_text": data.get("subtitle"),
        },
        daemon=True,
    ).start()

    return jsonify({"status": "playing", "message": f"Loading {os.path.basename(video_path)}"})


@app.route("/stop", methods=["POST"])
def stop():
    player.stop()
    return jsonify({"status": "stopped"})


if __name__ == "__main__":
    print("ClipChat2000 Video Playback Service (persistent mpv IPC)")
    print(f"Video base: {VIDEO_BASE}")
    print(f"mpv socket: {MPV_SOCKET}")
    if not os.path.exists(MPV_SOCKET):
        print(f"\nWARNING: mpv socket not found at {MPV_SOCKET}")
        print("Start mpv first:")
        print(f"  mpv --idle --fullscreen --force-window=immediate --no-osc \\")
        print(f"      --drm-device=/dev/dri/card1 --audio-device=alsa/hdmi:CARD=vc4hdmi0,DEV=0 \\")
        print(f"      --input-ipc-server={MPV_SOCKET}")
    app.run(host="0.0.0.0", port=int(os.getenv("PLAYER_PORT", "5000")), debug=False)
