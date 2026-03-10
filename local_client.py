#!/usr/bin/env python3
"""
ClipChat2000 — Local Client.

Captures audio from the local microphone using sounddevice, streams PCM
to the server via WebSocket, and controls a persistent mpv player via
its JSON IPC socket.

Usage:
    # Start mpv with IPC socket (fullscreen from the start to avoid window animation):
    mpv --idle --fullscreen --force-window=immediate --no-osc --input-ipc-server=/tmp/clipchat2000-mpv.sock

    # Start the server:
    python server.py

    # Run this client:
    python local_client.py

    # List audio devices:
    python local_client.py --list-devices
"""

import argparse
import json
import logging
import os
import signal
import socket
import tempfile
import threading
import time

import sounddevice as sd
import websocket

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("local-client")

# Audio constants (must match server expectations)
SAMPLE_RATE = 16000
CHANNELS = 1
PERIOD_SIZE = 160  # 10ms at 16kHz

DEFAULT_MPV_SOCKET = "/tmp/clipchat2000-mpv.sock"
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

    # Clean up previous temp file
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

    # Use the actual video timestamps, not relative from 0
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
        # User speech: cyan, top center (alignment 8)
        "Style: UserSpeech,Arial,36,&H00FFFF00,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,2,1,8,40,40,30,1\n"
        # LLM response: yellow, bottom center (alignment 2)
        "Style: LLMResponse,Arial,42,&H0000FFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,2,1,2,40,40,50,1\n"
        # Clip dialog: green, bottom-left (alignment 1)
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

    def __init__(self, socket_path: str = DEFAULT_MPV_SOCKET):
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

                # Read lines until we find our response, skipping events
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    # Process any complete lines in the buffer
                    while b"\n" in self._buf:
                        line, self._buf = self._buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            resp = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        # Skip async events (they have "event" key, not "request_id")
                        if resp.get("request_id") == rid:
                            return resp

                    # Need more data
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

    def play(self, video_url: str, start: float, end: float,
             user_text: str | None = None, llm_text: str | None = None,
             clip_text: str | None = None):
        """Load a clip into the running mpv instance with optional subtitle overlay.

        The clip plays with audio from start to end, then mutes and keeps
        playing video so the scene continues visually while listening.
        """
        start = max(0, start + 0.15)
        end = end + 0.8
        duration = end - start

        sub_path = make_sub_file(start, end, user_text, llm_text, clip_text)

        # No "end" option — let the video keep playing past the dialog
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
            # Wait for mpv to actually start playback before timing the dialog
            if not self._wait_for_playback(timeout=10):
                logger.warning("mpv did not start playback in time")
                return
            # Restore volume after file is loaded — loadfile may reset it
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


class AudioCaptureThread(threading.Thread):
    """Captures audio using sounddevice and sends via WebSocket."""

    def __init__(self, ws, device=None):
        super().__init__(daemon=True)
        self.ws = ws
        self.device = device
        self.running = True

    def run(self):
        dev_name = self.device if self.device is not None else "default"
        logger.info("Audio capture starting on device: %s", dev_name)

        def audio_callback(indata, frames, time_info, status):
            if status:
                logger.warning("Audio status: %s", status)
            if self.running and self.ws.sock and self.ws.sock.connected:
                try:
                    self.ws.send(indata.tobytes(), opcode=websocket.ABNF.OPCODE_BINARY)
                except Exception as e:
                    if self.running:
                        logger.error("Send error: %s", e)

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=PERIOD_SIZE,
                device=self.device,
                callback=audio_callback,
            ):
                logger.info("Audio capture started")
                while self.running:
                    time.sleep(0.1)
        except sd.PortAudioError as e:
            logger.error("Audio device error: %s", e)
            logger.info("Run with --list-devices to see available devices")

    def stop(self):
        self.running = False


def list_devices():
    """Print available audio devices and exit."""
    print("\nAvailable audio devices:\n")
    print(sd.query_devices())
    print(f"\nDefault input device: {sd.default.device[0]}")
    print(f"Default output device: {sd.default.device[1]}")


def main():
    parser = argparse.ArgumentParser(description="ClipChat2000 Local Client")
    parser.add_argument("--server", default="ws://localhost:8766/ws/audio",
                        help="WebSocket server URL")
    parser.add_argument("--mpv-socket", default=DEFAULT_MPV_SOCKET,
                        help="mpv IPC socket path")
    parser.add_argument("--audio-device", type=int, default=None,
                        help="Audio input device index (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true",
                        help="List audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    player = MpvController(args.mpv_socket)

    # Verify mpv is reachable
    if not os.path.exists(args.mpv_socket):
        logger.warning("mpv socket not found at %s", args.mpv_socket)
        logger.info("Start mpv first: mpv --idle --fullscreen --force-window=immediate --no-osc --input-ipc-server=%s", args.mpv_socket)

    audio_thread = None
    ws = None
    shutdown_event = threading.Event()
    last_transcript = None
    last_llm_response = None

    def on_message(ws_conn, message):
        nonlocal last_transcript, last_llm_response
        try:
            msg = json.loads(message)
            msg_type = msg.get("type")

            if msg_type == "play":
                logger.info("Play [%s]: %s",
                            msg.get("movie", ""),
                            msg.get("subtitle", ""))
                threading.Thread(
                    target=player.play,
                    args=(
                        msg.get("video_path", ""),
                        msg.get("start", 0),
                        msg.get("end", 10),
                    ),
                    kwargs={
                        "user_text": last_transcript,
                        "llm_text": last_llm_response,
                        "clip_text": msg.get("subtitle"),
                    },
                    daemon=True,
                ).start()
            elif msg_type == "llm_response":
                last_llm_response = msg.get("text")
                logger.info("LLM: %s", last_llm_response)
            elif msg_type == "transcript":
                last_transcript = msg.get("text")
                last_llm_response = None
                logger.info("You said: %s", last_transcript)
            elif msg_type == "status":
                logger.info("Status: %s", msg.get("message"))
            elif msg_type == "timing":
                logger.info("Pipeline: %.2fs total", msg.get("total_secs", 0))
            elif msg_type == "error":
                logger.error("Server error: %s", msg.get("message"))

        except json.JSONDecodeError:
            logger.warning("Non-JSON message: %s", message[:100])

    def on_open(ws_conn):
        nonlocal audio_thread
        logger.info("Connected to server")
        audio_thread = AudioCaptureThread(ws_conn, args.audio_device)
        audio_thread.start()

    def on_close(ws_conn, close_status, close_msg):
        nonlocal audio_thread
        logger.info("Disconnected (status=%s)", close_status)
        if audio_thread:
            audio_thread.stop()
            audio_thread = None

    def on_error(ws_conn, error):
        logger.error("WebSocket error: %s", error)

    def signal_handler(signum, frame):
        logger.info("Shutting down...")
        if audio_thread:
            audio_thread.stop()
        if ws:
            ws.close()
        shutdown_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    while not shutdown_event.is_set():
        try:
            logger.info("Connecting to %s...", args.server)
            ws = websocket.WebSocketApp(
                args.server,
                on_message=on_message,
                on_open=on_open,
                on_close=on_close,
                on_error=on_error,
            )
            ws.run_forever(ping_interval=30, ping_timeout=15)
        except Exception as e:
            logger.error("Connection failed: %s", e)

        if not shutdown_event.is_set():
            logger.info("Reconnecting in 3 seconds...")
            time.sleep(3)

    logger.info("Client exited")


if __name__ == "__main__":
    main()
