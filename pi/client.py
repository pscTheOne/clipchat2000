#!/usr/bin/env python3
"""
ClipChat2000 — Pi WebSocket Client.

Captures audio from ALSA mic, streams PCM to server via WebSocket,
and receives playback commands.

Usage:
    python client.py [--server ws://192.168.1.106:8765/ws/audio]
"""

import argparse
import json
import logging
import os
import signal
import threading
import time

import alsaaudio
import httpx
import websocket

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pi-client")

# Audio constants
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = alsaaudio.PCM_FORMAT_S16_LE
PERIOD_SIZE = 160  # 10ms at 16kHz

DEFAULT_SERVER_URL = os.getenv("SERVER_WS_URL", "ws://192.168.1.106:8766/ws/audio")
DEFAULT_VIDEO_SERVICE = os.getenv("VIDEO_SERVICE_URL", "http://localhost:5000")


class AudioCaptureThread(threading.Thread):
    """Captures audio from ALSA device and sends via WebSocket."""

    def __init__(self, ws, device: str = "default"):
        super().__init__(daemon=True)
        self.ws = ws
        self.device = device
        self.running = True

    def run(self):
        logger.info("Audio capture starting on device: %s", self.device)
        try:
            mic = alsaaudio.PCM(
                alsaaudio.PCM_CAPTURE,
                alsaaudio.PCM_NORMAL,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                format=FORMAT,
                periodsize=PERIOD_SIZE,
                device=self.device,
            )
        except alsaaudio.ALSAAudioError as e:
            logger.error("Failed to open audio device '%s': %s", self.device, e)
            logger.info("Available devices: %s", alsaaudio.pcms(alsaaudio.PCM_CAPTURE))
            return

        logger.info("Audio capture started")
        while self.running:
            try:
                length, data = mic.read()
                if length > 0 and self.ws.sock and self.ws.sock.connected:
                    self.ws.send(data, opcode=websocket.ABNF.OPCODE_BINARY)
            except alsaaudio.ALSAAudioError as e:
                logger.error("Audio read error: %s", e)
                time.sleep(0.1)
            except Exception as e:
                if self.running:
                    logger.error("Send error: %s", e)
                break

    def stop(self):
        self.running = False


def play_video(
    video_service_url: str,
    video_path: str,
    start: float,
    end: float,
    transcript: str | None = None,
    subtitle: str | None = None,
    llm_response: str | None = None,
):
    """Send play command to the local video playback service."""
    endpoint = "/play"
    for attempt in range(1, 4):
        try:
            payload = {
                "video_path": video_path,
                "start": start,
                "end": end,
            }
            if transcript:
                payload["transcript"] = transcript
            if subtitle:
                payload["subtitle"] = subtitle
            if llm_response:
                payload["llm_response"] = llm_response
            resp = httpx.post(
                f"{video_service_url}{endpoint}",
                json=payload,
                timeout=5.0,
            )
            if resp.status_code == 200:
                logger.info("Playing: %s [%.1f-%.1fs]", os.path.basename(video_path), start, end)
                return
            logger.error("Play failed (%d): %s", resp.status_code, resp.text)
            return
        except httpx.ConnectError:
            if attempt < 3:
                time.sleep(1)
            else:
                logger.error("Video service unreachable after retries")
        except Exception as e:
            logger.error("Play request failed: %s", e)
            return


def detect_audio_device() -> str:
    """Auto-detect the best audio input device."""
    env_device = os.getenv("AUDIO_DEVICE")
    if env_device:
        return env_device

    config_path = os.path.expanduser("~/audio_device.conf")
    if os.path.exists(config_path):
        with open(config_path) as f:
            for line in f:
                if line.startswith("AUDIO_DEVICE="):
                    return line.split("=", 1)[1].strip()

    capture_devices = alsaaudio.pcms(alsaaudio.PCM_CAPTURE)
    logger.info("Available capture devices: %s", capture_devices)
    for dev in capture_devices:
        if "USB" in dev.upper() or "hw:1" in dev:
            return dev
    return "default"


def main():
    parser = argparse.ArgumentParser(description="ClipChat2000 Pi Client")
    parser.add_argument("--server", default=DEFAULT_SERVER_URL)
    parser.add_argument("--audio-device", default=None)
    parser.add_argument("--video-service", default=DEFAULT_VIDEO_SERVICE)
    args = parser.parse_args()

    audio_device = args.audio_device or detect_audio_device()
    logger.info("Audio device: %s", audio_device)
    logger.info("Server: %s", args.server)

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
                            msg.get("movie", ""), msg.get("subtitle", ""))
                play_video(
                    args.video_service,
                    msg.get("video_path", ""),
                    msg.get("start", 0),
                    msg.get("end", 10),
                    transcript=last_transcript,
                    subtitle=msg.get("subtitle"),
                    llm_response=last_llm_response,
                )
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
        audio_thread = AudioCaptureThread(ws_conn, audio_device)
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
            ws.run_forever(ping_interval=10, ping_timeout=5)
        except Exception as e:
            logger.error("Connection failed: %s", e)

        if not shutdown_event.is_set():
            logger.info("Reconnecting in 3 seconds...")
            time.sleep(3)

    logger.info("Client exited")


if __name__ == "__main__":
    main()
