"""
ClipChat2000 — Voice Activity Detection (Silero VAD).

Ported from twistedtv-server/cinema_bot/audio_pipeline.py.
"""

import time
import logging

import numpy as np
import torch

from config import (
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    VAD_THRESHOLD,
    VAD_MIN_SPEECH_MS,
    VAD_STOP_SECS,
)

logger = logging.getLogger(__name__)

CHUNK_SAMPLES = 512  # Silero VAD requires 512 samples at 16kHz

# Module-level model
_vad_model = None


def init_vad():
    """Load the Silero VAD model."""
    global _vad_model
    logger.info("Loading Silero VAD model...")
    _vad_model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=True,
    )
    logger.info("Silero VAD loaded")


class VADState:
    """Tracks voice activity state across audio chunks."""

    def __init__(
        self,
        threshold: float = VAD_THRESHOLD,
        min_speech_ms: int = VAD_MIN_SPEECH_MS,
        stop_secs: float = VAD_STOP_SECS,
    ):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.stop_secs = stop_secs

        self.is_speaking = False
        self.speech_start_time: float = 0
        self.last_speech_time: float = 0
        self.audio_buffer = bytearray()
        self._pending_buffer = bytearray()

    def reset(self):
        self.is_speaking = False
        self.speech_start_time = 0
        self.last_speech_time = 0
        self.audio_buffer = bytearray()
        self._pending_buffer = bytearray()
        if _vad_model is not None:
            _vad_model.reset_states()

    def process_chunk(self, pcm_bytes: bytes) -> tuple[bool, bool]:
        """
        Process a chunk of raw PCM audio.

        Returns:
            (speech_started, speech_ended)
        """
        self._pending_buffer.extend(pcm_bytes)

        speech_started = False
        speech_ended = False

        window_bytes = CHUNK_SAMPLES * SAMPLE_WIDTH
        while len(self._pending_buffer) >= window_bytes:
            window = bytes(self._pending_buffer[:window_bytes])
            self._pending_buffer = self._pending_buffer[window_bytes:]

            audio_int16 = np.frombuffer(window, dtype=np.int16)
            audio_float = audio_int16.astype(np.float32) / 32768.0
            tensor = torch.from_numpy(audio_float)

            speech_prob = _vad_model(tensor, SAMPLE_RATE).item()
            now = time.monotonic()

            if speech_prob >= self.threshold:
                if not self.is_speaking:
                    self.speech_start_time = now
                    self.is_speaking = True
                    speech_started = True
                    self.audio_buffer = bytearray()
                self.last_speech_time = now

            if self.is_speaking:
                self.audio_buffer.extend(window)

                if speech_prob < self.threshold:
                    silence_duration = now - self.last_speech_time
                    if silence_duration >= self.stop_secs:
                        speech_duration_ms = (self.last_speech_time - self.speech_start_time) * 1000
                        if speech_duration_ms >= self.min_speech_ms:
                            speech_ended = True
                        else:
                            self.reset()

        return speech_started, speech_ended

    def get_speech_audio(self) -> bytes:
        """Get accumulated speech audio and reset state."""
        audio = bytes(self.audio_buffer)
        self.reset()
        return audio
