"""
ClipChat2000 — Speech-to-Text via whisper.cpp.

Calls whisper-cli as a subprocess for both:
- Live transcription (PCM audio → text)
- Ingestion (movie file → SRT subtitles)
"""

import json
import logging
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from config import WHISPER_BIN, WHISPER_MODEL, WHISPER_VAD_MODEL, SAMPLE_RATE, CHANNELS

logger = logging.getLogger(__name__)


def _write_wav(pcm_bytes: bytes, path: str) -> None:
    """Write raw PCM bytes as a WAV file."""
    num_samples = len(pcm_bytes) // 2
    data_size = num_samples * 2
    # WAV header
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,           # chunk size
        1,            # PCM format
        CHANNELS,
        SAMPLE_RATE,
        SAMPLE_RATE * CHANNELS * 2,  # byte rate
        CHANNELS * 2,               # block align
        16,                          # bits per sample
        b"data",
        data_size,
    )
    with open(path, "wb") as f:
        f.write(header)
        f.write(pcm_bytes)


def transcribe(pcm_bytes: bytes) -> str:
    """
    Transcribe raw PCM audio using whisper-cli.

    Args:
        pcm_bytes: Raw 16kHz mono 16-bit PCM audio.

    Returns:
        Transcribed text string.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
        _write_wav(pcm_bytes, wav_path)

    try:
        t0 = time.monotonic()
        result = subprocess.run(
            [
                WHISPER_BIN,
                "-m", WHISPER_MODEL,
                "-f", wav_path,
                "-oj",         # output JSON
                "-l", "en",
                "--no-prints",
                # Anti-hallucination thresholds
                "--entropy-thold", "2.2",
                "--logprob-thold", "-0.5",
                "--no-speech-thold", "0.5",
                "--suppress-nst",
                "--no-fallback",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            logger.error("whisper-cli failed: %s", result.stderr)
            return ""

        # Parse JSON output (written to wav_path.json)
        json_path = wav_path + ".json"
        json_file = Path(json_path)
        if not json_file.exists():
            # Try parsing stdout as JSON
            try:
                data = json.loads(result.stdout)
            except (json.JSONDecodeError, ValueError):
                logger.error("No JSON output from whisper-cli")
                return ""
        else:
            data = json.loads(json_file.read_text())
            json_file.unlink()

        # Extract text from transcription segments
        text_parts = []
        for segment in data.get("transcription", []):
            text = segment.get("text", "").strip()
            if text:
                text_parts.append(text)

        text = " ".join(text_parts).strip()
        elapsed = time.monotonic() - t0
        logger.info("STT (%.2fs): \"%s\"", elapsed, text)
        return text

    finally:
        Path(wav_path).unlink(missing_ok=True)


def _find_external_srt(movie_path: str) -> str | None:
    """Look for an existing .srt file alongside the video."""
    video = Path(movie_path)
    candidates = [
        video.with_suffix(".srt"),
        video.with_suffix(".en.srt"),
        video.with_suffix(".eng.srt"),
        video.with_name(video.stem + ".English.srt"),
    ]
    for srt in candidates:
        if srt.exists():
            logger.info("Found external subtitle file: %s", srt)
            return srt.read_text()
    return None


def _extract_embedded_srt(movie_path: str) -> str | None:
    """Extract English subtitles from a container (MKV, MP4, etc.) via ffprobe/ffmpeg."""
    # Probe for subtitle streams
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "s",
            "-show_entries", "stream=index,codec_name:stream_tags=language,title",
            "-of", "json",
            movie_path,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        return None

    try:
        data = json.loads(probe.stdout)
    except (json.JSONDecodeError, ValueError):
        return None

    streams = data.get("streams", [])
    if not streams:
        return None

    logger.info("Found %d subtitle stream(s) in container", len(streams))
    for s in streams:
        tags = s.get("tags", {})
        lang = tags.get("language", "")
        title = tags.get("title", "")
        logger.info("  Stream %d: codec=%s lang=%s title=%s",
                     s.get("index", -1), s.get("codec_name", "?"), lang, title)

    # Pick the best English subtitle stream
    # Priority: 1) English text-based subs  2) first English sub  3) first sub if only one exists
    eng_streams = [s for s in streams
                   if s.get("tags", {}).get("language", "").lower() in ("eng", "en", "english")]

    if not eng_streams and len(streams) == 1:
        # Only one subtitle track — assume it's the right one
        eng_streams = streams
        logger.info("Only one subtitle stream, assuming English")
    elif not eng_streams:
        logger.info("No English subtitle streams found")
        return None

    # Prefer text-based codecs (subrip/ass/ssa) over bitmap (dvdsub/pgssub)
    text_codecs = {"subrip", "ass", "ssa", "mov_text", "webvtt", "srt"}
    text_streams = [s for s in eng_streams if s.get("codec_name", "") in text_codecs]
    chosen = text_streams[0] if text_streams else eng_streams[0]

    codec = chosen.get("codec_name", "")
    if codec not in text_codecs:
        logger.info("Subtitle stream is bitmap-based (%s), cannot extract as SRT", codec)
        return None

    stream_index = chosen["index"]
    logger.info("Extracting subtitle stream %d (%s)", stream_index, codec)

    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        srt_path = tmp.name

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", movie_path,
                "-map", f"0:{stream_index}",
                "-c:s", "srt",
                srt_path,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.warning("ffmpeg subtitle extraction failed: %s", result.stderr[:200])
            return None

        content = Path(srt_path).read_text()
        if content.strip():
            logger.info("Extracted %d bytes of SRT from container", len(content))
            return content
        return None
    finally:
        Path(srt_path).unlink(missing_ok=True)


def _whisper_json_to_srt(data: dict) -> str:
    """Convert whisper JSON (with DTW timestamps) to SRT format.

    Uses t_dtw token-level timestamps for precise segment boundaries.
    Falls back to segment-level offsets/timestamps when t_dtw is unavailable.
    """
    lines = []
    idx = 0

    for segment in data.get("transcription", []):
        tokens = segment.get("tokens", [])
        text = segment.get("text", "").strip()
        if not text:
            continue

        # Try to get DTW timestamps from tokens (t_dtw=-1 means unavailable)
        dtw_times = [t for t in tokens if t.get("t_dtw", -1) >= 0 and t.get("text", "").strip()]
        if dtw_times:
            seg_start_ms = dtw_times[0]["t_dtw"]
            seg_end_ms = dtw_times[-1]["t_dtw"]
            # End time should extend a bit past the last token start
            # Use the segment-level end if available and later
            seg_offsets = segment.get("offsets", {})
            seg_end_offset = seg_offsets.get("to", seg_end_ms)
            seg_end_ms = max(seg_end_ms, seg_end_offset)
        else:
            # Fall back to segment-level offsets
            offsets = segment.get("offsets", {})
            seg_start_ms = offsets.get("from", 0)
            seg_end_ms = offsets.get("to", 0)

        if seg_end_ms <= seg_start_ms:
            continue

        idx += 1

        def _fmt_ts(ms: int) -> str:
            total_s = ms / 1000.0
            h = int(total_s // 3600)
            m = int((total_s % 3600) // 60)
            s = int(total_s % 60)
            millis = int(round((total_s - int(total_s)) * 1000))
            return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"

        lines.append(f"{idx}")
        lines.append(f"{_fmt_ts(seg_start_ms)} --> {_fmt_ts(seg_end_ms)}")
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def _whisper_transcribe_srt(movie_path: str) -> str:
    """Transcribe a movie to SRT using whisper-cli with DTW timestamps for precise alignment."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_base = Path(tmpdir) / "output"
        wav_path = Path(tmpdir) / "audio.wav"

        logger.info("Extracting audio from %s...", movie_path)
        ffmpeg_result = subprocess.run(
            [
                "ffmpeg", "-i", movie_path,
                "-ar", str(SAMPLE_RATE),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                "-y",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if ffmpeg_result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {ffmpeg_result.stderr}")

        logger.info("Transcribing %s with whisper+DTW (this may take a while)...", movie_path)
        t0 = time.monotonic()

        cmd = [
            WHISPER_BIN,
            "-m", WHISPER_MODEL,
            "-f", str(wav_path),
            "-ojf",
            "-of", str(out_base),
            "-l", "en",
            "--no-prints",
            # DTW for precise token-level timestamps
            "--dtw", "large.v3.turbo",
            # VAD: skip silence/music to prevent hallucination
            "--vad",
            "-vm", WHISPER_VAD_MODEL,
            "--vad-threshold", "0.5",
            "--vad-min-speech-duration-ms", "150",
            "--vad-min-silence-duration-ms", "300",
            "--vad-speech-pad-ms", "250",
            # Anti-hallucination thresholds
            "--entropy-thold", "2.2",
            "--logprob-thold", "-0.5",
            "--no-fallback",
            # Better timestamps
            "--split-on-word",
            "--max-len", "80",
            "--suppress-nst",
        ]
        logger.info("Running: %s", " ".join(cmd))

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,
        )

        elapsed = time.monotonic() - t0
        logger.info("Transcription finished in %.1fs", elapsed)

        if result.returncode != 0:
            logger.error("whisper-cli failed: %s", result.stderr)
            raise RuntimeError(f"whisper-cli failed: {result.stderr}")

        json_path = Path(str(out_base) + ".json")
        if not json_path.exists():
            raise RuntimeError(f"JSON file not created at {json_path}")

        data = json.loads(json_path.read_text())
        return _whisper_json_to_srt(data)


def transcribe_movie_srt(movie_path: str) -> str:
    """
    Get subtitles for a movie file.

    Tries in order:
      1. External .srt file alongside the video
      2. Embedded subtitle track in the container (MKV, MP4)
      3. Whisper transcription as a last resort

    Args:
        movie_path: Path to the movie file.

    Returns:
        SRT content as a string.
    """
    # 1. Check for external .srt file
    srt = _find_external_srt(movie_path)
    if srt:
        logger.info("Using external subtitle file")
        return srt

    # 2. Try extracting embedded subtitles
    srt = _extract_embedded_srt(movie_path)
    if srt:
        logger.info("Using embedded subtitle track")
        return srt

    # 3. Fall back to whisper transcription
    logger.info("No existing subtitles found, transcribing with whisper...")
    return _whisper_transcribe_srt(movie_path)


def parse_srt(srt_content: str) -> list[dict]:
    """
    Parse SRT content into a list of subtitle entries.

    Returns:
        List of {start: float, end: float, text: str}
    """
    entries = []
    # Split on double newlines (SRT blocks)
    blocks = re.split(r"\n\s*\n", srt_content.strip())

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue

        # Line 2: timestamps "HH:MM:SS,mmm --> HH:MM:SS,mmm"
        time_match = re.match(
            r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})",
            lines[1],
        )
        if not time_match:
            continue

        g = time_match.groups()
        start = int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 1000
        end = int(g[4]) * 3600 + int(g[5]) * 60 + int(g[6]) + int(g[7]) / 1000

        # Lines 3+: subtitle text
        text = " ".join(lines[2:]).strip()
        # Remove HTML tags (e.g., <i>...</i>)
        text = re.sub(r"<[^>]+>", "", text)
        text = text.strip()

        if text:
            entries.append({"start": start, "end": end, "text": text})

    return entries


def dedup_subtitles(entries: list[dict], max_repeats: int = 2) -> list[dict]:
    """
    Remove hallucinated repeated subtitles.

    Whisper sometimes repeats the same text across consecutive segments.
    Keep at most max_repeats consecutive entries with identical text.

    Uses normalized comparison (lowercase, stripped) so minor punctuation
    differences don't prevent dedup.
    """
    if not entries:
        return []

    result = []
    repeat_count = 0
    prev_norm = None

    for entry in entries:
        norm = _normalize_for_dedup(entry["text"])
        if norm == prev_norm:
            repeat_count += 1
            if repeat_count <= max_repeats:
                result.append(entry)
        else:
            repeat_count = 1
            prev_norm = norm
            result.append(entry)

    removed = len(entries) - len(result)
    if removed > 0:
        logger.info("Dedup: removed %d repeated subtitles", removed)
    return result


_DEDUP_CLEAN = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_for_dedup(text: str) -> str:
    """Normalize text for dedup comparison: lowercase, no punctuation, collapsed whitespace."""
    text = text.lower().strip()
    text = _DEDUP_CLEAN.sub("", text)
    return " ".join(text.split())


def trim_subtitle_timestamps(entries: list[dict], max_secs_per_char: float = 0.15, max_leading_silence: float = 1.5) -> list[dict]:
    """
    Trim subtitles with unreasonably long durations.

    Whisper sometimes assigns timestamps that span long silences.
    Cap each entry's duration based on its text length, trimming from the start.
    """
    if not entries:
        return []

    result = []
    for entry in entries:
        text_len = len(entry["text"].strip())
        if text_len == 0:
            continue

        duration = entry["end"] - entry["start"]
        # Estimate reasonable duration: ~0.15s per character, minimum 2s
        max_duration = max(2.0, text_len * max_secs_per_char)

        if duration > max_duration + max_leading_silence:
            # Trim from the start — speech is usually near the end of the segment
            new_start = entry["end"] - max_duration
            entry = dict(entry)
            entry["start"] = new_start
            trimmed = duration - max_duration
            logger.debug("Trimmed %.1fs silence from '%s'", trimmed, entry["text"][:40])

        result.append(entry)

    return result


_SENTENCE_ENDERS = frozenset(".!?")


def _ends_sentence(text: str) -> bool:
    """Check if text ends with sentence-ending punctuation."""
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in _SENTENCE_ENDERS


def merge_short_subtitles(
    entries: list[dict],
    min_duration: float = 3.0,
    max_duration: float = 15.0,
    max_gap: float = 1.5,
) -> list[dict]:
    """
    Merge consecutive subtitles into natural chunks.

    Merges short subtitles (under min_duration) with the next one,
    but always stops at sentence boundaries once min_duration is reached.
    """
    if not entries:
        return []

    merged = []
    current = dict(entries[0])

    for entry in entries[1:]:
        cur_duration = current["end"] - current["start"]
        gap = entry["start"] - current["end"]
        combined_duration = entry["end"] - current["start"]

        # Only merge if: short clip, or mid-sentence AND still under max
        too_short = cur_duration < min_duration
        mid_sentence = not _ends_sentence(current["text"])
        can_merge = gap <= max_gap and combined_duration <= max_duration

        if can_merge and (too_short or (mid_sentence and cur_duration < max_duration)):
            current["end"] = entry["end"]
            current["text"] = current["text"] + " " + entry["text"]
        else:
            merged.append(current)
            current = dict(entry)

    merged.append(current)
    return merged
