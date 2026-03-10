"""Tests for stt.py — SRT parsing, dedup, merging, trimming."""

import struct

from stt import (
    parse_srt,
    dedup_subtitles,
    trim_subtitle_timestamps,
    merge_short_subtitles,
    _write_wav,
    _ends_sentence,
    _find_external_srt,
    _whisper_json_to_srt,
)
from config import SAMPLE_RATE, CHANNELS


# --- parse_srt ---

def test_parse_srt_basic():
    srt = (
        "1\n"
        "00:01:23,456 --> 00:01:25,789\n"
        "Hello world\n"
        "\n"
        "2\n"
        "00:02:00,000 --> 00:02:03,500\n"
        "How are you?\n"
    )
    entries = parse_srt(srt)
    assert len(entries) == 2
    assert entries[0]["text"] == "Hello world"
    assert entries[0]["start"] == 83.456
    assert entries[0]["end"] == 85.789
    assert entries[1]["text"] == "How are you?"


def test_parse_srt_multiline_subtitle():
    srt = (
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "Line one\n"
        "Line two\n"
    )
    entries = parse_srt(srt)
    assert len(entries) == 1
    assert entries[0]["text"] == "Line one Line two"


def test_parse_srt_strips_html_tags():
    srt = (
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "<i>Italic text</i>\n"
    )
    entries = parse_srt(srt)
    assert entries[0]["text"] == "Italic text"


def test_parse_srt_handles_dot_separator():
    """Some SRT files use periods instead of commas for milliseconds."""
    srt = (
        "1\n"
        "00:00:01.000 --> 00:00:03.500\n"
        "Test text\n"
    )
    entries = parse_srt(srt)
    assert len(entries) == 1
    assert entries[0]["start"] == 1.0
    assert entries[0]["end"] == 3.5


def test_parse_srt_skips_empty_text():
    srt = (
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "  \n"
        "\n"
        "2\n"
        "00:00:04,000 --> 00:00:06,000\n"
        "Actual text\n"
    )
    entries = parse_srt(srt)
    assert len(entries) == 1
    assert entries[0]["text"] == "Actual text"


def test_parse_srt_empty_input():
    assert parse_srt("") == []
    assert parse_srt("   ") == []


def test_parse_srt_malformed_timestamp():
    srt = (
        "1\n"
        "not a timestamp\n"
        "Some text\n"
    )
    entries = parse_srt(srt)
    assert len(entries) == 0


# --- dedup_subtitles ---

def test_dedup_removes_excessive_repeats():
    entries = [
        {"start": 0, "end": 1, "text": "Hello"},
        {"start": 1, "end": 2, "text": "Hello"},
        {"start": 2, "end": 3, "text": "Hello"},
        {"start": 3, "end": 4, "text": "Hello"},
    ]
    result = dedup_subtitles(entries, max_repeats=2)
    assert len(result) == 2


def test_dedup_keeps_non_consecutive():
    entries = [
        {"start": 0, "end": 1, "text": "Hello"},
        {"start": 1, "end": 2, "text": "World"},
        {"start": 2, "end": 3, "text": "Hello"},
    ]
    result = dedup_subtitles(entries)
    assert len(result) == 3


def test_dedup_empty():
    assert dedup_subtitles([]) == []


# --- trim_subtitle_timestamps ---

def test_trim_long_subtitle():
    entries = [
        {"start": 0.0, "end": 30.0, "text": "Short"},  # 5 chars, ~0.75s reasonable, but 30s total
    ]
    result = trim_subtitle_timestamps(entries)
    assert len(result) == 1
    # Should be trimmed — start moved forward
    assert result[0]["start"] > 0.0
    assert result[0]["end"] == 30.0


def test_trim_preserves_reasonable_duration():
    entries = [
        {"start": 10.0, "end": 13.0, "text": "This is a reasonable sentence."},
    ]
    result = trim_subtitle_timestamps(entries)
    assert result[0]["start"] == 10.0  # Not trimmed


def test_trim_empty():
    assert trim_subtitle_timestamps([]) == []


def test_trim_strips_empty_text():
    entries = [{"start": 0, "end": 1, "text": "   "}]
    result = trim_subtitle_timestamps(entries)
    assert len(result) == 0


# --- merge_short_subtitles ---

def test_merge_combines_short_clips():
    entries = [
        {"start": 0.0, "end": 1.0, "text": "Hey"},
        {"start": 1.0, "end": 2.0, "text": "there"},
        {"start": 2.0, "end": 3.0, "text": "buddy."},
    ]
    result = merge_short_subtitles(entries, min_duration=3.0)
    assert len(result) == 1
    assert result[0]["text"] == "Hey there buddy."
    assert result[0]["start"] == 0.0
    assert result[0]["end"] == 3.0


def test_merge_respects_sentence_boundaries():
    entries = [
        {"start": 0.0, "end": 4.0, "text": "First sentence."},
        {"start": 4.5, "end": 8.0, "text": "Second sentence."},
    ]
    result = merge_short_subtitles(entries, min_duration=3.0)
    # Both are >= min_duration and end with periods, so should stay separate
    assert len(result) == 2


def test_merge_respects_max_duration():
    entries = [
        {"start": 0.0, "end": 10.0, "text": "Long clip already"},
        {"start": 10.5, "end": 20.0, "text": "Another long clip"},
    ]
    result = merge_short_subtitles(entries, min_duration=3.0, max_duration=15.0)
    assert len(result) == 2


def test_merge_respects_gap():
    entries = [
        {"start": 0.0, "end": 1.0, "text": "One"},
        {"start": 10.0, "end": 11.0, "text": "Two"},  # 9s gap
    ]
    result = merge_short_subtitles(entries, min_duration=3.0, max_gap=1.5)
    assert len(result) == 2  # Not merged due to gap


def test_merge_empty():
    assert merge_short_subtitles([]) == []


def test_merge_single_entry():
    entries = [{"start": 0, "end": 1, "text": "Only one"}]
    result = merge_short_subtitles(entries)
    assert len(result) == 1


# --- _ends_sentence ---

def test_ends_sentence():
    assert _ends_sentence("Hello.") is True
    assert _ends_sentence("What?") is True
    assert _ends_sentence("Wow!") is True
    assert _ends_sentence("Hello") is False
    assert _ends_sentence("Hello,") is False
    assert _ends_sentence("") is False
    assert _ends_sentence("   ") is False


# --- _write_wav ---

def test_write_wav_header(tmp_path):
    pcm = b"\x00\x01" * 100  # 200 bytes = 100 samples
    wav_path = str(tmp_path / "test.wav")
    _write_wav(pcm, wav_path)

    with open(wav_path, "rb") as f:
        data = f.read()

    # Check RIFF header
    assert data[:4] == b"RIFF"
    assert data[8:12] == b"WAVE"
    assert data[12:16] == b"fmt "

    # Check format: PCM, mono, 16kHz, 16-bit
    fmt_chunk = data[20:36]
    audio_format, channels, sample_rate = struct.unpack_from("<HHI", fmt_chunk, 0)
    assert audio_format == 1  # PCM
    assert channels == CHANNELS
    assert sample_rate == SAMPLE_RATE

    # Check data chunk
    assert data[36:40] == b"data"
    data_size = struct.unpack_from("<I", data, 40)[0]
    assert data_size == len(pcm)


# --- _whisper_json_to_srt ---

def test_whisper_json_to_srt_with_dtw():
    data = {
        "transcription": [
            {
                "text": "Hello world",
                "offsets": {"from": 1000, "to": 3000},
                "tokens": [
                    {"text": "Hello", "t_dtw": 1200},
                    {"text": " world", "t_dtw": 2000},
                ],
            }
        ]
    }
    srt = _whisper_json_to_srt(data)
    assert "1" in srt
    assert "Hello world" in srt
    assert "-->" in srt


def test_whisper_json_to_srt_fallback():
    """When DTW is unavailable, use segment-level offsets."""
    data = {
        "transcription": [
            {
                "text": "Fallback text",
                "offsets": {"from": 5000, "to": 8000},
                "tokens": [
                    {"text": "Fallback", "t_dtw": -1},
                    {"text": " text", "t_dtw": -1},
                ],
            }
        ]
    }
    srt = _whisper_json_to_srt(data)
    assert "Fallback text" in srt


def test_whisper_json_to_srt_empty():
    assert _whisper_json_to_srt({"transcription": []}) == ""


# --- _find_external_srt ---

def test_find_external_srt_exists(tmp_path):
    movie = tmp_path / "movie.mp4"
    movie.write_text("")
    srt = tmp_path / "movie.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")

    result = _find_external_srt(str(movie))
    assert result is not None
    assert "Hello" in result


def test_find_external_srt_not_found(tmp_path):
    movie = tmp_path / "movie.mp4"
    movie.write_text("")

    result = _find_external_srt(str(movie))
    assert result is None
