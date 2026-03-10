#!/usr/bin/env python3
"""
ClipChat2000 — ASR Pipeline Verification Tool.

Compares whisper transcription output against reference subtitles (embedded
or external .srt) for a given video file. Reports timing accuracy, word
error rate, and highlights outliers.

Two comparison modes:
  - Segment-level: both ref and hyp are run through the merge pipeline,
    then aligned by temporal overlap for per-segment WER and timing drift.
  - Window-level: the movie timeline is divided into fixed windows (default
    10s) and all text within each window is concatenated and compared. This
    avoids segment boundary mismatches and gives a robust overall WER.

Usage:
    python verify_pipeline.py ~/Videos/movie.mkv
    python verify_pipeline.py ~/Videos/movie.mkv --max-segments 50
    python verify_pipeline.py ~/Videos/movie.mkv --no-whisper
    python verify_pipeline.py ~/Videos/movie.mkv --window 15 --show-all
"""

import argparse
import difflib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import WHISPER_BIN, WHISPER_MODEL, WHISPER_VAD_MODEL, SAMPLE_RATE
from stt import (
    _find_external_srt,
    _extract_embedded_srt,
    parse_srt,
    dedup_subtitles,
    trim_subtitle_timestamps,
    merge_short_subtitles,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Text normalization and WER
# ---------------------------------------------------------------------------

_CLEAN_RE = re.compile(r"[^\w\s']", re.UNICODE)


def _normalize(text: str) -> str:
    text = text.lower()
    text = _CLEAN_RE.sub(" ", text)
    return " ".join(text.split())


def _words(text: str) -> list[str]:
    return _normalize(text).split()


def word_error_rate(ref: str, hyp: str) -> tuple[float, int, int, int, int]:
    """
    Word error rate: (wer, substitutions, insertions, deletions, ref_len).
    """
    ref_w = _words(ref)
    hyp_w = _words(hyp)

    if not ref_w:
        return (1.0 if hyp_w else 0.0), 0, len(hyp_w), 0, 0

    n, m = len(ref_w), len(hyp_w)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_w[i - 1] == hyp_w[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])

    # Backtrace
    subs = ins = dels = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_w[i - 1] == hyp_w[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif j > 0 and d[i][j] == d[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:
            dels += 1
            i -= 1

    return d[n][m] / n, subs, ins, dels, n


# ---------------------------------------------------------------------------
# Segment alignment
# ---------------------------------------------------------------------------

def iou(a_start, a_end, b_start, b_end) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def align_segments(ref_segs, hyp_segs, min_iou=0.1):
    """
    Align hypothesis to reference segments by best temporal overlap.
    Returns list of (ref, hyp, iou) tuples. Unmatched get None partner.
    """
    used_hyp = set()
    alignments = []

    for ref in ref_segs:
        best_j, best_iou = None, 0.0
        for j, hyp in enumerate(hyp_segs):
            if j in used_hyp:
                continue
            score = iou(ref["start"], ref["end"], hyp["start"], hyp["end"])
            if score > best_iou:
                best_iou = score
                best_j = j
        if best_j is not None and best_iou >= min_iou:
            used_hyp.add(best_j)
            alignments.append((ref, hyp_segs[best_j], best_iou))
        else:
            alignments.append((ref, None, 0.0))

    for j, hyp in enumerate(hyp_segs):
        if j not in used_hyp:
            alignments.append((None, hyp, 0.0))

    return alignments


# ---------------------------------------------------------------------------
# Time-window comparison
# ---------------------------------------------------------------------------

def window_comparison(ref_segs, hyp_segs, window_secs, movie_duration):
    """
    Divide timeline into windows and compare concatenated text in each.
    Returns list of (window_start, ref_text, hyp_text, wer, ref_words, errors).
    """
    results = []
    t = 0.0
    total_ref_words = 0
    total_errors = 0

    while t < movie_duration:
        w_end = t + window_secs

        ref_text = " ".join(
            e["text"] for e in ref_segs
            if e["start"] < w_end and e["end"] > t
        )
        hyp_text = " ".join(
            e["text"] for e in hyp_segs
            if e["start"] < w_end and e["end"] > t
        )

        if ref_text.strip():
            wer, subs, ins, dels, ref_len = word_error_rate(ref_text, hyp_text)
            errors = subs + ins + dels
            total_ref_words += ref_len
            total_errors += errors
            results.append((t, ref_text, hyp_text, wer, ref_len, errors))

        t = w_end

    overall_wer = total_errors / total_ref_words if total_ref_words else 0
    return results, overall_wer, total_ref_words, total_errors


# ---------------------------------------------------------------------------
# Whisper transcription
# ---------------------------------------------------------------------------

def _detect_dtw_model(model_path: str) -> str:
    """Auto-detect DTW model name from whisper model filename."""
    name = os.path.basename(model_path).lower()
    if "large-v3-turbo" in name:
        return "large.v3.turbo"
    elif "large-v3" in name:
        return "large.v3"
    elif "large-v2" in name:
        return "large.v2"
    elif "large-v1" in name:
        return "large.v1"
    elif "medium" in name:
        return "medium"
    elif "small" in name:
        return "small"
    elif "base" in name:
        return "base"
    elif "tiny" in name:
        return "tiny"
    # Default fallback
    return "large.v3.turbo"


def whisper_transcribe_segments(movie_path: str, model_path: str = None) -> list[dict]:
    """Run whisper on entire movie, return parsed segments."""
    if model_path is None:
        model_path = WHISPER_MODEL
    dtw_model = _detect_dtw_model(model_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "audio.wav")
        out_base = os.path.join(tmpdir, "output")

        print("  Extracting audio... ", end="", flush=True)
        t0 = time.monotonic()
        r = subprocess.run(
            ["ffmpeg", "-i", movie_path, "-ar", str(SAMPLE_RATE), "-ac", "1",
             "-c:a", "pcm_s16le", "-y", wav_path],
            capture_output=True, text=True, timeout=600,
        )
        if r.returncode != 0:
            print(f"FAILED\n  {r.stderr[:200]}")
            sys.exit(1)
        print(f"{time.monotonic() - t0:.1f}s")

        print(f"  Model: {os.path.basename(model_path)} (DTW: {dtw_model})")
        print("  Running whisper (this may take a while)... ", end="", flush=True)
        t0 = time.monotonic()
        cmd = [
            WHISPER_BIN, "-m", model_path,
            "-f", wav_path, "-ojf", "-of", out_base,
            "-l", "en", "--no-prints",
            "--dtw", dtw_model,
            "--vad", "-vm", WHISPER_VAD_MODEL,
            "--vad-threshold", "0.5",
            "--vad-min-speech-duration-ms", "150",
            "--vad-min-silence-duration-ms", "300",
            "--vad-speech-pad-ms", "250",
            "--entropy-thold", "2.2",
            "--logprob-thold", "-0.5",
            "--no-fallback",
            "--split-on-word", "--max-len", "80",
            "--suppress-nst",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        elapsed = time.monotonic() - t0
        print(f"{elapsed:.1f}s")

        if r.returncode != 0:
            print(f"  whisper failed: {r.stderr[:300]}")
            sys.exit(1)

        json_path = out_base + ".json"
        if not os.path.exists(json_path):
            print(f"  No JSON output at {json_path}")
            sys.exit(1)

        with open(json_path) as f:
            data = json.load(f)

    segments = []
    for seg in data.get("transcription", []):
        text = seg.get("text", "").strip()
        if not text:
            continue

        tokens = seg.get("tokens", [])
        dtw_times = [t for t in tokens if t.get("t_dtw", -1) >= 0 and t.get("text", "").strip()]
        if dtw_times:
            start_ms = dtw_times[0]["t_dtw"]
            end_ms = max(dtw_times[-1]["t_dtw"], seg.get("offsets", {}).get("to", 0))
        else:
            offsets = seg.get("offsets", {})
            start_ms = offsets.get("from", 0)
            end_ms = offsets.get("to", 0)

        if end_ms <= start_ms:
            continue

        text = re.sub(r"<[^>]+>", "", text).strip()
        if text:
            segments.append({"start": start_ms / 1000.0, "end": end_ms / 1000.0, "text": text})

    return segments


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _ts(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:3d}:{s:05.2f}"


def _colored(text: str, color: str) -> str:
    colors = {"red": "31", "green": "32", "yellow": "33", "cyan": "36", "dim": "90", "bold": "1"}
    return f"\033[{colors.get(color, '0')}m{text}\033[0m"


def _word_diff(ref_text: str, hyp_text: str) -> str:
    ref_w = _words(ref_text)
    hyp_w = _words(hyp_text)
    sm = difflib.SequenceMatcher(None, ref_w, hyp_w)
    parts = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            parts.append(" ".join(ref_w[i1:i2]))
        elif op == "replace":
            parts.append(_colored(" ".join(ref_w[i1:i2]), "red"))
            parts.append(_colored(" ".join(hyp_w[j1:j2]), "green"))
        elif op == "delete":
            parts.append(_colored(" ".join(ref_w[i1:i2]), "red"))
        elif op == "insert":
            parts.append(_colored(" ".join(hyp_w[j1:j2]), "green"))
    return " ".join(parts)


def _bar(value: float, width: int = 30) -> str:
    """Simple ASCII bar chart."""
    filled = int(value * width)
    return f"[{'#' * filled}{'-' * (width - filled)}]"


# ---------------------------------------------------------------------------
# Reference loading
# ---------------------------------------------------------------------------

def load_reference(movie_path: str) -> tuple[list[dict], str]:
    srt = _find_external_srt(movie_path)
    source = "external .srt"
    if not srt:
        srt = _extract_embedded_srt(movie_path)
        source = "embedded track"
    if not srt:
        print("ERROR: No reference subtitles found (no .srt file, no embedded track)")
        sys.exit(1)
    print(f"  Reference source: {source}")
    return parse_srt(srt), source


def process_through_pipeline(entries: list[dict], label: str) -> list[dict]:
    """Run entries through the full subtitle processing pipeline."""
    n0 = len(entries)
    entries = dedup_subtitles(entries)
    n1 = len(entries)
    entries = trim_subtitle_timestamps(entries)
    n2 = len(entries)
    entries = merge_short_subtitles(entries)
    n3 = len(entries)
    print(f"  {label}: {n0} raw → {n1} dedup → {n2} trim → {n3} merged")
    return entries


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = int(len(s) * p)
    return s[min(idx, len(s) - 1)]


def print_duration_stats(entries: list[dict], label: str):
    durations = [e["end"] - e["start"] for e in entries]
    short = sum(1 for d in durations if d < 1.5)
    print(f"  {label} duration: min={min(durations):.2f}s  max={max(durations):.2f}s  "
          f"mean={sum(durations)/len(durations):.2f}s  median={percentile(durations, 0.5):.2f}s")
    print(f"  {label} < 1.5s (filtered at search time): {short}/{len(entries)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Verify ClipChat2000 ASR pipeline against reference subtitles",
    )
    parser.add_argument("movie", help="Path to movie file")
    parser.add_argument("--max-segments", type=int, default=0,
                        help="Limit reference segments to compare (0 = all)")
    parser.add_argument("--no-whisper", action="store_true",
                        help="Skip whisper, only show reference stats")
    parser.add_argument("--window", type=float, default=10.0,
                        help="Time window for WER comparison in seconds (default: 10)")
    parser.add_argument("--outlier-wer", type=float, default=0.5,
                        help="WER threshold for segment outliers (default: 0.5)")
    parser.add_argument("--outlier-drift", type=float, default=2.0,
                        help="Timing drift threshold in seconds (default: 2.0)")
    parser.add_argument("--show-all", action="store_true",
                        help="Show every aligned segment")
    parser.add_argument("--show-windows", action="store_true",
                        help="Show every time window comparison")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to whisper model file (default: from config.py)")
    args = parser.parse_args()

    movie_path = os.path.expanduser(args.movie)
    if not os.path.isfile(movie_path):
        print(f"File not found: {movie_path}")
        sys.exit(1)

    filename = os.path.basename(movie_path)
    duration_str = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", movie_path],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    movie_duration = float(duration_str) if duration_str else 0

    print()
    print(f"{'=' * 70}")
    print(f"  Pipeline Verification: {filename}")
    print(f"  Duration: {movie_duration / 60:.1f} min ({movie_duration:.0f}s)")
    print(f"{'=' * 70}")
    print()

    # -------------------------------------------------------------------
    # Load and process reference
    # -------------------------------------------------------------------
    print("[1] Loading reference subtitles...")
    ref_raw, _ = load_reference(movie_path)
    if not ref_raw:
        print("  No subtitle entries parsed.")
        sys.exit(1)

    ref_merged = process_through_pipeline(list(ref_raw), "Reference")
    print_duration_stats(ref_merged, "Reference")

    # Check overlaps in raw
    overlaps = sum(1 for i in range(len(ref_raw) - 1) if ref_raw[i]["end"] > ref_raw[i + 1]["start"])
    if overlaps:
        print(f"  Raw overlaps: {overlaps}")

    speech_time = sum(e["end"] - e["start"] for e in ref_raw)
    print(f"  Speech coverage: {speech_time / movie_duration * 100:.1f}%")
    print()

    if args.no_whisper:
        return

    # -------------------------------------------------------------------
    # Run whisper and process
    # -------------------------------------------------------------------
    model_path = os.path.expanduser(args.model) if args.model else None
    print("[2] Running whisper transcription...")
    hyp_raw = whisper_transcribe_segments(movie_path, model_path=model_path)
    print(f"  Raw whisper segments: {len(hyp_raw)}")
    hyp_merged = process_through_pipeline(list(hyp_raw), "Whisper")
    print_duration_stats(hyp_merged, "Whisper")
    print()

    # -------------------------------------------------------------------
    # Time-window WER (robust, segment-boundary-agnostic)
    # -------------------------------------------------------------------
    print(f"[3] Time-window comparison ({args.window:.0f}s windows)...")

    windows, overall_wer, total_words, total_errors = window_comparison(
        ref_raw, hyp_raw, args.window, movie_duration,
    )

    active_windows = [w for w in windows if w[4] > 0]  # windows with ref text
    window_wers = [w[3] for w in active_windows]

    print()
    print(f"  {'OVERALL TRANSCRIPTION ACCURACY (WINDOW)':=^60}")
    print(f"  Window size: {args.window:.0f}s | Active windows: {len(active_windows)}")
    print(f"  Overall WER: {_colored(f'{overall_wer:.1%}', 'bold')} "
          f"({total_errors} errors / {total_words} ref words)")
    print()
    if window_wers:
        perfect = sum(1 for w in window_wers if w == 0)
        good = sum(1 for w in window_wers if w <= 0.1)
        acceptable = sum(1 for w in window_wers if w <= 0.3)
        n = len(window_wers)
        print(f"  Per-window WER distribution:")
        print(f"    Mean:   {sum(window_wers)/n:.1%}")
        print(f"    Median: {percentile(window_wers, 0.5):.1%}")
        print(f"    P90:    {percentile(window_wers, 0.9):.1%}")
        print(f"    P95:    {percentile(window_wers, 0.95):.1%}")
        print()
        print(f"    Perfect  (WER=0):    {perfect:4d}/{n} ({perfect/n*100:5.1f}%)  {_bar(perfect/n)}")
        print(f"    Good     (WER<=10%): {good:4d}/{n} ({good/n*100:5.1f}%)  {_bar(good/n)}")
        print(f"    Acceptable (<=30%):  {acceptable:4d}/{n} ({acceptable/n*100:5.1f}%)  {_bar(acceptable/n)}")
        print(f"    Poor     (>30%):     {n-acceptable:4d}/{n} ({(n-acceptable)/n*100:5.1f}%)  {_bar((n-acceptable)/n)}")
        print()

    # Worst windows
    worst_windows = sorted(active_windows, key=lambda w: w[3], reverse=True)[:10]
    if worst_windows and worst_windows[0][3] > 0.3:
        print(f"  {'WORST TIME WINDOWS':=^60}")
        for w_start, ref_text, hyp_text, wer, ref_len, errors in worst_windows:
            if wer <= 0.3:
                break
            print(f"    {_ts(w_start)} - {_ts(w_start + args.window)}  "
                  f"WER {wer:.0%}  ({errors} errors / {ref_len} words)")
            print(f"      {_word_diff(ref_text[:120], hyp_text[:120])}")
            print()

    if args.show_windows:
        print(f"  {'ALL TIME WINDOWS':=^60}")
        for w_start, ref_text, hyp_text, wer, ref_len, errors in active_windows:
            marker = "" if wer <= 0.3 else _colored(f" WER={wer:.0%}", "red")
            print(f"    {_ts(w_start)}  WER {wer:.0%}{marker}  ({ref_len} words)")
            if wer > 0:
                print(f"      {_word_diff(ref_text[:140], hyp_text[:140])}")
            else:
                print(f"      {_normalize(ref_text)[:140]}")
            print()

    # -------------------------------------------------------------------
    # Segment-level alignment (merged segments)
    # -------------------------------------------------------------------
    print(f"[4] Segment-level comparison (merged)...")

    ref_segs = ref_merged
    hyp_segs = hyp_merged
    if args.max_segments > 0:
        ref_segs = ref_segs[:args.max_segments]

    alignments = align_segments(ref_segs, hyp_segs)

    matched = [(r, h, s) for r, h, s in alignments if r and h]
    ref_missed = [(r, h, s) for r, h, s in alignments if r and not h]
    hyp_extra = [(r, h, s) for r, h, s in alignments if not r and h]

    print(f"  Matched: {len(matched)} | Missed: {len(ref_missed)} | Extra: {len(hyp_extra)}")
    print()

    if not matched:
        print("  No matched segments.")
        return

    # Timing
    start_drifts = []
    end_drifts = []
    seg_wers = []
    seg_details = []

    for ref, hyp, iou_score in matched:
        s_drift = hyp["start"] - ref["start"]
        e_drift = hyp["end"] - ref["end"]
        start_drifts.append(s_drift)
        end_drifts.append(e_drift)
        wer, subs, ins, dels, ref_len = word_error_rate(ref["text"], hyp["text"])
        seg_wers.append(wer)
        seg_details.append((ref, hyp, s_drift, e_drift, wer, iou_score))

    abs_start = [abs(d) for d in start_drifts]
    abs_end = [abs(d) for d in end_drifts]

    print(f"  {'TIMING ACCURACY (MERGED SEGMENTS)':=^60}")
    print(f"  Start time drift (whisper - ref):")
    print(f"    Mean:   {sum(start_drifts)/len(start_drifts):+.3f}s  "
          f"|Mean|: {sum(abs_start)/len(abs_start):.3f}s")
    print(f"    Median: {percentile(start_drifts, 0.5):+.3f}s")
    print(f"    P95:    {percentile(abs_start, 0.95):.3f}s  "
          f"Max: {max(abs_start):.3f}s")
    print()

    within_500ms = sum(1 for d in abs_start if d <= 0.5)
    within_1s = sum(1 for d in abs_start if d <= 1.0)
    within_2s = sum(1 for d in abs_start if d <= 2.0)
    n = len(matched)
    print(f"    Within 0.5s: {within_500ms}/{n} ({within_500ms/n*100:.1f}%)  {_bar(within_500ms/n)}")
    print(f"    Within 1.0s: {within_1s}/{n} ({within_1s/n*100:.1f}%)  {_bar(within_1s/n)}")
    print(f"    Within 2.0s: {within_2s}/{n} ({within_2s/n*100:.1f}%)  {_bar(within_2s/n)}")
    print()

    print(f"  End time drift (whisper - ref):")
    print(f"    Mean:   {sum(end_drifts)/len(end_drifts):+.3f}s  "
          f"|Mean|: {sum(abs_end)/len(abs_end):.3f}s")
    print(f"    P95:    {percentile(abs_end, 0.95):.3f}s  "
          f"Max: {max(abs_end):.3f}s")
    print()

    # Segment WER
    total_sub = total_ins = total_del = total_ref = 0
    for ref, hyp, _, _, _, _ in seg_details:
        _, s, i, d, r = word_error_rate(ref["text"], hyp["text"])
        total_sub += s
        total_ins += i
        total_del += d
        total_ref += r

    seg_overall_wer = (total_sub + total_ins + total_del) / total_ref if total_ref else 0

    print(f"  {'SEGMENT WER (MERGED)':=^60}")
    print(f"  Overall: {seg_overall_wer:.1%} ({total_sub}S + {total_ins}I + {total_del}D / {total_ref} words)")
    perfect = sum(1 for w in seg_wers if w == 0)
    good = sum(1 for w in seg_wers if w <= 0.1)
    acceptable = sum(1 for w in seg_wers if w <= 0.3)
    print(f"    Perfect  (WER=0):    {perfect:4d}/{n} ({perfect/n*100:5.1f}%)  {_bar(perfect/n)}")
    print(f"    Good     (WER<=10%): {good:4d}/{n} ({good/n*100:5.1f}%)  {_bar(good/n)}")
    print(f"    Acceptable (<=30%):  {acceptable:4d}/{n} ({acceptable/n*100:5.1f}%)  {_bar(acceptable/n)}")
    print()

    # -------------------------------------------------------------------
    # Outliers
    # -------------------------------------------------------------------
    timing_outliers = [d for d in seg_details if abs(d[2]) > args.outlier_drift or abs(d[3]) > args.outlier_drift]
    wer_outliers = [d for d in seg_details if d[4] > args.outlier_wer]

    if timing_outliers:
        print(f"  {'TIMING OUTLIERS (drift > %.1fs)' % args.outlier_drift:=^60}")
        print(f"  {len(timing_outliers)} segments:")
        print()
        for ref, hyp, sd, ed, wer, _ in sorted(timing_outliers, key=lambda x: abs(x[2]), reverse=True)[:15]:
            print(f"    {_ts(ref['start'])}  start {sd:+.2f}s  end {ed:+.2f}s  WER {wer:.0%}")
            print(f"      REF: \"{ref['text'][:90]}\"")
            print(f"      HYP: \"{hyp['text'][:90]}\"")
            print()
        remaining = len(timing_outliers) - 15
        if remaining > 0:
            print(f"    ... and {remaining} more")
            print()

    if wer_outliers:
        print(f"  {'WER OUTLIERS (> %.0f%%)' % (args.outlier_wer * 100):=^60}")
        print(f"  {len(wer_outliers)} segments:")
        print()
        for ref, hyp, sd, ed, wer, _ in sorted(wer_outliers, key=lambda x: x[4], reverse=True)[:15]:
            print(f"    {_ts(ref['start'])}  WER {wer:.0%}  drift {sd:+.2f}s")
            print(f"      {_word_diff(ref['text'][:120], hyp['text'][:120])}")
            print()
        remaining = len(wer_outliers) - 15
        if remaining > 0:
            print(f"    ... and {remaining} more")
            print()

    # Missed segments
    if ref_missed:
        print(f"  {'MISSED SEGMENTS (no whisper match)':=^60}")
        print(f"  {len(ref_missed)} segments:")
        print()
        for ref, _, _ in ref_missed[:10]:
            print(f"    {_ts(ref['start'])} - {_ts(ref['end'])}  \"{ref['text'][:80]}\"")
        remaining = len(ref_missed) - 10
        if remaining > 0:
            print(f"    ... and {remaining} more")
        print()

    # -------------------------------------------------------------------
    # Show all (optional)
    # -------------------------------------------------------------------
    if args.show_all:
        print(f"  {'ALL ALIGNED SEGMENTS':=^60}")
        print()
        for ref, hyp, sd, ed, wer, iou_s in seg_details:
            flags = ""
            if wer > args.outlier_wer:
                flags += _colored(" WER", "red")
            if abs(sd) > args.outlier_drift:
                flags += _colored(" DRIFT", "yellow")
            print(f"    {_ts(ref['start'])}  drift {sd:+.2f}s  WER {wer:.0%}  IoU {iou_s:.2f}{flags}")
            if wer > 0:
                print(f"      {_word_diff(ref['text'][:120], hyp['text'][:120])}")
            else:
                print(f"      {ref['text'][:120]}")
            print()

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    print(f"{'=' * 70}")
    print(f"  SUMMARY: {filename}")
    print(f"{'=' * 70}")
    print(f"  Reference: {len(ref_raw)} raw → {len(ref_merged)} merged")
    print(f"  Whisper:   {len(hyp_raw)} raw → {len(hyp_merged)} merged")
    print(f"  Segment alignment: {len(matched)} matched, {len(ref_missed)} missed, {len(hyp_extra)} extra")
    print()
    print(f"  Window WER ({args.window:.0f}s):   {_colored(f'{overall_wer:.1%}', 'bold')}")
    print(f"  Segment WER (merged): {_colored(f'{seg_overall_wer:.1%}', 'bold')}")
    print()
    print(f"  Timing (start drift):")
    print(f"    |Mean|={sum(abs_start)/len(abs_start):.3f}s  "
          f"P95={percentile(abs_start, 0.95):.3f}s  "
          f"Within 1s={within_1s/n*100:.0f}%  Within 2s={within_2s/n*100:.0f}%")
    print()
    print(f"  Outliers: {len(timing_outliers)} timing, {len(wer_outliers)} WER")
    print(f"{'=' * 70}")
    print()


if __name__ == "__main__":
    main()
