#!/usr/bin/env python3
"""
ClipChat2000 — Main WebSocket Server.

Two concurrent tasks per connection:
  1. audio_processor — VAD → state transitions
  2. run_pipeline    — STT → LLM → embed → search → play
"""

import asyncio
import logging
import re
import time
from urllib.parse import quote

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import config
from vad import init_vad, VADState
from stt import transcribe
from llm import chat, embed_one, response_embed_query, rerank_clips
from search import init_pool, close_pool, find_nearest_clip, find_nearest_clip_response, find_next_clip, count_clips, clip_stats, mark_clip_played
from state_machine import State, ClipStateMachine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f300-\U0001f5ff"  # symbols & pictographs
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f1e0-\U0001f1ff"  # flags
    "\U00002702-\U000027b0"  # dingbats
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"             # zero-width joiner
    "\U00002600-\U000026ff"  # misc symbols
    "\U0001f900-\U0001f9ff"  # supplemental symbols
    "\U0001fa00-\U0001fa6f"  # chess symbols
    "\U0001fa70-\U0001faff"  # symbols extended-A
    "]+",
)


def _strip_emojis(text: str) -> str:
    """Remove emoji characters from text before embedding."""
    return _EMOJI_RE.sub("", text).strip()


app = FastAPI(title="ClipChat2000")
app.mount("/videos", StaticFiles(directory=config.VIDEO_DIR), name="videos")

# --- Dashboard ---
dashboard_clients: set[WebSocket] = set()
server_start_time: float = time.monotonic()


async def broadcast_to_dashboards(msg: dict) -> None:
    """Send a JSON message to all connected dashboard clients."""
    dead = set()
    for client in dashboard_clients:
        try:
            await client.send_json(msg)
        except Exception:
            dead.add(client)
    dashboard_clients.difference_update(dead)


@app.on_event("startup")
async def startup():
    init_vad()
    await init_pool()

    n = await count_clips()
    logger.info("Clips: %d", n)

    logger.info("Server ready on %s:%d", config.SERVER_HOST, config.SERVER_PORT)


@app.on_event("shutdown")
async def shutdown():
    await close_pool()


@app.get("/health")
async def health():
    uptime = round(time.monotonic() - server_start_time, 1)
    return JSONResponse({
        "status": "ok",
        "uptime_secs": uptime,
        "dashboard_clients": len(dashboard_clients),
    })


@app.get("/api/stats")
async def api_stats():
    stats = await clip_stats()
    return JSONResponse(stats)


_WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks.", "thanks for watching.",
    "thanks for watching", "thank you for watching.",
    "thank you for watching", "thanks for listening.",
    "thank you so much.", "thank you very much.",
    "you", "you.",
    "the end.", "subtitle by",
}


def _is_whisper_hallucination(text: str) -> bool:
    """Check if transcription is a known Whisper hallucination."""
    return text.strip().lower().rstrip("!") in _WHISPER_HALLUCINATIONS


async def audio_processor(ws: WebSocket, sm: ClipStateMachine, speech_queue: asyncio.Queue):
    """
    Receives audio, runs VAD, triggers state transitions.
    On speech_ended, puts PCM into speech_queue for pipeline processing.
    """
    vad = VADState()

    try:
        while True:
            data = await ws.receive_bytes()

            # During RESPONDING, raise VAD threshold to avoid speaker feedback
            if sm.state == State.RESPONDING:
                vad.threshold = config.VAD_RESPONDING_THRESHOLD
            else:
                vad.threshold = config.VAD_THRESHOLD

            speech_started, speech_ended = vad.process_chunk(data)

            if speech_started:
                await sm.speech_started()
                msg = {"type": "status", "message": "listening", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)

            if speech_ended:
                pcm = vad.get_speech_audio()
                if pcm and len(pcm) > 0:
                    await sm.speech_ended()
                    msg = {"type": "status", "message": "thinking", "state": sm.state.value}
                    await broadcast_to_dashboards(msg)
                    await speech_queue.put(pcm)

    except WebSocketDisconnect:
        raise
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("audio_processor error")
        raise


async def run_pipeline(
    ws: WebSocket,
    sm: ClipStateMachine,
    speech_queue: asyncio.Queue,
    history: list[dict],
):
    """
    Pipeline task: waits for speech audio, runs STT → LLM → embed → search.
    Sends play command directly to the client.
    """
    try:
        while True:
            pcm = await speech_queue.get()
            t_start = time.monotonic()

            # 1. Transcribe
            msg = {"type": "status", "message": "transcribing", "state": sm.state.value}
            await ws.send_json(msg)
            await broadcast_to_dashboards(msg)
            text = await asyncio.to_thread(transcribe, pcm)

            if not text or len(text.strip()) < 2 or _is_whisper_hallucination(text):
                logger.info("Rejected transcription: \"%s\"", text or "")
                if sm.state == State.THINKING:
                    await sm.transition(State.IDLE)
                    await broadcast_to_dashboards({"type": "status", "message": "idle", "state": "idle"})
                continue

            t_stt = time.monotonic()
            msg = {"type": "transcript", "text": text, "state": sm.state.value}
            await ws.send_json(msg)
            await broadcast_to_dashboards(msg)

            if config.RESPONSE_EMBEDDING_ENABLED:
                # Response embedding mode: query→clip via gte-Qwen2 (no LLM)
                msg = {"type": "status", "message": "searching", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)

                embedding = await asyncio.to_thread(response_embed_query, _strip_emojis(text))
                t_llm = t_stt  # no LLM step
                t_embed = time.monotonic()

                results = await find_nearest_clip_response(embedding, limit=1)
                t_search = time.monotonic()

                clip = None
                response_content = ""
                if results:
                    matched = results[0]
                    response_content = matched.get("text", "")
                    next_clip = await find_next_clip(matched["id"])
                    clip = next_clip if next_clip else matched

                t_rerank = time.monotonic()
            elif config.ECHO_MODE:
                # Echo mode: embed user speech, find nearest clip, play the NEXT line
                msg = {"type": "status", "message": "searching", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)

                embedding = await asyncio.to_thread(embed_one, _strip_emojis(text))
                t_llm = t_stt  # no LLM step
                t_embed = time.monotonic()

                results = await find_nearest_clip(embedding, limit=1)
                t_search = time.monotonic()

                clip = None
                response_content = ""
                if results:
                    matched = results[0]
                    response_content = matched.get("text", "")
                    next_clip = await find_next_clip(matched["id"])
                    clip = next_clip if next_clip else matched

                t_rerank = time.monotonic()
            else:
                # Normal mode: LLM → embed → search → rerank

                # 2. LLM response
                msg = {"type": "status", "message": "thinking", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)
                response_content = (await asyncio.to_thread(chat, text, history)).strip()
                t_llm = time.monotonic()

                msg = {"type": "llm_response", "text": response_content, "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)

                # 3. Embed the response (+ optional conversation context embedding)
                msg = {"type": "status", "message": "searching", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)
                embed_text = _strip_emojis(response_content)
                embedding = await asyncio.to_thread(embed_one, embed_text)

                context_emb = None
                if config.CONTEXT_EMBEDDING_ENABLED and history:
                    recent = history[-(config.CONVERSATION_CONTEXT_TURNS * 2):]
                    context_parts = [f"{m['role']}: {m['content']}" for m in recent]
                    context_parts.append(f"assistant: {response_content}")
                    context_str = " | ".join(context_parts)
                    context_emb = await asyncio.to_thread(embed_one, context_str)

                t_embed = time.monotonic()

                # 4. Search for matching clip
                results = await find_nearest_clip(
                    embedding,
                    context_embedding=context_emb,
                    context_weight=config.CONTEXT_EMBEDDING_WEIGHT,
                    limit=config.RERANK_CANDIDATES if config.RERANK_ENABLED else config.SEARCH_LIMIT,
                )
                t_search = time.monotonic()

                if not results:
                    clip = None
                elif config.RERANK_ENABLED and len(results) > 1:
                    msg = {"type": "status", "message": "reranking", "state": sm.state.value}
                    await ws.send_json(msg)
                    await broadcast_to_dashboards(msg)
                    best_idx = await asyncio.to_thread(rerank_clips, text, response_content, results)
                    clip = results[best_idx]
                else:
                    clip = results[0]
                t_rerank = time.monotonic()

            if not clip:
                logger.warning("No clips found for response")
                msg = {"type": "status", "message": "no clips found", "state": sm.state.value}
                await ws.send_json(msg)
                await broadcast_to_dashboards(msg)
                if sm.state == State.THINKING:
                    await sm.transition(State.IDLE)
                    await broadcast_to_dashboards({"type": "status", "message": "idle", "state": "idle"})
                continue

            await mark_clip_played(clip["id"])

            # 5. Update conversation history (use actual clip text, not LLM response)
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": clip["text"] or response_content})
            if len(history) > 6:
                del history[:-6]

            # 6. Send play command
            await sm.response_ready()
            clip_duration = clip["end"] - clip["start"]
            video_url = f"{config.VIDEO_BASE_URL}/{quote(clip['filename'])}"

            play_msg = {
                "type": "play",
                "video_path": video_url,
                "start": clip["start"],
                "end": clip["end"],
                "transcript": text,
                "subtitle": clip["text"],
                "movie": clip["title"],
                "llm_response": response_content,
                "state": sm.state.value,
                "scores": {
                    "distance": clip.get("distance"),
                    "ctx_distance": clip.get("ctx_distance"),
                    "combined_distance": clip.get("combined_distance"),
                },
            }
            await ws.send_json(play_msg)
            await broadcast_to_dashboards(play_msg)

            # Wait for clip to finish, then return to idle
            try:
                await asyncio.wait_for(
                    sm.wait_for_state_change(),
                    timeout=clip_duration + 0.5,
                )
                # Interrupted by speech — loop back
            except asyncio.TimeoutError:
                # Clip finished naturally
                await sm.clip_ended()
                await broadcast_to_dashboards({"type": "status", "message": "idle", "state": sm.state.value})

            # 7. Send timing info
            rerank_secs = round(t_rerank - t_search, 2)
            t_total = t_rerank - t_start
            timing_msg = {
                "type": "timing",
                "total_secs": round(t_total, 2),
                "stt_secs": round(t_stt - t_start, 2),
                "llm_secs": round(t_llm - t_stt, 2),
                "embed_secs": round(t_embed - t_llm, 2),
                "search_secs": round(t_search - t_embed, 2),
                "rerank_secs": rerank_secs,
                "clip_duration": round(clip_duration, 2),
                "state": sm.state.value,
            }
            await ws.send_json(timing_msg)
            await broadcast_to_dashboards(timing_msg)

            logger.info(
                "Pipeline: %.2fs total (stt=%.2f, llm=%.2f, embed=%.2f, search=%.2f, rerank=%.2f) → clip %.1fs",
                t_total,
                t_stt - t_start, t_llm - t_stt,
                t_embed - t_llm, t_search - t_embed, rerank_secs,
                clip_duration,
            )

    except asyncio.CancelledError:
        raise
    except WebSocketDisconnect:
        raise
    except Exception:
        logger.exception("run_pipeline error")
        raise


@app.websocket("/ws/audio")
async def audio_ws(ws: WebSocket):
    await ws.accept()
    logger.info("Client connected")

    sm = ClipStateMachine()
    history: list[dict] = []
    speech_queue: asyncio.Queue = asyncio.Queue()

    tasks = [
        asyncio.create_task(audio_processor(ws, sm, speech_queue)),
        asyncio.create_task(run_pipeline(ws, sm, speech_queue, history)),
    ]

    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

        for task in done:
            if task.exception() and not isinstance(task.exception(), (WebSocketDisconnect, asyncio.CancelledError)):
                logger.exception("Task failed", exc_info=task.exception())

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception:
        logger.exception("WebSocket error")
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("Client session cleaned up")


@app.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket):
    await ws.accept()
    dashboard_clients.add(ws)
    logger.info("Dashboard client connected (%d total)", len(dashboard_clients))
    try:
        uptime = round(time.monotonic() - server_start_time, 1)
        await ws.send_json({"type": "status", "message": "connected", "state": "idle", "uptime_secs": uptime})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        dashboard_clients.discard(ws)
        logger.info("Dashboard client disconnected (%d remaining)", len(dashboard_clients))


app.mount("/", StaticFiles(directory="dashboard", html=True), name="dashboard")


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        log_level="info",
    )
