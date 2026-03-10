# ClipChat2000 — Future Vision & Feature Roadmap

A planning document for enriching ClipChat2000 with visual context, smarter clip
selection, and better conversation — while keeping ingestion fast and
hardware-friendly.

---

## Where We Are Now

**ClipChat2000** ingests ~100 films in ~20 minutes on a single machine (AMD GPU
+ Vulkan whisper.cpp). The pipeline is text-only but supports multiple modes:

```
Normal:             Video → Subtitles → Embedding (all-MiniLM 384d) + Context Embedding
                         → pgvector HNSW → Cosine search → LLM reranker → Play clip

Response Embedding: Video → Subtitles → Response Embedding (gte-Qwen2 1536d)
                         → pgvector HNSW → Direct query→clip match → Play clip

Echo:               Video → Subtitles → Embedding → Match user speech → Play next clip
```

**Infrastructure:** All inference runs locally via
[llama.cpp](https://github.com/ggml-org/llama.cpp) servers (OpenAI-compatible
API) in Docker containers. No cloud dependencies.

| Service | Model | Port | Purpose |
|---------|-------|------|---------|
| LLM server | Qwen3.5-0.8B Q8_0 | 8070 | Chat generation + reranking |
| Embedding server | all-MiniLM-L6-v2 F16 | 8071 | Dialog embeddings (384d) |
| Response embedding server | gte-Qwen2-1.5B-instruct Q8_0 | 8072 | Response embeddings (1536d) |
| STT | whisper.cpp large-v3-turbo Q5 | subprocess | Speech-to-text (Vulkan GPU) |
| Database | PostgreSQL + pgvector | 5433 | Vector search (HNSW indexes) |

Docker Compose provides three profiles: `rocm` (AMD ROCm GPU, default),
`cuda` (NVIDIA GPU via official llama.cpp CUDA image), and `vulkan` (Vulkan
fallback for any GPU vendor).

Strengths:
- Blazing fast ingestion — subtitles extracted via ffprobe/ffmpeg first, Whisper
  only as fallback
- Runs entirely local — llama.cpp + whisper.cpp + pgvector, no cloud APIs
- Works on AMD/Vulkan — no NVIDIA dependency
- Context embeddings (prev|current|next dialog) give narrative flow
- Response embeddings enable LLM-free retrieval (~17ms latency)
- LLM reranker adds humor/tone awareness (in normal mode)
- Recency penalty prevents repetition

Limitations:
- **No visual understanding** — we only know *what is said*, not *what is
  happening on screen*
- **Dialog-only clips** — we can't use reaction shots, visual gags, or wordless
  scenes
- **No emotion/mood metadata** — search is purely semantic text matching
- **No scene descriptions** — the LLM reranker has no visual context for what
  the clip actually shows

---

## What cinema-chat Tried (and What Was Expensive)

The prototype used a multi-modal pipeline with expensive cloud compute:

| Component | Model | Dim | Hardware | Cost |
|-----------|-------|-----|----------|------|
| Visual embedding | InternVL3.5-2B | 1024 | NVIDIA GPU (RunPod) | High |
| Video embedding | InternVideo2-1B | 768 | NVIDIA GPU | High |
| Text-aligned visual | CLIP ViT-B/32 | 512 | GPU/CPU | Moderate |
| Text embedding | e5-base-v2 | 768 | CPU | Low |
| Audio embedding | LAION-CLAP | 512 | GPU | Moderate (planned) |
| Scene detection | PySceneDetect | — | CPU | Low |
| Transcription | WhisperX large-v3 | — | NVIDIA GPU | High |
| Conversation LLM | GPT-4 (cloud API) | — | Cloud | $$$ |
| Scene captioning | InternVL3.5-2B chat | — | NVIDIA GPU | High |

**Per-film ingestion: >1 hour on RunPod GPU.** The main bottlenecks:
1. Running every scene through InternVL for visual embeddings (all scenes,
   multiple frames each)
2. Generating VL captions for all scenes
3. WhisperX large-v3 transcription (when no SRT exists)

cinema-chat also had a much more complex architecture: Go API + Redis queue +
Python workers + Docker containers + RunPod orchestration.

---

## Design Principles for Future Features

1. **Keep ingestion fast** — the 20-min/100-films baseline is not sacred
   but new features should be additive/optional passes, not blockers.
   speed should be maintained in the core program and considered when designing
   new features.
2. **Process less, not more** — smart sampling beats brute force. Use cheap
   signals (audio energy, scene changes, subtitle gaps) to target expensive
   processing
3. **Tiered compute** — cheap heuristics first, then small models, then big
   models only where it matters
4. **Hardware agnostic** — prefer models with GGUF/llama.cpp/ONNX support that
   run on AMD, Apple Silicon, and CPU
5. **Incremental enrichment** — new metadata should slot into the existing schema
   without requiring full re-ingestion

---

## Feature Tiers

### Tier 1: Quick Wins (Days of Work, Big Impact)

#### 1.1 — FFmpeg Audio Heuristics for Non-Dialog Clip Discovery

**Problem:** We only have dialog clips. Movies are full of great reaction shots,
visual gags, and dramatic moments with no speech.

**Approach:** During ingestion, analyze the audio track with ffmpeg to find
"interesting" non-dialog segments:

```
ffmpeg -i movie.mp4 -af silencedetect=n=-35dB:d=0.5 -f null -
```

Classify segments by audio signature:
- **Music-only** — soundtrack without dialog (emotional/atmospheric)
- **Sound effects** — sharp audio transients (action, comedy beats)
- **Silence** — dramatic pauses, tension
- **Crowd/ambient** — establishing shots, atmosphere

Store these as "non-dialog clips" with an audio_type tag. Even without visual
descriptions, these become usable once we add scene descriptions (Tier 2).

**Cost:** Zero model inference. Pure ffmpeg. Adds ~seconds per film.

**Schema addition:**
```sql
ALTER TABLE clips ADD COLUMN audio_type TEXT;  -- 'dialog', 'music', 'sfx', 'silence', 'ambient'
ALTER TABLE clips ADD COLUMN has_speech BOOLEAN DEFAULT true;
```

#### 1.2 — Scene Change Detection for Keyframe Index

**Problem:** We have no visual index at all — we don't know where scenes start
and end visually.

**Approach:** Use ffmpeg's scene detection filter to find shot boundaries:

```
ffmpeg -i movie.mp4 -vf "select='gt(scene,0.3)',showinfo" -f null -
```

This gives us a list of timestamps where the visual content changes
significantly. These become the skeleton for all future visual features.

Store one representative keyframe per scene (middle frame) as a small JPEG for
later VL processing.

**Cost:** ~10-30 seconds per film (CPU only, no model). Keyframe extraction adds
minimal disk (tiny JPEGs at 320px).

**Schema addition:**
```sql
CREATE TABLE scenes (
    id SERIAL PRIMARY KEY,
    movie_id INTEGER REFERENCES movies(id),
    start_time FLOAT NOT NULL,
    end_time FLOAT NOT NULL,
    keyframe_path TEXT,           -- path to representative JPEG
    scene_description TEXT,       -- filled later by VL model
    visual_embedding vector(512), -- filled later by CLIP/SigLIP
    mood TEXT,                    -- filled later
    UNIQUE(movie_id, start_time)
);
```

#### 1.3 — SenseVoice for Emotion Detection on Dialog Clips

**Problem:** We know what characters say but not *how* they say it. A sarcastic
"great" and an enthusiastic "great" are the same to text embeddings.

**Approach:** [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) is a
tiny speech model that gives emotion labels alongside transcription. It processes
10 seconds of audio in 70ms — 15x faster than Whisper. It detects: happy, sad,
angry, surprised, fearful, disgusted, neutral.

Run it as a second pass on existing dialog clips (we already know the
timestamps):

```python
# Extract 16kHz audio segment for each clip
# Run SenseVoice-Small → get emotion label + confidence
# Store in clips table
```

This enables emotion-aware search: when the user sounds frustrated, prefer clips
where characters sound frustrated too.

**Cost:** ~2-3 minutes for 100 films (entire library). CPU only. Tiny model.

**Schema addition:**
```sql
ALTER TABLE clips ADD COLUMN emotion TEXT;        -- 'happy', 'sad', 'angry', etc.
ALTER TABLE clips ADD COLUMN emotion_score FLOAT; -- confidence 0-1
```

#### 1.4 — Richer Reranker Context

**Problem:** The reranker currently only sees the user's text and the clip's
dialog text. It has no idea what's happening visually.

**Approach:** Even before we add VL descriptions, we can give the reranker more
context from cheap signals:

```
Someone said: "{user_said}"
You responded ideally: "{llm_response}"

Pick the best clip to play:
1. "{clip_text}" [emotion: happy] [2.3s dialog, followed by 4s music]
2. "{clip_text}" [emotion: angry] [quick one-liner, 1.5s]
3. "{clip_text}" [emotion: neutral] [part of longer conversation]

Consider: humor, emotional tone match, dramatic timing.
```

Adding emotion tags, duration info, and audio context helps the reranker make
better picks without any visual models.

**Cost:** Zero — just enriching the reranker prompt with existing metadata.

---

### Tier 2: Visual Understanding (Weeks, Transformative)

#### 2.1 — SigLIP 2 Visual Embeddings for Keyframes

**Problem:** We can't search for visual concepts ("someone shrugging", "a car
chase", "a close-up of a face").

**Approach:** [SigLIP 2](https://huggingface.co/blog/siglip2) is Google's
improved vision-text embedding model. It maps images and text into the same
vector space, enabling cross-modal search (text query → matching image).

Process the keyframes extracted in 1.2:

```python
from transformers import AutoModel, AutoProcessor
model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
# For each keyframe JPEG:
#   embed → 768-dim vector → store in scenes.visual_embedding
```

At search time, embed the LLM's response text with SigLIP's text encoder and
search both the dialog embeddings AND the visual embeddings. This lets us find
non-dialog clips that *look like* what we want to say.

**Key insight:** We only process ONE frame per scene. For a 90-minute film with
~200-400 scene changes, that's 200-400 images — not 130,000 frames.

Available model sizes:
| Model | Params | Dim | Speed |
|-------|--------|-----|-------|
| SigLIP2-base (224px) | 203M | 768 | Fast, CPU-friendly |
| SigLIP2-base (384px) | 203M | 768 | Better quality, still fast |
| SigLIP2-large | 652M | 1024 | Best quality |

**Cost:** ~1-3 minutes per 100 films (200-400 images each, batched). Runs on
CPU. SigLIP2-base is the sweet spot.

#### 2.2 — Lightweight VL Scene Descriptions (Targeted, Not Exhaustive)

**Problem:** For the reranker to understand *what's happening* in a clip, we need
text descriptions of scenes. But describing every scene is expensive.

**Approach: Describe only the scenes that matter.**

Use a tiered strategy:
1. **Non-dialog scenes** get priority — they're useless without descriptions
2. **Dialog scenes near emotional peaks** (from 1.3) get descriptions
3. **Visually distinctive scenes** (high SigLIP distance from neighbors) get
   descriptions
4. Skip bland establishing shots and static dialog coverage

This typically means describing 20-30% of scenes instead of 100%.

**Model choices (2025-2026, ranked by efficiency):**

| Model | Params | VRAM | Platform | Quality | Speed |
|-------|--------|------|----------|---------|-------|
| **SmolVLM2-500M-Video** | 500M | ~1.8GB | llama.cpp, ONNX, MLX | Good (42.2 Video-MME) | Very fast |
| **SmolVLM2-256M-Video** | 256M | <1GB | llama.cpp, ONNX, MLX | Basic | Fastest |
| **Moondream 2** | 1.8B | ~2GB | llama.cpp GGUF | Good | Fast |
| **Qwen3-VL-2B** | 2B | ~1.9GB | llama.cpp GGUF, Ollama | Very good | Slow vision* |
| **Qwen3-VL-4B** (Q4) | 4B | ~3.3GB | llama.cpp GGUF, Ollama | Very good | Moderate |
| **Gemma 3-4B-IT** | 4B | ~3GB | llama.cpp GGUF, Ollama | Very good | Moderate |
| **Qwen3-VL-8B** (Q4) | 8B | ~6GB | llama.cpp GGUF, Ollama | Excellent | Moderate |
| **MiniCPM-V 4.5** (Q4) | 8B | ~5GB | Ollama/GGUF | Excellent | Slower |

*Qwen3-VL-2B has a known vision backbone speed issue (~2.5s per forward pass).
The 4B/8B models don't exhibit this proportionally.

**Recommended:** Two-tier approach:
- **SmolVLM2-500M-Video** for bulk scene description — native video input,
  runs on CPU in ~1.8GB, specifically trained for video understanding
- **Qwen3-VL-4B Q4 GGUF** for high-quality descriptions of important scenes
  — Qwen3-VL outperforms Qwen2.5-VL across the board (85.8% MathVista, beats
  GPT-5 on visual tasks), has a simpler text-timestamp system for video, 256K
  context, and runs in llama.cpp / Ollama on any hardware

The **Filter-and-Refine** pattern (ACL 2025): use SmolVLM2-500M for a fast
first pass on all scenes, then Qwen3-VL-4B only on the 10-20% most
interesting ones. This cascade reduces compute to ~1.5% of brute-force
processing.

**Prompt for scene description:**
```
Describe this movie scene in one sentence. Focus on: what is happening, the
characters' expressions and body language, and the emotional tone. Be specific
and visual.
```

Short descriptions (~20-30 words) are enough for the reranker — we don't need
essays.

**Cost:** ~10-30 minutes per 100 films for the targeted 20-30% of scenes on
CPU/AMD GPU. Acceptable as an optional enrichment pass.

**Schema addition:**
```sql
ALTER TABLE scenes ADD COLUMN description TEXT;
ALTER TABLE scenes ADD COLUMN description_model TEXT;
```

#### 2.3 — Cross-Modal Search: Combining Text + Visual

**Problem:** How do we actually use visual embeddings alongside text embeddings
in search?

**Approach:** Weighted multi-modal fusion in the search query:

```sql
-- Find clips where dialog matches OR visuals match
SELECT c.*, s.scene_description,
  (1 - w_vis) * (c.embedding <=> $query_text_emb)
  + w_vis * COALESCE(s.visual_embedding <=> $query_visual_emb, 1.0)
  AS combined_score
FROM clips c
LEFT JOIN scenes s ON c.movie_id = s.movie_id
  AND c.start_time >= s.start_time AND c.end_time <= s.end_time
ORDER BY combined_score
LIMIT $limit;
```

The visual weight (`w_vis`) can be tuned — start at 0.2 (text-dominant) and
increase as visual data quality improves.

For non-dialog clips (no text embedding), search is purely visual. This is how
we unlock reaction shots and wordless scenes as responses.

**Cost:** Negligible runtime cost — just an extra vector comparison in the
existing pgvector query.

---

### Tier 3: Advanced Features (Months, Aspirational)

#### 3.1 — Speaker Diarization for Character-Aware Dialog

**Problem:** We don't know WHO is speaking in each clip. The same words hit
differently from a villain vs a hero.

**Approach:** [pyannote 3.0](https://github.com/pyannote/pyannote-audio) with
Silero VAD for speaker segmentation. Run as an offline enrichment pass:

1. Diarize each film → speaker labels per segment
2. Cluster speakers across the film (Speaker A, B, C...)
3. Tag each clip with its speaker cluster
4. Optionally: use VL model to associate speakers with visual appearances

This enables character-consistency in conversations — if the TV is "being" a
particular character, it can prefer that character's other lines.

**Cost:** ~5-10 minutes per film. CPU-friendly. Optional enrichment pass.

#### 3.2 — Audio Emotion Embeddings (emotion2vec)

**Problem:** SenseVoice gives categorical emotions, but we want nuanced emotional
similarity — "this clip *sounds like* that clip."

**Approach:** [emotion2vec](https://github.com/ddlBoJack/emotion2vec) produces
continuous emotion embeddings that can be used for similarity search. Store these
as an additional pgvector column and blend into the search score.

This would let us match the *tone of voice* between what the user said and how
the clip character speaks, not just the words.

**Cost:** Very fast inference. ~1-2 minutes per 100 films.

#### 3.3 — Conversation Memory & Character Arcs

**Problem:** The TV currently has no long-term memory. Each conversation starts
fresh.

**Approach:** Track conversation themes and the TV's "emotional state" across a
session:

- Build a running embedding of conversation topics
- Track which emotions/movies/characters have been drawn from
- Allow the TV to develop "moods" — start playful, drift toward melancholy if
  the conversation goes there
- Remember recurring visitors (by voice embedding similarity)

This makes the TV feel more alive — it has continuity and personality that
evolves through a conversation.

#### 3.4 — Highlight Detection for "Greatest Hits"

**Problem:** Not all clips are equally interesting. Some are flat exposition,
others are iconic moments.

**Approach:** Score clips by a combination of signals:

- Audio energy variance (dynamic = interesting)
- Emotion intensity (strong emotions = compelling)
- Visual motion/change (action = engaging)
- Music presence (soundtrack peaks often mark important moments)
- Subtitle density (rapid dialog = witty banter)

Pre-compute a "salience score" per clip and use it as a search boost. This
biases toward the most cinematic moments.

**Cost:** All signals already available from Tier 1+2 metadata. Just a scoring
formula.

#### 3.5 — Real-Time Visual Context During Playback

**Problem:** After playing a clip, the TV could use visual context from what just
played to inform its next response.

**Approach:** Capture a frame from the end of each played clip and embed it. Use
this as additional context for the next search — creating visual continuity
between clips, not just textual.

"The last thing we saw was a close-up of someone crying → find something that
responds to that visually."

---

## Implementation Roadmap

```
Phase 1: Foundation (Tier 1)                    Effort: ~1 week
├── 1.1 Audio heuristics (ffmpeg)               ~1 day
├── 1.2 Scene detection + keyframes             ~1 day
├── 1.3 SenseVoice emotion detection            ~2 days
└── 1.4 Enriched reranker prompts               ~1 day

Phase 2: Eyes Open (Tier 2)                     Effort: ~2 weeks
├── 2.1 SigLIP 2 visual embeddings              ~3 days
├── 2.2 Targeted VL scene descriptions           ~1 week
└── 2.3 Cross-modal search integration           ~3 days

Phase 3: Depth (Tier 3, pick & choose)          Effort: varies
├── 3.1 Speaker diarization                      ~1 week
├── 3.2 Audio emotion embeddings                 ~2 days
├── 3.3 Conversation memory                      ~1 week
├── 3.4 Highlight/salience scoring               ~2 days
└── 3.5 Real-time visual context                 ~3 days
```

**Phase 1** keeps the 20-minute ingestion time. All additions are either
zero-cost (ffmpeg heuristics) or fast second passes (SenseVoice at 70ms/10s).

**Phase 2** adds an optional enrichment pass. For 100 films, expect ~15-30
minutes on CPU for SigLIP + targeted VL descriptions. This can run in the
background after initial ingestion.

**Phase 3** is modular — pick what matters most for the installation.

---

## Model Shopping List

Models to evaluate, all runnable without NVIDIA:

| Purpose | Model | Size | Runtime | Notes |
|---------|-------|------|---------|-------|
| Emotion from speech | SenseVoice-Small | ~200M | ONNX/CPU | 15x faster than Whisper |
| Visual-text embeddings | SigLIP2-base | 86M (encoder) | HF/ONNX | Cross-modal search, 768d |
| Scene descriptions (fast) | SmolVLM2-500M-Video | ~1.8GB | llama.cpp/ONNX/MLX | Native video input, 42.2 Video-MME |
| Scene descriptions (quality) | Qwen3-VL-4B Q4 | ~3.3GB | llama.cpp GGUF, Ollama | Best efficiency/quality |
| Scene descriptions (tiny) | SmolVLM2-256M-Video | <1GB | llama.cpp/ONNX | Ultra-fast, basic quality |
| Emotion embeddings | emotion2vec-base | ~90M | PyTorch/CPU | Continuous emotion space |
| Speaker diarization | pyannote 3.0 | ~100M | PyTorch/CPU | Speaker segmentation |
| Chat + reranker | Qwen3.5-0.8B Q8_0 | 800M | llama.cpp GGUF | Already in use |
| Response embeddings | gte-Qwen2-1.5B-instruct Q8_0 | 1.5B | llama.cpp GGUF | Already in use |
| Dialog embeddings | all-MiniLM-L6-v2 F16 | ~23M | llama.cpp GGUF | Already in use |
| STT | whisper.cpp large-v3-turbo Q5 | ~800M | Vulkan/CPU | Already in use |

Total additional disk: ~5-6GB for all new models.

**llama.cpp multimodal support** (as of 2025-2026): The `libmtmd` library in
llama.cpp now supports vision input for: SmolVLM2 (256M/500M/2.2B + video
variants), Qwen2.5-VL (3B/7B), Qwen3-VL (2B+), Gemma 3, Moondream2,
InternVL 2.5/3, and others. This means all recommended models run on AMD,
Apple Silicon, Intel, and CPU-only — no NVIDIA lock-in.

---

## Key Insight: The Pyramid of Processing

```
                 /\
                /VL\         ← Expensive: 20-30% of scenes
               /desc\           Qwen3-VL-4B, targeted
              /------\
             / SigLIP \      ← Moderate: 1 frame per scene
            / embeddings\       200-400 images per film
           /------------\
          / SenseVoice    \  ← Cheap: all dialog clips
         / emotion labels   \   70ms per 10s of audio
        /-------------------\
       / FFmpeg heuristics    \ ← Free: audio analysis
      / scene detect, silence  \   CPU, seconds per film
     /-------------------------\
    / Subtitle extraction        \ ← Already doing this
   / text embeddings, context     \   The current pipeline
  /-------------------------------\
```

Each layer builds on the one below. We never process more than we need. The
expensive VL model only touches scenes that our cheap heuristics flagged as
interesting or that lack text descriptions.

---

## What This Unlocks

With all tiers implemented, the reranker prompt becomes:

```
Someone said: "I'm having a terrible day"
You want to respond: "tell me about it"
Your mood: melancholy (3 turns in)

Pick the best clip:
1. "Tell me about it." [sad, 2.1s] Scene: close-up of woman at rainy window
2. "You think YOU'VE got problems?" [angry, 3.4s] Scene: man slamming desk
3. [no dialog, 4.2s] Scene: character slowly nodding with sympathetic expression
4. "There, there." [neutral, 1.8s] Scene: two people sitting on park bench

Consider: humor, emotional resonance, visual expressiveness, dramatic timing.
```

Option 3 — a wordless empathetic nod — is now findable and selectable. That's
the kind of response that makes ClipChat2000 feel truly alive.

---

## References

### Models
- [SmolVLM2 — Video Understanding on Every Device](https://huggingface.co/blog/smolvlm2) — 256M/500M video-native VLMs
- [SmolVLM — Small Yet Mighty](https://huggingface.co/blog/smolvlm) — HuggingFace's tiny VLM family
- [Moondream](https://github.com/vikhyat/moondream) — 1.8B VLM for edge devices
- [Qwen3-VL on Ollama](https://ollama.com/library/qwen3-vl) — 2B/4B/8B/32B, run locally
- [Qwen3-VL GitHub](https://github.com/QwenLM/Qwen3-VL) — beats GPT-5 on visual benchmarks, 256K context
- [MiniCPM-V 4.5](https://github.com/OpenBMB/MiniCPM-o) — phone-capable multimodal
- [SigLIP 2](https://huggingface.co/blog/siglip2) — multilingual vision-language encoders
- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) — emotion + STT, 15x Whisper speed
- [emotion2vec](https://github.com/ddlBoJack/emotion2vec) — speech emotion embeddings
- [pyannote-audio](https://github.com/pyannote/pyannote-audio) — speaker diarization

### Techniques
- [Scene Detection & Keyframe Extraction (2025)](https://arxiv.org/html/2506.00667v1) — adaptive strategies at scale
- [Filter-And-Refine Cascade (ACL 2025)](https://aclanthology.org/2025.acl-industry.62/) — 1.5% compute cost
- [Efficient Video Sampling: Pruning Temporally Redundant Tokens](https://arxiv.org/abs/2510.14624) — 4x speedup
- [KVTP: Keyframe-oriented Vision Token Pruning](https://arxiv.org/abs/2503.10742) — 80% token reduction
- [Venus: Threshold-driven Progressive Video Sampling](https://arxiv.org/html/2512.07344) — 131x speedup

### Infrastructure
- [llama.cpp Multimodal Docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) — libmtmd vision support
- [Qwen2.5-VL on CPU via llama.cpp](https://dev.to/mrzaizai2k/run-qwen2-vl-on-cpu-using-gguf-model-llamacpp-bli)
- [VLMs — Better, Faster, Stronger (HuggingFace)](https://huggingface.co/blog/vlms-2025) — 2025 landscape overview
- [Best Local VLMs (Roboflow)](https://blog.roboflow.com/local-vision-language-models/) — practical comparison
- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — Python scene detection
