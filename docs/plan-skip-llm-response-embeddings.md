# Plan: Response Embeddings — Skip the LLM Generation Step

> **Status: Implemented.** The approach was validated and shipped. The final
> implementation uses **gte-Qwen2-1.5B-instruct** (1536d) instead of the
> originally proposed Qwen3.5-0.8B (1024d), as the purpose-built retrieval
> model with instruction-following produced better results than repurposing a
> generative model's hidden states. Toggle with `RESPONSE_EMBEDDING_ENABLED=true`.
> See `config.py`, `llm.py`, `search.py`, and `docker-compose.yml` for the
> implementation.

## The Problem

The current pipeline has a "telephone game" problem. User speech goes through two semantic jumps before finding a clip:

1. User input -> LLM generates a "witty quote" (semantic jump 1)
2. Quote -> embedding -> vector search finds a clip (semantic jump 2)

Each hop loses fidelity to the original intent. The system is essentially doing HyDE (Hypothetical Document Embedding) — generating a hypothetical answer, embedding it, then searching. We want to skip the generation step entirely.

```
CURRENT:  user speech -> [LLM] -> quote -> [embed] -> [search] -> clip
                          ^ drift              ^ drift

PROPOSED: user speech -> [embed with chat template] -> [search] -> clip
                                   ^ one hop, response-aware
```

## The Core Insight

A decoder-only LLM (like Qwen3.5-0.8B) is fundamentally a "what comes next" predictor. When you feed it a chat history ending with `<|im_start|>assistant\n`, the hidden state at that final token encodes "what the assistant should say here" — a response vector, not a similarity vector.

If we use the **same model** to embed both the clips (at ingest) and the query (at runtime), they live in the same vector space. The trick is **asymmetric formatting**:

- **Clips at ingest:** embed raw subtitle text -> "what this clip says"
- **Query at runtime:** embed full chat template ending at assistant turn -> "what should come next"

The model already knows how to predict responses. We format the input so the embedding captures "what would you say here?" rather than "what does this text mean?"

## How It Works

### Asymmetric Embedding Setup

We run **one Qwen3.5-0.8B** embedding server with `--pooling last --embedding`. Both ingest and runtime hit the same server, but with different input formatting.

**Clip embedding (ingest):**
```
Just the raw text: "After all, tomorrow is another day."
```
With last-token pooling, this produces a vector representing "this is what this text says / what comes in this vicinity."

**Query embedding (runtime):**
```
<|im_start|>system
You are a sentient TV trying its best to express while limited to talk in witty movie character quotes...
<|im_end|>
<|im_start|>user
I had a really long day at work
<|im_end|>
<|im_start|>assistant
```
With last-token pooling, the embedding at the final token encodes "what the assistant would say next" — a response prediction vector. Cosine search against clip embeddings finds the clip whose content is closest to what the model would generate.

### The Pooling Subtlety

This **only works with last-token pooling**, not mean pooling:

| Pooling | What it captures | Use case |
|---------|-----------------|----------|
| `mean`  | Average of all token positions — "what is this text about" | Symmetric similarity (current all-MiniLM setup) |
| `last`  | Hidden state at final token — "what comes next" | Asymmetric response prediction (this proposal) |

llama-server supports this: `--pooling last --embedding`

**Open question:** Should clip embeddings also use last-token pooling, or mean? With last-token, a clip like "After all, tomorrow is another day" gets embedded at its final token, which may capture "what would follow this line" rather than "what this line is about." For our use case, last-token on both sides could actually work — the query's "what should be said" and the clip's content may still align in the shared vector space because the model encodes semantic content at every position. But mean pooling for clips might give a more stable "content summary" vector. **The validation script should test both.**

## Verified Technical Details

### Model: Qwen3.5-0.8B

- **Embedding dimension: 1024** (verified from `qwen35.embedding_length` in GGUF metadata)
- Chat template: `<|im_start|>/<|im_end|>` format (same as Qwen2.5)
- GGUF: `~/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf` (774 MB, already downloaded)
- Running on GPU via `kyuz0/amd-strix-halo-toolboxes:rocm-6.4.4` container

### llama-server Embedding Config

```bash
llama-server \
  --host 0.0.0.0 --port 8072 \
  -m /mnt/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf \
  -ngl 999 --no-mmap -c 4096 \
  --embedding --pooling last
```

Note: a model loaded with `--embedding` cannot serve chat completions. So we need the response-embedding server as a **third container** alongside the existing chat and minilm-embed servers. Alternatively, if validation passes, it replaces both — the chat server is no longer needed and the minilm embed server is replaced by this one.

### API

```bash
# Embed a clip (ingest)
curl http://localhost:8072/v1/embeddings \
  -d '{"input": "After all, tomorrow is another day."}'

# Embed a query (runtime)
curl http://localhost:8072/v1/embeddings \
  -d '{"input": "<|im_start|>system\nYou are a sentient TV...\n<|im_end|>\n<|im_start|>user\nI had a long day\n<|im_end|>\n<|im_start|>assistant\n"}'
```

Both return 1024-dim vectors. Cosine distance between them should rank good responses higher than random clips.

## Migration Path

### Database Changes

```sql
-- Add new column (don't drop the old one yet)
ALTER TABLE clips ADD COLUMN response_embedding vector(1024);

-- After re-ingestion, build HNSW index
CREATE INDEX ON clips USING hnsw (response_embedding vector_cosine_ops);

-- Old columns (embedding, context_embedding) stay as-is for rollback
```

### Re-ingestion

Modify `ingest.py` to embed clips via the new server into `response_embedding`. The existing `embedding` column (384-dim, all-MiniLM) remains untouched for rollback. Re-ingestion takes ~20 minutes for ~100 films.

### Runtime

In `server.py`, the pipeline becomes:

1. STT -> user text
2. Format as chat template string
3. Embed via response-embedding server (last-token pooling)
4. Vector search against `clips.response_embedding`
5. Play clip

Steps 2-4 replace the current LLM call + embed + search + rerank — four steps become one embedding + one search.

### Config

```
RESPONSE_EMBEDDING_URL=http://localhost:8072   # new server
RESPONSE_EMBEDDING_ENABLED=true                # toggle for A/B testing
```

## Caveats and Risks

1. **Cross-subspace distance.** The query embedding (chat-template formatted, directional) and clip embedding (raw text) live in slightly different "subspaces" of the same model's vector space. Cosine distance may not rank as cleanly across these subspaces as within a symmetric setup. This is the primary risk — the validation script must test this.

2. **Last-token pooling on short clips.** Very short clips (2-3 words) may produce noisy embeddings since there are few tokens for the model to build context from. The current all-MiniLM handles short texts well because it's trained for it.

3. **No reranking.** The current pipeline uses LLM-based reranking as a final quality filter. This approach has only vector distance — no second opinion. If top-1 accuracy is poor, we may need to keep a lightweight reranker.

4. **Larger vectors.** 1024-dim vs 384-dim means ~2.7x more storage and slightly slower HNSW search. With the current dataset size this is negligible, but worth noting.

5. **Single model dependency.** Both ingest and runtime depend on Qwen3.5-0.8B. If we swap models later, everything needs re-embedding. The current setup (separate embed model) is more modular.

## Validation Plan

Before committing to re-ingestion, run `test_response_embeddings.py`:

1. Spin up a temporary Qwen3.5 embedding server with `--pooling last`
2. Pick 10-15 (user_input, good_clip_response) pairs by hand
3. For each pair, embed the user input as a chat-template query and the clip as raw text
4. Compute cosine distances — are good responses closer than random clips?
5. Compare against the current all-MiniLM baseline (embed user input and clip as plain text)
6. Test both pooling modes for clips (last-token vs mean) to find the better one

If good responses consistently rank in the top 5-10 out of a random sample of 100+ clips, the approach is viable.

## Key Files

| File | Current role | What changes |
|------|-------------|--------------|
| `server.py:197-269` | Pipeline: STT -> LLM -> embed -> search -> rerank -> play | Remove LLM + rerank, format query as chat template, embed + search |
| `llm.py:22-55` | `chat()` — LLM generation | Unused in new pipeline (kept for normal mode toggle) |
| `llm.py:60-84` | `embed()` / `embed_one()` — embedding via all-MiniLM server | Add `response_embed_one()` using new server |
| `search.py:64-190` | `find_nearest_clip()` — vector search | Add option to search `response_embedding` column |
| `ingest.py` | Embeds clips with all-MiniLM at ingest | Add response-embedding pass with Qwen3.5 |
| `config.py` | Model and dimension config | Add `RESPONSE_EMBEDDING_URL`, `RESPONSE_EMBEDDING_ENABLED` |
| `schema.sql` | pgvector schema | Add `response_embedding vector(1024)` column |
| `docker-compose.yml` | LLM + embed containers | Add response-embedding container |

## Implementation Order

1. **Validate first** — write and run `test_response_embeddings.py`
2. **If promising** — add the response-embedding container and `response_embed_one()` function
3. **Re-ingest** — add `response_embedding` column, embed all clips with Qwen3.5
4. **Wire up** — new pipeline path in `server.py` behind `RESPONSE_EMBEDDING_ENABLED` toggle
5. **A/B test** — compare all three modes via dashboard:
   - Current: STT -> LLM -> embed -> search -> rerank -> play
   - Echo mode: STT -> embed user speech -> search -> play next clip
   - Response embeddings: STT -> chat-template embed -> search -> play

## Background Reading

- **HyDE** (Hypothetical Document Embedding, Gao et al. 2022) — the current system is essentially HyDE: generate a hypothetical answer, embed it, search. We're trying to skip the generation step.
- **Asymmetric retrieval** (E5, MS MARCO) — models trained with explicit query/passage distinction. Related approach but uses purpose-built models rather than repurposing a generative model's hidden states.
- **LLM2Vec** (BehnamGhader et al. 2024) — converts decoder-only LLMs into text encoders. Validates that decoder hidden states contain rich semantic information usable for retrieval.
