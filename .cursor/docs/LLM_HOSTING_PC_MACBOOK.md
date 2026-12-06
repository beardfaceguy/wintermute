# Local LLM Hosting on pc-macbook — llama.cpp Benchmark & Wiring Handoff

**Target host:** `pc-macbook` · **Revised:** 2026-12-06
**Scope:** wintermute. This host's only job is serving a local LLM for wintermute's
benchmark harness (`eval/`) and talkingHead. Unblocks Vikunja **#168** (Model Benchmarking
Suite) and the baseline that **#868** (Qwen code-review SFT) is blocked on.

> **Provenance.** Benchmark figures come from two sources, marked throughout:
> **[bench]** = `llama-bench` / Metal probe output verified directly on the host.
> **[live]** = a prior agent's live `llama-server` HTTP smoke test, **reproduced here but not independently re-verified** — treat as credible but unconfirmed.
> This revision corrects three errors in the previous draft; see §6.

---

## 1. Host Hardware & Runtime Profile

| | |
|---|---|
| Device | MacBook Pro `Mac15,6` — Apple **M3 Pro** |
| CPU | 11 cores (5 performance / 6 efficiency) |
| GPU | 14 cores, `MTLGPUFamilyApple9` / Metal 4 |
| Memory | **18 GB** unified (19,327,352,832 bytes) |
| **Metal working-set ceiling** | **13.32 GiB** (14,302,248,960 bytes) |
| Single-buffer cap | **9.99 GiB** (`maxBufferLength`) |
| Memory bandwidth | 150 GB/s (vendor spec, not measured) |
| OS | macOS 27.2.1, arm64 |
| Disk free | ~132 GiB |
| Runtime | llama.cpp **1.1.1** (build 12977, commit `1579b0254`), Metal backend |
| Model | `~/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf` — 8.95 B params, **8.86 GiB** |

**Reach it at `192.168.8.5`** (`ssh pc-macbook`). Two other addresses appear in older
Vikunja notes (`.157`, `.187`); both are wrong.

### Architecture (from the model's own `config.json`)

Qwen3.5-9B is **dense** — there are no MoE fields (`num_experts` absent,
`mlp_only_layers: []`, plain `intermediate_size: 12288`). The "sparse Mixture-of-Experts"
line in the model card describes the Qwen3.5 *family*; the 9B does not use it.

It is a **hybrid attention** model: `full_attention_interval: 4`, giving exactly
**8 full-attention layers out of 32**, the rest Gated DeltaNet (linear attention).
`num_key_value_heads: 4`, `head_dim: 256`, `max_position_embeddings: 262144`.

llama.cpp supports this natively — the Metal backend compiles a dedicated
`gated_delta_net` library alongside `ssm`, `wkv` and `solve_tri`. No custom build needed. **[bench]**

### KV cache cost — derived from the above, not guessed

Only the 8 full-attention layers hold a KV cache:

```
2 (K+V) x 8 layers x 4 kv_heads x 256 head_dim x 1 byte (q8_0) = 16 KiB / token
```

| Context | KV @ q8_0 | Weights + KV | Of 13.32 GiB ceiling |
|---|---|---|---|
| 32,768 | 0.5 GiB | 9.36 GiB | 70% |
| 65,536 | 1.0 GiB | 9.86 GiB | 74% |
| **131,072** | **2.0 GiB** | **10.86 GiB** | **82%** |
| 262,144 | 4.0 GiB | 12.86 GiB | 97% — too tight |

This is roughly a fifth of a conventional 9B's KV cost, and it is the single biggest
practical advantage of this model on 18 GB.

---

## 2. Benchmark Results

### A. Raw compute (`llama-bench`)

| Test | Config | Throughput | Takeaway |
|---|---|---|---|
| `pp512` | `-ngl 99 -fa on` | **281.08 ± 0.09 t/s** | Prefill. **[bench]** |
| `tg128` | `-ngl 99 -fa on` | **15.26 ± 0.03 t/s** | Generation. **[bench]** |
| `pp512` → `pp4096` | `-fa 1` | 283.60 → 277.41 t/s | **Flat** throughput (−2%), i.e. no degradation. **[live]** |
| `tg128` @ depth 32768 | `-ctk q8_0 -ctv q8_0` | 13.86 t/s | Only −10% at full 32k; 14.13 t/s at 24k. No SSD swap. **[live]** |
| KV `q8_0`/`q8_0` | `pp2048` / `tg128` | 281.74 / 15.26 t/s | Matches `f16`/`f16` (282.12 / 15.26) at ~half the KV RAM. **[live]** |
| KV **mixed** `f16`/`q8_0` | `pp2048` | 143.65–205.93 t/s | **−27% to −49%.** Never mix. **[live]** |
| Batch `512/512` vs `2048/1024` | — | 277.41 vs 278.14 t/s | <0.35% delta; GPU saturated at default. **[live]** |

**Generation is memory-bandwidth-bound.** 15.26 t/s × 8.86 GiB ≈ 145 GB/s, which is ~97%
of the 150 GB/s spec — implausibly high, because `tie_word_embeddings: false` with
`vocab_size: 248320` means ~1.0 GiB of input embedding is *not* read per token (only one
row is). Excluding it gives ~8.4 GB/token → ~129 GB/s → **~86% of spec**, which is a
realistic figure for llama.cpp on unified memory.

**Consequence: no flag tuning will raise generation speed.** Only a smaller quant or
faster hardware will. Naive bandwidth scaling gives the upper bounds below; real gains are
sublinear, because the embedding and LM-head tensors stay near Q8 even in a Q4 file and so
do not shrink proportionally.

| Quant | Size | tg t/s |
|---|---|---|
| Q4_K_M | 5.68 GB | ~23–26 (extrapolated) |
| Q5_K_M | 6.58 GB | ~20–22 (extrapolated) |
| **Q8_0** | **8.86 GiB** | **15.26 (measured)** |

**Prefill is the real bottleneck for agent loops.** The `pp/tg` ratio is only ~18x
(30–100x on a discrete GPU), so cold prefill dominates:

| Context | Cold prefill @ 281 t/s |
|---|---|
| 8k | ~29 s |
| 32k | ~1.9 min |
| 64k | ~3.9 min |
| 128k | ~7.8 min |

Also note `has tensor = false` — *"tensor API disabled for pre-M5 and pre-A19 devices."*
The M3 Pro cannot use Metal's newer tensor path and falls back to simdgroup matmul.
Prefill is leaving performance on the table with **no software fix**.

### B. Live HTTP & agent loop **[live]**

Tested against `llama-server` with `--jinja` and OpenAI function-calling schemas:

- **Prefix cache reuse:** turn 2 reused **890 / 917** prompt tokens (97%), cutting prompt
  eval from 3,620.1 ms → 283.0 ms.
- **Serving overhead is negligible:** 15.35 t/s over HTTP/JSON/Jinja vs 15.43 t/s raw.
- **Tool calling works:** clean OpenAI `tool_calls` JSON, no parser hacks needed.
- **Thinking toggle** (`chat_template_kwargs.enable_thinking`):
  - `true` (default): emits `reasoning_content` + `tool_calls`. 7.34 s turn 1 / 3.61 s turn 2, ~52–58 completion tokens.
  - `false`: skips reasoning, emits `tool_calls` directly. 1.84 s / 1.98 s, ~27–28 tokens — **~2–4x faster** for mechanical loops.

### C. Caveat on all of the above

Every figure is a **short burst**. This is a laptop; sustained agentic load will thermally
throttle, and none of these numbers reflect that. Measure a long run before sizing SLAs.

---

## 3. Production `llama-server` Launch Command

```bash
llama-server \
  -m ~/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf \
  --alias qwen3.5-9b \
  -ngl 99 \
  -np 1 \
  -c 131072 \
  -fa on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --cache-reuse 256 \
  --jinja \
  --metrics \
  --host 127.0.0.1 \
  --port 8080
```

All flags verified present in build 12977. Changes from the previous draft:

- **`-c 32768` → `-c 131072`.** 32k used only 70% of a ceiling that was itself
  mis-stated; 128k costs 2.0 GiB of KV and still leaves ~2.4 GiB spare. The model is
  native to 262k and agent loops are exactly what long context is for.
- **`--cache-reuse 256` added.** See rule 4 — without it, every compaction event costs a
  full cold prefill.
- **`-fa 1` → `-fa on`.** `1` is accepted but the flag is now `[on|off|auto]`.
- **`--cors-origins localhost` dropped.** A browser sends `Origin` as `scheme://host:port`,
  so bare `localhost` matches nothing. Re-add as e.g. `--cors-origins http://localhost:3000`
  only if a browser client calls the server directly; irrelevant server-to-server.

---

## 4. Wiring Notes for wintermute

### 4.1 Three traps in `eval/`, all verified by reading the code

**1. Do NOT pass `--no-think`.** `run_benchmark.py:192` sets `think = False`, and
`make_backend` routes *any* non-`None` `think` to `OllamaBackend`, which talks to Ollama's
native **`/api/chat`**. llama-server does not serve that path — the run will fail outright.
The flag exists because Ollama's `/v1` layer ignores `think` (#918); that rationale does not
transfer to llama-server.

**2. Pass `--target` WITHOUT a `/v1` suffix.** `OpenAICompatBackend` builds
`base_url.rstrip("/") + "/v1"` itself. Passing `http://127.0.0.1:8080/v1` yields
`/v1/v1/chat/completions`.

```bash
python3 eval/run_benchmark.py \
  --target http://127.0.0.1:8080 \
  --model qwen3.5-9b \
  --suite intelligence --fast
```

**3. Thinking must be controlled server-side.** `OpenAICompatBackend.generate` passes only
`model`, `messages`, `max_tokens`, `temperature` — no `extra_body`, so the harness **cannot**
send `chat_template_kwargs.enable_thinking` over the OpenAI path. Options:

- **Server-side (no code change):** start llama-server with `--reasoning-budget 0`.
- **Harness change:** add `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
  to the `chat.completions.create` call, giving per-request control. This is the cleaner
  long-term fix and a natural follow-up to #918.

This matters for scoring, not just speed: #918 records reasoning models burning the entire
token budget on thinking and returning empty answers scored 0. With `--max-tokens` defaulting
to 128, **thinking left on will produce zeros on hard prompts.** Either raise `--max-tokens`
substantially or disable reasoning server-side.

### 4.2 Reaching the host

Serve on loopback (per the hardening in Vikunja #16/12) and tunnel:

```bash
ssh -N -L 8080:127.0.0.1:8080 pc-macbook
```

Then `--target http://127.0.0.1:8080` from the Linux box. Confirm the port is free on the
Mac first: `lsof -i :8080`.

### 4.3 Suites worth running

`eval/benchmarks/` holds `mmlu`, `gpqa`, `math_bench`, `gsm8k`, `arc`, `hellaswag`,
`winogrande`, `truthfulqa`, `ifeval`, `humaneval`, `mbpp`, `livecodebench`, `swebench`,
`locomo`, `or_bench`, `xstest`. Given this model's profile — strong tool-use and long
context, weak codegen — the informative runs are:

| Suite | Why |
|---|---|
| `intelligence` | The baseline #868 is blocked on. Start here with `--fast`. |
| `agentic` | Plays to the model's strength (BFCL-V4 66.1, TAU2-Bench 79.1). |
| `memory` | `locomo` — feeds the open mcp-memory recall eval (#168/14). |
| `coding` | Expect mediocre results; `livecodebench` 65.6 vendor-reported. Useful as a floor, not a selling point. |

### 4.4 Operational rules

1. **Symmetric KV cache is mandatory.** Keep `--cache-type-k` and `--cache-type-v` both
   `q8_0`. Mixing `f16`/`q8_0` costs 27–49% of prefill throughput. (Cause presumed to be an
   unfused Metal flash-attention path — a hypothesis, not established.)
2. **Single slot (`-np 1`).** Otherwise llama-server partitions the context window across
   slots and duplicates KV allocations against an 18 GB budget.
3. **Compaction invalidates the prefix cache.** Rewriting earlier history breaks the shared
   prefix, so the next turn pays a full cold prefill — ~7.8 min at 128k. `--cache-reuse 256`
   lets KV shifting salvage part of it. Prefer append-only history.
4. **Capability expectations.** Vendor-reported: strong tool calling and long context
   (BFCL-V4 66.1, TAU2-Bench 79.1, LongBench v2 55.2), **weak code generation**
   (LiveCodeBench v6 65.6 — below GPT-OSS-20B's 74.6) and weak long-horizon planning
   (DeepPlanning 18.0). Scope tasks into short, well-specified steps.
5. **Service management.** If this should start on boot, check the plist into the repo rather
   than hand-placing it in `~/Library/LaunchAgents/`. A hand-rolled
   `com.wintermute.ollama.plist` is why this host sat broken for months: plist present,
   pointing at `~/bin/ollama`, never loaded, service silently dead.
6. **Known stale reference.** `eval/model.py:14` documents
   `make_backend("http://192.168.8.157:11434", ...)` — wrong IP, and Ollama is gone from this
   host. Worth a one-line fix.

## 5. Verdict

Suitable as an **automated eval / tool-use test target**, which is this host's only job.
At 15.26 t/s a 500-token step takes ~33 s, and ~98 s with thinking enabled — a 10-step
task runs 5–16 minutes. That is fine unattended and too slow for interactive development.

---

## 6. Corrections to the previous draft

| # | Previous | Corrected |
|---|---|---|
| 1 | Metal ceiling "14,302.25 MB / ~13.97 GiB" | **13.32 GiB.** llama.cpp's "MB" is 10^6 bytes; the draft divided by 1024, treating MB as MiB. 14,302,248,960 / 2^30 = 13.32. The draft claimed 0.65 GiB of headroom that does not exist. |
| 2 | `http://127.0.0` (twice, incl. wiring rule 1) | **`http://127.0.0.1:8080/v1`** — truncated address would have been copied verbatim by an implementation agent. |
| 3 | pp512→pp4096 called "linear scaling", credited to DeltaNet | Throughput is **flat** (−2%). 4k is too short to show quadratic cost in any architecture; the **32k depth result (−10%)** is the real evidence for the hybrid design. |
| 4 | — | `--cache-reuse` was absent from the launch command while rule 4 recommended compaction, which breaks the prefix cache. Now both addressed. |
| 5 | — | Added: dense-not-MoE architecture note, config-derived KV table, `has tensor = false` limit, thermal caveat, capability expectations. |
| 6 | Framed as a daimonos handoff; wiring notes described a daimonos provider adapter and Starlark batch scripts | **Re-framed for wintermute.** §4 rewritten against the actual `eval/` harness: the `--no-think`/`/api/chat` incompatibility, the double-`/v1` trap, and the fact that thinking cannot be toggled over the OpenAI path. Starlark notes dropped as out of scope. |
