# colibri on llm-host: test results and comparison with Ollama's llama.cpp

**Target host:** `llm-host` · **Tested:** 2026-12-23/24 (v2.4.0), 2026-12-28/29 (v2.5.0) · **Vikunja:** #1805
**Scope:** whether [colibri](https://github.com/JustVugg/colibri), an engine that streams
mixture-of-experts (MoE) weights from RAM and SSD, can run models on llm-host that are too big for
its 8 GB card, and how it compares with the llama.cpp engine that Ollama already ships.

> **Provenance.** All figures were measured on llm-host in this session with one streaming
> benchmark client (`/v1/chat/completions`, `stream: true`, temperature 0, 256 new tokens).
> "Decode" is tokens per second after the first token. "Prefill" is prompt tokens divided by the
> time to the first token. Repeating a prompt hits each engine's prompt cache, so prefill is
> quoted only for first requests. Each run happened once unless a table says otherwise, so treat
> differences under about 10% as noise.
>
> Section 2 holds the v2.4.0 results of 24 December. Section 3 holds the v2.5.0 results, and its
> conclusions replace those of section 2 where they differ.

---

## 1. Host and software

| | |
|---|---|
| CPU | AMD Ryzen 9 5900X, 12 cores / 24 threads, AVX2, no AVX-512 |
| RAM | 62 GiB (+ zram swap) |
| GPU | NVIDIA RTX 2080 SUPER, 8 GB, **compute capability 7.5 (Turing)**, driver 620.85.02 |
| Disk | WD SN850X NVMe |
| OS | CachyOS (Arch), kernel 7.4.0-1-cachyos-server |
| Toolchain | CUDA 13.5 in `/opt/cuda`, gcc 16.2.1, Python 3.14 |
| colibri | v2.4.0, main `3f367b9` (2026-12-06), in `~/colibri`; v2.5.0 `250de8ce`, in `~/colibri-2.5` (the default since 2026-12-28) |
| llama.cpp | the build Ollama 0.40.25 ships at `/usr/lib/ollama/llama-server` (commit `22089e2be`) |
| Baseline | Ollama `qwen3:8b`, fully on the GPU, 77–78 tok/s (`llm-check`) |

Packages added for this test (no `-Syu`): `bc vulkan-icd-loader vulkan-headers shaderc vulkan-tools`
(+ `glslang` as a dependency). They are not in `os_image` yet.

---

## 2. Results on v2.4.0 (2026-12-24)

### Qwen3.6-35B-A3B (fits in RAM; about 3B parameters active per token)

| Engine / mode | Weights | Decode | Prefill (2.6k tokens) | VRAM | Output |
|---|---|---|---|---|---|
| colibri, CUDA (default) | colibri int4 gs64, 23.1 GB | 48–81 | — | 7.5 GB | **garbage** |
| colibri, CUDA, `COLI_CUDA_CHAIN=0` | same | 21–23 | 41 | 6.6 GB | correct |
| **colibri, Vulkan** | same | **53–67** | **462** | 7.0–7.5 GB | correct |
| llama.cpp, `--cpu-moe` (all experts in RAM) | unsloth UD-Q4_K_M, 22.1 GB | 40 | 345 | 3.1 GB | correct |
| llama.cpp, `--n-cpu-moe 32` (8 of 40 layers' experts on the GPU) | same | 45–46 | 411 | 6.9 GB | correct |

Context: colibri 131072 (its default), llama.cpp 16384. The comparison is therefore not exact.

### Qwen3.8-Flash-Next UD-IQ3_XXS (82 GB file, bigger than RAM)

The same unsloth GGUF on disk served both engines. Context: colibri 65536 (its default),
llama.cpp 16384. The comparison is therefore not exact.

| Engine | Cold start to ready | Decode | Prefill (2.7k tokens) | VRAM |
|---|---|---|---|---|
| colibri, Vulkan | 59 s (52 GB read) | 12–17 | 55 | 7.7 GB |
| **llama.cpp, `--cpu-moe`** (mmap) | **12 s** (55 GB read) | **22** | **153** | 5.9 GB |

Both engines gave the same opening text at temperature 0. Once loaded, each request read only
0.03–3.4 GB from the SSD, because the experts in use stay in RAM.

### Takeaways

- **This card needs colibri's Vulkan backend.** On Turing with CUDA 13.5, colibri's CUDA "chain"
  (the mode that runs every layer on the GPU) gives incoherent output from the first token. Turning
  the chain off makes CUDA correct but the slowest option.
- **On a model that fits in RAM, colibri + Vulkan wins**: about 15–45% faster decode and about 12%
  faster prefill than llama.cpp's best split.
- **On a model bigger than RAM, llama.cpp wins clearly**: about 1.3–1.8x faster decode, 2.8x
  faster prefill, and a 5x faster cold start.
- **llama.cpp needs no extra build or packages.** It is already installed with Ollama. colibri
  needed a custom build, extra packages, and environment settings that are easy to get wrong
  (§4).
- For a 35B MoE model next to Daimonos, the llama.cpp route is the simpler and more robust
  option. Section 3 has the recheck on v2.5.0 and with the CUDA fix.

---

## 3. Results on v2.5.0 (2026-12-28/29)

### Qwen3.6-35B-A3B

Temperature 0, 256 new tokens, one run each. "Long" is a prompt of about 2.6k tokens.

| Version / mode | Context | Decode, short / long | Prefill, long | Output |
|---|---|---|---|---|
| v2.5.0, CUDA (default) | 32768 (default) | not meaningful | not meaningful | **garbage** |
| v2.5.0, CUDA, `COLI_CUDA_CHAIN=0` | 32768 (default) | 22.2 / 20.3 | 38 | correct |
| v2.5.0, Vulkan | 262144 (default) | 39.4 / 30.9 | 209 | correct |
| **v2.5.0, Vulkan** | **131072** | **57.8 / 51.7** | **453** | correct |
| v2.5.0, Vulkan | 32768 | 69.5 / 60.1 | 348 | correct |
| v2.4.0, Vulkan (control) | 131072 (default) | 63.4 / 52.0 | 456 | correct |
| v2.4.0, Vulkan (control) | 32768 | 68.7 / 59.1 | 481 | correct |

On Vulkan, v2.5.0 doubles the default context of this model to 262144. On this 8 GB card, that leaves no
room for experts in VRAM. Pass `--ctx 131072` or lower. At equal context, v2.5.0 is not faster
than v2.4.0 on this model.

### Qwen3.8-Flash-Next (82 GB): v2.4.0 against v2.5.0

Both versions ran on Vulkan. Each version had three fresh starts per context size, in alternating
order. The page cache was dropped before each start. Ranges cover the three runs.

| Measure (tok/s) | v2.4.0, ctx 65536 | v2.5.0, ctx 65536 | v2.4.0, ctx 131072 | v2.5.0, ctx 131072 |
|---|---|---|---|---|
| Decode, short prompt | 16.8–17.0 | 18.5–18.6 | 16.8–17.1 | 18.3–18.7 |
| Decode, 2.7k prompt | 14.1–14.2 | 18.4–18.7 | 14.4–14.7 | 17.9–18.3 |
| Prefill, 2.7k prompt | 38.5, 38.6, 54.4 | 89.3–89.6 | 16.7–17.0 | 59.0–61.8 |

- The gain is repeatable. At 65536, v2.5.0 put 455 experts in VRAM, and v2.4.0 put 140 there.
- At 131072, v2.4.0 ran out of VRAM and read the prompt one row at a time.
- Use `--ctx 65536` for this model. 131072 is the v2.5.0 default.
- The cause of the v2.4.0 prefill variation (38–54) was not investigated.
- llama.cpp was still faster on this model on 24 December: 22 decode and 153 prefill, at context
  16384. The smaller context makes this an inexact comparison.

### The CUDA bug and its fix

The wrong CUDA output is upstream issue
[#3651](https://github.com/JustVugg/colibri/issues/3651). The qwen36 chain selects f16 tile kernels
that are compiled only for sm_80 and later, but its check lets sm_75 through. The matrix products
of the prompt then ran and wrote nothing.

[PR #3652](https://github.com/JustVugg/colibri/pull/3652) fixes this. With the PR applied to v2.5.0,
the 35B model answered 5 of 5 test questions correctly in each of 3 runs. Without it, the score was
0 of 5. `COLI_CUDA_TC_F16=0` is a workaround for an unfixed build.

Fixed CUDA against Vulkan, 35B model, v2.5.0, mostly single runs:

| Measure (tok/s) | CUDA with fix, ctx 32768 | Vulkan, ctx 32768 | CUDA with fix, ctx 131072 | Vulkan, ctx 131072 |
|---|---|---|---|---|
| Decode | 64–71 | 58–60 | 55–61 | 50 |
| Prefill, 2.6k prompt | 132–134 | 357 | 112 | 447 |

**Vulkan stays the default.** Fixed CUDA decodes slightly faster, but it reads long prompts about
3–4x slower. The 82 GB model was not tested on CUDA with the fix.

---

## 4. colibri on llm-host: how to run it

### Launcher

`~/coli` runs the default install (v2.5.0) and sets `CUDA_HOME`, which `coli start` needs:

```sh
~/coli start --background --no-browser
~/coli status --json
~/coli stop
```

The active setup is the 82 GB model on Vulkan at context 65536. The 35B setup (Vulkan, context
131072) is saved as `~/.local/share/colibri/setup.qwen36.json`.

### Build

colibri's Makefile looks for CUDA in `/usr/local/cuda`, but Arch installs it in `/opt/cuda`, so
`coli setup --backend cuda` silently falls back to the CPU (upstream #3459). Set `CUDA_HOME`:

```sh
cd ~/colibri-2.5/c
CUDA_HOME=/opt/cuda make qwen36 ARCH=native CUDA=1 VK=1 CUDA_ARCH=native   # CUDA + Vulkan
```

`coli setup --backend vulkan` builds a Vulkan-only engine (it did this for `qwen38`).

### Run the 35B model on Vulkan without the launcher

```sh
COLI_VULKAN=1 COLI_CUDA=0 python3 c/coli serve \
  --model ~/colibri-models/qwen36-35b --host 127.0.0.1 --port 8010 --auto-tier \
  --ctx 131072
```

**Do not pass `--gpu`.** With `--gpu auto` (which `coli start` uses from `setup.json`
when the CUDA backend was set up), colibri sets `COLI_CUDA=1` itself, ignoring the environment,
and you get the broken CUDA chain again. Check the log: a correct Vulkan run prints `[VK] ready:`
and no new `[CUDA]` lines.

### Ports

colibri defaults to port 8000, which belongs to vLLM on this host. Use `--port 8010`, keep it
on `127.0.0.1` (the firewall only restricts 8000 and 11434), and reach it through a tunnel:

```sh
ssh -L 18010:127.0.0.1:8010 llm-host.local
```

---

## 5. llama.cpp with experts in RAM, using Ollama's own binary

Ollama's CLI has no option for placing MoE experts. The `llama-server` it ships does have one,
and it runs on its own if pointed at Ollama's libraries:

```sh
export LD_LIBRARY_PATH=/usr/lib/ollama:/usr/lib/ollama/cuda_v13
export GGML_BACKEND_PATH=/usr/lib/ollama/cuda_v13/libggml-cuda.so   # without it: "no usable GPU found"
/usr/lib/ollama/llama-server -m <model.gguf> --host 127.0.0.1 --port 8020 \
  -ngl 999 -c 16384 -fa on -t 12 --jinja --no-webui \
  --n-cpu-moe 32        # or --cpu-moe for every layer's experts in RAM
```

`--n-cpu-moe N` keeps the experts of the first N layers in RAM. On this 8 GB card with
Qwen3.6-35B-A3B Q4_K_M and a 16k context, N=32 (8 layers' experts on the GPU) fits at 6.9 GB.
A wrapper is at `~/llamacpp-run.sh` on llm-host. Unload Ollama's model first, because both
engines share the GPU:

```sh
curl http://localhost:11434/api/generate -d '{"model":"qwen3:8b","keep_alive":0}'
```

---

## 6. Using it from wintermute's `eval/`

Both servers speak the OpenAI API, so `eval/model.py`'s `OpenAICompatBackend` works over a
tunnel without code changes (tested against colibri: a GSM8K-style question answered correctly
in 7.8 s):

```python
OpenAICompatBackend("http://127.0.0.1:18010", "qwen3.6-colibri")   # model id from /v1/models
```

The laptop needs the `openai` package (no project venv exists; `uv run --with openai` works).
`--no-think` routes to Ollama's native API, so it doesn't apply to these servers.

**Token penalties are not supported.** In v2.4.0 and v2.5.0, `c/openai_server.py` returns HTTP 400
("Token penalties are not supported yet.") for a nonzero `frequency_penalty` or `presence_penalty`.
A live test on v2.5.0 (2027-01-01, 82 GB model) confirmed this for `frequency_penalty` 0.5 and 1.5
and for `presence_penalty` 1.5. Values of 0 and null return HTTP 200. talkingHead
sends `frequency_penalty: 0.5` (`vllm.inference` in `config/shared_api_config.json`), so colibri
rejects its requests unless that value is set to 0. A request with talkingHead's parameters
returned the same HTTP 400.

Repeated requests at temperature 0 did not always give identical output in this test: 7 identical
or equivalent requests gave 3 different outputs. The cause was not investigated.

---

## 7. Known issues (upstream colibri)

| Issue | Status |
|---|---|
| Arch/CachyOS: build ignores `/opt/cuda` | #3459 (closed; workaround `CUDA_HOME=/opt/cuda`) |
| qwen36 CUDA chain gives wrong output on sm_75 | #3651 (open); fix PR #3652 merged into `dev` on 2026-12-30, not in v2.5.0 |
| dev branch failed to build for sm_75 on 2026-12-24 (`cp.async` needs sm_80) | obsolete: v2.5.0 has a fallback and builds; never filed |
| `cuda-chain-check` with the fix: 3 failures remain in Inkling code (`ink2 f8mm`) | cause not traced |
| Nonzero `frequency_penalty` / `presence_penalty` returns HTTP 400 | unsupported in v2.4.0 and v2.5.0 (§6) |
| Related: Turing CUDA tier slower than the CPU on a GTX 1650; Vulkan faster there | #2211 (closed) |

---

## 8. State left on llm-host (2026-12-29)

- `~/colibri-2.5` (v2.5.0, the default) and the launcher `~/coli`. `setup.json` points at the 82 GB
  model on Vulkan.
- `~/colibri-2.5-fix` (v2.5.0 plus PR #3652, applied locally). Delete it after a release includes
  the fix.
- `~/colibri` (v2.4.0, CUDA+Vulkan `qwen36` and Vulkan `qwen38` engines). The CUDA-only `qwen36` binary
  is backed up as `c/qwen36.cuda-only.bak`. The v2.4.0 setups are in
  `~/.local/share/colibri` as `.v2.4.0.bak` files.
- `~/colibri-dev` (dev branch, failed build).
- Models: `~/colibri-models/qwen36-35b` (23 GB), `~/colibri-models/qwen38-flash-next-iq3` (82 GB),
  `~/llamacpp-models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22 GB).
- Raw results: `~/colibri-ab64k-results.txt`, `~/colibri-ab-results.txt`, `~/colibri-*.log`.
- Benchmark client `~/colibri-bench.py`; llama.cpp wrapper `~/llamacpp-run.sh`.
- Nothing left running. Ollama, Daimonos and the firewall are unchanged, and `llm-check` passes.
