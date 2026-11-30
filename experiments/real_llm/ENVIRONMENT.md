# Real LLM Speculative Decoding: Environment Report & Setup Plan

**Status: BLOCKED on hardware. Nothing in `experiments/real_llm/` beyond this
document has been implemented, installed, or run.** This file is a
hardware finding plus a concrete plan for the machine this needs to
actually run on - not a record of a working environment, because no
such environment exists yet.

This document does not touch, and is unrelated to, the existing
mock-tool research prototype (C0/C2/C3/C4, `analysis/RESULTS.md`, the
React/FastAPI demo). See the top-level `docs/LOCAL_DEMO.md` for that.

---

## 1. Hardware check performed on this machine (2026-09-03)

| Check | Command | Result |
|---|---|---|
| Python version | `python --version` | Python 3.14.0 |
| GPU | `Get-CimInstance Win32_VideoController` | **Intel(R) Iris(R) Xe Graphics** (integrated, ~2 GB shared AdapterRAM) |
| NVIDIA GPU present | `nvidia-smi`, filesystem search for `nvidia-smi.exe` | **NOT FOUND** - no NVIDIA hardware, no NVIDIA driver installed |
| CUDA toolkit | `nvcc --version` | **NOT FOUND** |
| PyTorch | `python -c "import torch"` | **NOT INSTALLED** in the project's `.venv` |
| `torch.cuda.is_available()` | - | N/A (torch not installed - nothing to check against) |
| Total system RAM | `Win32_ComputerSystem.TotalPhysicalMemory` | ~15.7 GB |
| Free disk space (C:) | `Get-PSDrive C` | ~176.7 GB free |

### Conclusion

**This machine cannot run real GPU speculative decoding.** It has only
an Intel integrated GPU (not CUDA-capable) and no NVIDIA driver, CUDA
toolkit, or discrete GPU of any kind. Per the project's explicit
research-honesty requirement:

- vLLM was **not** installed or forced onto this machine.
- No model was downloaded.
- No CPU-based "real" generation was run and reported as GPU/speculative-decoding performance.
- **`experiments/real_llm/spec_decode_baseline.py`, `spec_decode_experiment.py`, and `agent_runtime.py` do not yet exist.** They should not be written against an unverified, hypothetical API surface - see Step 3 below.

Everything past this point is a **plan**, to be executed once an
NVIDIA CUDA machine is available (local GPU or a cloud instance) -
not something already done.

---

## 1b. Stage 1 re-validation attempt (2026-09-03, same machine)

A Stage 1 GPU environment validation was re-run after being told GPU
access was now available. **The result is unchanged from Section 1
above - no NVIDIA GPU was detected.** This is not a new machine: the
hostname (`LAPTOP-L5PFOLAA`), GPU (Intel Iris Xe), RAM (~15.7 GB), and
disk free space (~176.7 GB) all match Section 1 exactly.

| Check | Command | Result |
|---|---|---|
| OS | `uname -a` | `MINGW64_NT-10.0-26200 LAPTOP-L5PFOLAA ... x86_64 Msys` (Windows 11, Git Bash) |
| Python version | `python --version` | Python 3.14.0 |
| `nvidia-smi` | `nvidia-smi` | **command not found** |
| `nvidia-smi` query | `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,count --format=csv` | **command not found** |
| `nvcc` | `nvcc --version` | **command not found** (also absent from PATH) |
| GPU (OS-level) | `Get-CimInstance Win32_VideoController` | Intel(R) Iris(R) Xe Graphics only (integrated, ~2 GB shared AdapterRAM, driver 32.0.101.7076) |
| `nvidia-smi.exe` filesystem search | `Get-ChildItem -Recurse -Filter nvidia-smi.exe` (System32, Program Files) | **not found anywhere** |
| PATH scan for nvidia/cuda entries | `$env:PATH -split ';' \| Select-String nvidia\|cuda` | no matches |
| PyTorch installed | `python -c "import torch"` | **NOT installed** (`ModuleNotFoundError`) |
| Total RAM | `Win32_ComputerSystem.TotalPhysicalMemory` | ~15.7 GB (16,806,248,448 bytes) |
| Free disk (C:) | `Get-PSDrive C` | ~176.7 GB free |

**Conclusion: this environment still has no NVIDIA CUDA GPU.** No
installation, model download, or benchmark was attempted, per the
project's standing rule against forcing vLLM onto a non-GPU machine or
fabricating GPU results. See the final report delivered alongside this
update for the discrepancy this raises and the requested next step.

---

## 2. Target environment for real speculative decoding

### 2.1 Minimum recommended hardware

For a practical small draft / larger target model pair (see Section 4):

| Resource | Minimum | Comfortable |
|---|---|---|
| GPU | NVIDIA, CUDA compute capability >= 7.0 (Turing or newer) | Ampere or newer (A10, A100, RTX 30/40-series, L4) |
| VRAM | 16 GB | 24 GB+ |
| System RAM | 16 GB | 32 GB |
| Disk | 30 GB free (model weights + caches) | 60 GB+ |
| CUDA driver | >= 12.1 (matched to the vLLM/PyTorch build actually installed) | latest stable |

If only a smaller GPU (e.g. 8-12 GB) is available, Section 4's model
pair must be revisited (e.g. Qwen2.5-0.5B draft / Qwen2.5-3B or -7B
target instead of larger variants), and this must be re-checked against
actual `nvidia-smi` VRAM output at setup time, not assumed.

### 2.2 Isolated Python environment

A separate virtual environment keeps this experimental path from
touching the existing project environment (`.venv`), which the
mock-tool prototype and the FastAPI backend depend on and which must
keep working unmodified:

```
python -m venv .venv_llm
# Windows:
.venv_llm\Scripts\activate
# then, ONLY on a machine with a verified NVIDIA GPU:
pip install torch --index-url <CUDA-build-matched-to-installed-driver>
pip install vllm
pip install transformers accelerate
```

The exact `torch`/`vllm` version pins are deliberately NOT specified
yet - they must be chosen to match the target machine's actual CUDA
driver version (checked via `nvidia-smi` on that machine), not
guessed here. See Step 3 of the task brief: inspect the installed
vLLM's actual API before writing any code against it.

### 2.3 What to record once that machine is available

Re-run this document's Section 1 table on the real machine, then
append here (do not silently overwrite Section 1 above - append a
"Section 1b: verified GPU environment" once real):

- `nvidia-smi` full output (GPU name, driver version, CUDA version, VRAM total/free)
- `python --version`
- `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- `python -c "import vllm; print(vllm.__version__)"`
- `python -c "import transformers; print(transformers.__version__)"`
- `pip freeze` for the full `.venv_llm` environment (save as `experiments/real_llm/pip_freeze_llm.txt`)

None of these values should be fabricated or copied from
documentation/expectation - only from actual command output on the
real machine.

---

## 3. vLLM API - to be verified, not assumed

Speculative-decoding configuration syntax has changed across vLLM
versions (e.g. `--speculative-model` vs. a `speculative_config` dict
passed to `LLM(...)`; the set of supported draft-model methods, EAGLE
support, n-gram/prompt-lookup speculation, etc. are version-dependent).
**Before writing `spec_decode_baseline.py` / `spec_decode_experiment.py`:**

1. Confirm the installed `vllm.__version__` on the target machine.
2. Read that exact version's speculative-decoding documentation/
   source (not a cached memory of an older API).
3. Confirm which of these are actually supported by that version:
   - draft-model-based speculation
   - configurable number of speculative tokens (`num_speculative_tokens` or equivalent)
   - acceptance-rate / verification-step metrics exposed via the API (vs. requiring manual instrumentation)
4. If the desired exact configuration (a specific draft/target pair,
   or a specific metric) is not supported by that version, document
   the limitation here rather than inventing an API call that doesn't
   exist.

---

## 4. Candidate draft/target model pair (provisional - re-check against real VRAM)

Provisional, not yet validated against real hardware:

| Role | Candidate | Params | Notes |
|---|---|---|---|
| Draft | Qwen2.5-0.5B-Instruct | 0.5B | Small, fast, same tokenizer family as target |
| Target | Qwen2.5-7B-Instruct | 7B | Practical size for a single 24 GB GPU at fp16/bf16 |

Rationale for a same-family pair: vLLM's draft-model speculation
generally expects the draft and target to share a tokenizer/vocab;
using two Qwen2.5 sizes avoids a tokenizer mismatch. **This pair is
not final** - it must be re-selected if:
- the actual available VRAM cannot hold both models (+ KV cache) at
  the chosen dtype, or
- the installed vLLM version's speculative decoding requires a
  specific draft-model architecture/method not satisfied by this pair.

Once selected for real, record here: exact model name/revision,
parameter count, dtype (fp16/bf16/int8), context length used, and
measured GPU memory footprint (from `nvidia-smi`, not a spec sheet
estimate).

---

## 5. Next step

**Real GPU validation requires an NVIDIA CUDA environment.** This
machine does not have one. To proceed:

1. Provision an NVIDIA CUDA GPU machine (local workstation with a
   discrete NVIDIA GPU, or a cloud GPU instance - e.g. a single
   16-24 GB+ VRAM instance is sufficient to start).
2. On that machine, redo Section 1's hardware check for real, and
   append the results as "Section 1b" in this file.
3. Set up `.venv_llm` per Section 2.2, using version pins matched to
   that machine's actual CUDA driver.
4. Verify the installed vLLM version's speculative-decoding API per
   Section 3 before writing any experiment code.
5. Only then proceed to Steps 4-16 of the real-LLM integration plan
   (model selection confirmation, `spec_decode_baseline.py` /
   `spec_decode_experiment.py`, real metrics, agent integration, C4
   connection, frontend mode selector, tests).

Nothing in this repository currently claims real speculative decoding
was executed. The existing simulated-token-speculation prototype
(C0-C4, the ablation study, and the React/FastAPI demo) remains the
only functioning implementation, and continues to correctly label its
token metrics as `*_simulated` throughout.
