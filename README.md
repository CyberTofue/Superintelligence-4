<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg?v=3" />
    <img src="assets/logo.svg?v=3" alt="Superintelligence" width="84" />
  </picture>
</p>

<h1 align="center">Superintelligence 4</h1>

<p align="center">
  1.20B flagship SOTA frontier reasoning language model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python" />
  <img src="https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/params-1.20B-d97706" alt="Params" />
  <img src="https://img.shields.io/badge/tokens-1T-7c3aed" alt="Tokens" />
  <img src="https://img.shields.io/badge/context-128K-0284c7" alt="Context" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-65a30d" alt="License" />
</p>

<p align="center">
  Superintelligence 4 is the flagship model in the Superintelligence ecosystem, with each model designed to reach the reasoning frontier for its size.
</p>

## Architecture

- 1.20B inference parameter (1.25B with depth-2 pretraining MTP heads; 966M non-embedding parameters) deep-and-thin dense decoder-only transformer (32 layers, d_model 1536, 12Q/4KV 3:1 GQA with head_dim 128, Qwen3 151,936 vocab with native `<think>` / `<tool_call>` / `<tool_response>` tokens, 16K pretrain extended to 128K context via YaRN)
- Manifold-Constrained Hyper-Connections (mHC) expanding the residual highway to 4 parallel streams projected onto the Birkhoff polytope via Sinkhorn-Knopp for stable multi-stream reasoning
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU (d_ff 4608), and tied embeddings
- Dual-base RoPE (theta 10k local / 1M global) with native YaRN NTK-by-parts scaling + attention temperature `mscale` on global layers for 128K context
- Grouped-query attention with QK normalization, Value Residual connections, and head-specific Gated Attention
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer) with fused intra-document FlexAttention masking
- Depth-2 Multi-Token Prediction (MTP) auxiliary lookahead heads (`t+2` and `t+3`) during pretraining, cleanly dropped at inference for zero latency overhead
- Activation checkpointing (`use_reentrant=False`) and chunked LM-head cross-entropy for memory-efficient 16K and 128K context training
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- NorMuon (neuron-wise normalized) with Polar Switch (PS2-55) orthogonalization and Cautious Weight Decay + fused AdamW and a `1-sqrt` WSD schedule (15% cooldown)
- Native single-GPU and multi-GPU / multi-node DDP (`torchrun`) support across all 5 stages (`pretrain`, `longctx`, `sft`, `opd`, and `grpo`)

## Training Pipeline

1. **Pretraining**: 1T tokens (`1,048,576` tokens/step) at `16K` context across a 70/30 two-phase curriculum of general, educational, math, code, and reasoning data with depth-2 MTP lookahead, local `data/` caching, intra-document attention and boundary loss masking, background prefetching, DDP scaling, and instant resume.
2. **Long-Context Extension (16K -> 128K)**: 15B tokens at `131,072` context with 8x YaRN scaling on global layers (keeping local sliding-window layers untouched at 10k theta), low learning rate (`4.5e-5`) with `1-sqrt` WSD cooldown, chunked LM-head cross-entropy, and a 60/40 long/short document mixture (`LONGCTX_MIX`) to preserve short-context accuracy.
3. **Supervised Fine-Tuning**: Adaptive Thinking + multi-source effort-bucketed CoT, multi-turn chat, strict output-constraint/JSON hygiene, and native tool-calling distillation (OpenMathInstruct-2, MetaMathQA, GSM8K, Hendrycks MATH, OpenMathReasoning, OpenCodeReasoning, Llama-Nemotron Science, SciQ, AI2 ARC, Llama-Nemotron Chat, SmolTalk2, Hermes Reasoning Tool Use, SmolAgents Tool Traces, and APIGen Function Calling) supporting native `<think>...</think>` reasoning effort levels (`none`, `low`, `medium`, `high`, up to 6144 reasoning tokens), adaptive empty `<think></think>` on simple chat, bidirectional topic switches, and Hermes/Qwen3-style `<tool_call>` / `<tool_response>` function calling with length-sorted microbatching with token-level step loss normalization, zero weight decay, assistant-only target loss masking, strictly disjoint held-out validation checkpointing, and live greedy benchmark evals.
4. **On-Policy Teacher Distillation**: enabled by default with Apache-2.0 teacher `Qwen/Qwen3-32B` (`opd_teacher_model` in `config.py`; runs data-parallel per-rank teacher replicas on high-VRAM GPUs such as B200/H200 with automatic `device_map="auto"` fallback; set to `"Qwen/Qwen3-14B"` on 80 GB GPUs or `None` on low-VRAM GPUs). Because student and teacher share the exact `Qwen3` tokenizer (`151,936` vocab), `opd.py` runs **multi-GPU DDP dense token-level reverse-KL distillation** normalized across active reasoning and tool-calling tokens (with automatic character-span token projection if a different teacher family is chosen).
5. **Reasoning RL**: budget-aware SAPO (Soft Adaptive Policy Optimization) + CISPO + Dr. GRPO + DAPO (smooth asymmetric temperature-gated trust regions, DAPO token-level normalized loss eliminating sequence-length bias, DAPO overlong truncation filtering, strict accuracy-only dynamic sampling, parallel multi-prompt KV-cached rollouts, effort-budget rewards, verifiable math + strict JSON tool-call rewards, strictly disjoint train-tail GSM8K/MATH/ARC/Tool + WikiText-103 validation keeping official `test` splits untouched).

## Reasoning Effort Levels

Control reasoning depth at inference time via the system prompt:

- `Reasoning effort: none` (direct final answer with empty `<think></think>`)
- `Reasoning effort: low` (concise reasoning)
- `Reasoning effort: medium` (balanced step-by-step reasoning)
- `Reasoning effort: high` (extended multi-step reasoning)

## Tool Calling & OpenAI Responses API

Superintelligence 4 supports native function calling and the **OpenAI Responses API (`/v1/responses`)** as well as Chat Completions (`/v1/chat/completions`) using the Hermes/Qwen3 `<tool_call>` and `<tool_response>` XML/JSON convention and `<think>...</think>` reasoning blocks.

The exported `chat_template.jinja` natively handles:
- **`developer` and `system` roles** (including Responses API `instructions`)
- **Structured content-part arrays** (`input_text`, `output_text`, `text`)
- **Flat Responses API tools and nested Chat Completions tools** (normalized to the trained `<tools>` schema)
- **`reasoning_effort` (`none`, `low`, `medium`, `high`) and `enable_thinking`** template kwargs (automatically injecting `Reasoning effort: <level>` and prefilling `<think></think>` when `none` / `enable_thinking=False`)
- **Interleaved `reasoning_content` preservation** across multi-step tool-calling loops while stripping completed `<think>` blocks from earlier user turns

Serve via vLLM with full `/v1/responses` reasoning + tool-calling support:

```bash
vllm serve <exported-model-dir> \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

Pass OpenAI-style `tools=[...]` and `reasoning={"effort": "medium"}` directly to `/v1/responses` or `tokenizer.apply_chat_template(...)`.

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage orchestration |
| `config.py` | Model, optimizer, and training configuration |
| `tokenizer.py` | Qwen3 151K tokenizer + unified ChatML Responses/Chat-Completions template loader |
| `data.py` | Streaming data mixture, local caching, and validation loader |
| `model.py` | Transformer architecture with mHC, Gated Attention, and depth-2 MTP |
| `train.py` | Pretraining, NorMuon Polar Switch + CWD, `1-sqrt` WSD, DDP, evaluation, and sampling |
| `sft.py` | Single-GPU / DDP Adaptive Thinking effort-bucketed CoT, multi-turn chat, and tool-calling SFT |
| `opd.py` | Single-GPU / DDP Reverse-KL on-policy distillation (1:1 & span-projected token-level + sequence fallback) |
| `grpo.py` | Single-GPU / DDP budget-aware SAPO + CISPO + Dr. GRPO + DAPO math and tool-calling RL |
| `checkpoints.py` | Checkpoint saving, loading, and stage tracking |
| `export.py` | Hugging Face export |

## Quickstart

Clone the repository:

```bash
git clone https://github.com/CyberTofue/Superintelligence-4.git
cd Superintelligence-4
```

Install dependencies (use a CUDA-enabled PyTorch build for GPU training):

```bash
python -m pip install torch datasets transformers safetensors
```

Optional: set `HF_TOKEN` for higher Hugging Face Hub rate limits and faster dataset downloads.

Run on a single GPU:

```bash
python main.py
```

Run multi-GPU training (all stages) with DDP:

```bash
torchrun --nproc_per_node=8 main.py
```

All downloaded datasets, stream caches, manifests, and tokenizer files are stored under `data/` and reused across runs.

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format (automatically stripping training-only MTP weights), ready for inference and `trust_remote_code` loading.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines.

## Dataset Licenses

This repository and training code are released under **Apache-2.0**. Training scripts stream public third-party datasets with their own upstream licenses (for example, `allenai/sciq` is CC-BY-NC-3.0); users training for commercial applications should review upstream dataset terms.
