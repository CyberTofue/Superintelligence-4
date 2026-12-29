import json
import os
import random
import re
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from data import Source, stream_source
from model import Model
from sft import _extract_tools_list, _parse_json_or_literal, effort_system_prompt, format_tools_system_block
from train import _dist_info, _lr_multiplier, _strip_compile_prefix, build_adamw, evaluate as evaluate_lm, load_model_checkpoint

MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
_OPENMATH_SOURCE = Source("openmath_cot", "nvidia/OpenMathReasoning", None, "cot", ("problem", "expected_answer"))
_APIGEN_TOOL_SOURCE = Source("apigen_tool_grpo", "argilla/apigen-function-calling", None, "train", ("query", "tools", "answers"))


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    while idx != -1:
        start = idx + len("\\boxed{")
        depth = 0
        for j in range(start, len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    return text[start:j]
                depth -= 1
        idx = text.rfind("\\boxed{", 0, idx)
    return None


def _format_float(val: float) -> str:
    if val == 0.0:
        val = 0.0
    return f"{val:.10g}"


def _normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    for wrapper in ("\\text{", "\\mathrm{", "\\textbf{", "\\mathbf{"):
        while s.startswith(wrapper) and s.endswith("}"):
            s = s[len(wrapper) : -1].strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("$", "")
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.rstrip(".")
    numeric = s.strip()
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", numeric):
        numeric = numeric.replace(",", "")
    try:
        return _format_float(float(numeric))
    except ValueError:
        pass
    s = re.sub(r"\s+", "", s).lower()
    frac = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac:
        sign = -1.0 if frac.group(1) == "-" else 1.0
        den = float(frac.group(3))
        if den != 0.0:
            return _format_float(sign * float(frac.group(2)) / den)
    simple_frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if simple_frac:
        den = float(simple_frac.group(2))
        if den != 0.0:
            return _format_float(float(simple_frac.group(1)) / den)
    return s


def extract_answer(text: str) -> str | None:
    boxed = _extract_boxed(text)
    if boxed is not None:
        return _normalize_answer(boxed)
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        return _normalize_answer(hashes[-1])
    return None


def _has_think_format(text: str) -> bool:
    open_idx = text.find("<think>")
    close_idx = text.find("</think>")
    boxed_idx = text.rfind("\\boxed{")
    return open_idx != -1 and close_idx > open_idx and boxed_idx > close_idx


def _canonicalize_json_value(val):
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        return int(f) if f.is_integer() else round(f, 10)
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        return [_canonicalize_json_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return str(val)


def _canonical_tool_calls_list(calls: list) -> list[tuple[str, str]] | None:
    if not isinstance(calls, list) or not calls:
        return None
    out: list[tuple[str, str]] = []
    for item in calls:
        if not isinstance(item, dict) or not item.get("name"):
            return None
        args = item.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        if not isinstance(args, dict):
            return None
        canon_args = json.dumps(_canonicalize_json_value(args), sort_keys=True, ensure_ascii=False)
        out.append((str(item["name"]).strip(), canon_args))
    out.sort()
    return out


def extract_tool_calls(text: str) -> list[tuple[str, str]] | None:
    body = text.split("</think>")[-1] if "</think>" in text else text
    raw_blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", body, flags=re.DOTALL)
    if not raw_blocks:
        return None
    parsed = []
    for blk in raw_blocks:
        try:
            obj = json.loads(blk.strip())
        except Exception:
            return None
        parsed.append(obj)
    return _canonical_tool_calls_list(parsed)


def _has_tool_think_format(text: str) -> bool:
    open_idx = text.find("<think>")
    close_idx = text.find("</think>")
    call_idx = text.find("<tool_call>")
    return open_idx != -1 and close_idx > open_idx and call_idx > close_idx


def _effort_budget(cfg: Config, effort: str) -> int:
    if effort == "low":
        return int(getattr(cfg, "grpo_low_budget", 320))
    if effort == "high":
        return int(getattr(cfg, "grpo_high_budget", 2560))
    return int(getattr(cfg, "grpo_medium_budget", 960))


def _score_completion(
    text: str,
    answer,
    comp_len: int,
    target_budget: int,
    *,
    format_reward: float = 0.0,
    budget_penalty: float = 0.15,
) -> tuple[float, bool]:
    if isinstance(answer, list):
        pred = extract_tool_calls(text)
        has_fmt = _has_tool_think_format(text)
        is_correct = pred is not None and pred == answer
    else:
        pred = extract_answer(text)
        has_fmt = _has_think_format(text)
        is_correct = pred == answer
    if is_correct:
        base = 1.0 if has_fmt else 0.85
        if budget_penalty > 0.0 and target_budget > 0 and comp_len > target_budget:
            overflow = min(1.0, (comp_len - target_budget) / max(1, target_budget))
            base = max(0.7, base - budget_penalty * overflow)
        return base, True
    if format_reward > 0.0 and has_fmt:
        return format_reward, False
    return 0.0, False


def _split_train_val(ds, reserve: int, *, take_val: bool):
    n = len(ds)
    k = min(max(1, int(reserve)), max(1, n // 10)) if n > 1 else 0
    if k <= 0:
        return ds if not take_val else (ds[:0] if isinstance(ds, list) else ds.select([]))
    idx = range(n - k, n) if take_val else range(0, n - k)
    return [ds[i] for i in idx] if isinstance(ds, list) else ds.select(idx)


def _gsm8k_prompts(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
    ds = _split_train_val(ds, max(128, int(getattr(cfg, "grpo_eval_samples", 64))), take_val=False)
    ds = ds.shuffle(seed=cfg.seed + seed_offset)
    for ex in ds:
        ans = extract_answer(ex["answer"])
        if ans is not None:
            yield f"{ex['question']}\n\nPut your final answer inside \\boxed{{}}.", ans


def _math_prompts(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    streams = {}
    for i, name in enumerate(MATH_CONFIGS):
        ds = load_dataset("EleutherAI/hendrycks_math", name=name, split="train", cache_dir=cache_dir)
        ds = _split_train_val(ds, 32, take_val=False)
        streams[name] = iter(ds.shuffle(seed=cfg.seed + seed_offset + i))
    alive = set(streams)
    while alive:
        for name in sorted(alive):
            try:
                ex = next(streams[name])
            except StopIteration:
                alive.discard(name)
                continue
            ans = extract_answer(ex["solution"])
            if ans is not None:
                yield f"{ex['problem']}\n\nPut your final answer inside \\boxed{{}}.", ans


def _openmath_prompts(cfg: Config, seed_offset: int = 0):
    for ex in stream_source(_OPENMATH_SOURCE, seed=cfg.seed + seed_offset, buffer_size=256, data_dir=cfg.data_dir):
        problem = ex.get("problem")
        ans = _normalize_answer(ex.get("expected_answer"))
        if problem and ans is not None:
            yield f"{problem}\n\nPut your final answer inside \\boxed{{}}.", ans


def _arc_prompts(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    streams = {}
    for i, name in enumerate(("ARC-Challenge", "ARC-Easy")):
        ds = load_dataset("allenai/ai2_arc", name=name, split="train", cache_dir=cache_dir)
        ds = _split_train_val(ds, 64, take_val=False)
        streams[name] = iter(ds.shuffle(seed=cfg.seed + seed_offset + i))
    alive = set(streams)
    while alive:
        for name in sorted(alive):
            try:
                ex = next(streams[name])
            except StopIteration:
                alive.discard(name)
                continue
            ans = _normalize_answer(ex.get("answerKey"))
            choices = ex.get("choices") or {}
            texts = choices.get("text") or []
            labels = choices.get("label") or []
            if ans is None or not texts:
                continue
            options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
            prompt = f"{ex['question']}\n{options}\nPut the final answer letter inside \\boxed{{}}."
            yield prompt, ans


def _tool_prompts(cfg: Config, seed_offset: int = 0):
    skip_n = max(64, int(getattr(cfg, "grpo_eval_samples", 64)))
    for ex in stream_source(_APIGEN_TOOL_SOURCE, seed=cfg.seed + seed_offset, buffer_size=256, data_dir=cfg.data_dir):
        ex_id = ex.get("id")
        if isinstance(ex_id, int) and ex_id < skip_n * 2:
            continue
        query = (ex.get("query") or "").strip()
        tools = _extract_tools_list(ex.get("tools"))
        raw_ans = _parse_json_or_literal(ex.get("answers"))
        canon = _canonical_tool_calls_list(raw_ans)
        if query and tools and canon is not None:
            yield query, canon, format_tools_system_block(tools)


def _prompt_stream(cfg: Config, seed_offset: int = 0):
    sources = [
        ("gsm8k", getattr(cfg, "grpo_gsm8k_weight", 0.30), lambda: ((q, a, "") for q, a in _gsm8k_prompts(cfg, seed_offset))),
        ("math", getattr(cfg, "grpo_math_weight", 0.35), lambda: ((q, a, "") for q, a in _math_prompts(cfg, seed_offset))),
        ("openmath", getattr(cfg, "grpo_openmath_weight", 0.25), lambda: ((q, a, "") for q, a in _openmath_prompts(cfg, seed_offset))),
        ("tool", getattr(cfg, "grpo_tool_weight", 0.10), lambda: _tool_prompts(cfg, seed_offset)),
        ("arc", getattr(cfg, "grpo_arc_weight", 0.0), lambda: ((q, a, "") for q, a in _arc_prompts(cfg, seed_offset))),
    ]
    sources = [s for s in sources if s[1] > 0]
    rng = random.Random(cfg.seed + seed_offset)
    iters: list = [None] * len(sources)
    alive = list(range(len(sources)))
    while alive:
        weights = [sources[i][1] for i in alive]
        idx = rng.choices(alive, weights=weights, k=1)[0]
        try:
            if iters[idx] is None:
                iters[idx] = iter(sources[idx][2]())
            yield next(iters[idx])
        except StopIteration:
            alive.remove(idx)
        except Exception as exc:
            print(f"[grpo] prompt source dropped: {sources[idx][0]} ({type(exc).__name__}: {exc})")
            alive.remove(idx)


def _sync_tied_embeddings(model: Model) -> None:
    if getattr(model.cfg, "tie_embeddings", True) and hasattr(model, "lm_head") and hasattr(model, "tok_emb"):
        if model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
            model.lm_head.weight = model.tok_emb.weight


@torch.no_grad()
def _sample_completion(model: Model, tok, prompt_ids: list[int], max_new_tokens: int, temperature: float, device: torch.device) -> list[int]:
    return _sample_group(model, tok, prompt_ids, 1, max_new_tokens, temperature, device)[0]


@torch.no_grad()
def _sample_group(model: Model, tok, prompt_ids: list[int], group_size: int, max_new_tokens: int, temperature: float, device: torch.device) -> list[list[int]]:
    G = max(1, group_size)
    if not prompt_ids:
        return [[] for _ in range(G)]
    max_new = max(1, min(max_new_tokens, model.cfg.max_seq_len - len(prompt_ids)))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    stop_ids = set()
    unk_id = getattr(tok, "unk_token_id", None)
    cands = [tok.eos_token_id]
    if hasattr(tok, "convert_tokens_to_ids"):
        for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            cands.append(tok.convert_tokens_to_ids(marker))
    for cand in cands:
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            stop_ids.add(int(cand))
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(G, -1).contiguous()
    completions: list[list[int]] = [[] for _ in range(G)]
    finished = [False] * G
    past_kv = None
    for _ in range(max_new):
        step_in = x if past_kv is None else x[:, -1:]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, past_kv = model(step_in, past_key_values=past_kv, use_cache=True)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            next_ids = next_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)
        tokens = next_ids.squeeze(-1).tolist()
        all_done = True
        for i, token in enumerate(tokens):
            if not finished[i]:
                completions[i].append(int(token))
                if token in stop_ids:
                    finished[i] = True
            if not finished[i]:
                all_done = False
        if all_done:
            break
        x = next_ids
    return completions


@torch.no_grad()
def _sample_multi_prompts(
    model: Model,
    tok,
    prompt_list: list[list[int]],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> list[list[list[int]]]:
    G = max(1, group_size)
    if not prompt_list:
        return []
    valid_indices = [i for i, p in enumerate(prompt_list) if p]
    out: list[list[list[int]]] = [[[] for _ in range(G)] for _ in prompt_list]
    if not valid_indices:
        return out
    valid_prompts = [prompt_list[i] for i in valid_indices]
    P = len(valid_prompts)
    L_max = max(len(p) for p in valid_prompts)
    max_new = max(1, min(max_new_tokens, model.cfg.max_seq_len - L_max))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    stop_ids = set()
    unk_id = getattr(tok, "unk_token_id", None)
    cands = [tok.eos_token_id]
    if hasattr(tok, "convert_tokens_to_ids"):
        for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            cands.append(tok.convert_tokens_to_ids(marker))
    for cand in cands:
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            stop_ids.add(int(cand))
    first_logits_list = []
    prefill_kvs = []
    for p in valid_prompts:
        xp = torch.tensor([p], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits_p, kv_p = model(xp, use_cache=True)
        first_logits_list.append(logits_p[:, -1, :].float())
        prefill_kvs.append(kv_p)
    n_layers = len(prefill_kvs[0])
    past_kv = []
    for l_idx in range(n_layers):
        ks = []
        vs = []
        for p, kv_p in zip(valid_prompts, prefill_kvs):
            pad_left = L_max - len(p)
            k_l, v_l = kv_p[l_idx]
            if pad_left > 0:
                k_l = F.pad(k_l, (0, 0, pad_left, 0))
                v_l = F.pad(v_l, (0, 0, pad_left, 0))
            ks.append(k_l)
            vs.append(v_l)
        k_cat = torch.cat(ks, dim=0)
        v_cat = torch.cat(vs, dim=0)
        if G > 1:
            k_cat = k_cat.repeat_interleave(G, dim=0)
            v_cat = v_cat.repeat_interleave(G, dim=0)
        past_kv.append((k_cat, v_cat))
    del prefill_kvs
    B = P * G
    kv_valid_p = torch.zeros((P, L_max), dtype=torch.bool, device=device)
    for idx, p in enumerate(valid_prompts):
        kv_valid_p[idx, L_max - len(p) :] = True
    kv_valid = kv_valid_p.repeat_interleave(G, dim=0) if G > 1 else kv_valid_p
    pos_ids = torch.tensor([len(p) for p in valid_prompts], dtype=torch.long, device=device)
    if G > 1:
        pos_ids = pos_ids.repeat_interleave(G)
    logits0 = torch.cat(first_logits_list, dim=0)
    if G > 1:
        logits0 = logits0.repeat_interleave(G, dim=0)
    if temperature <= 0.0:
        next_ids = logits0.argmax(dim=-1, keepdim=True)
    else:
        probs0 = torch.softmax(logits0 / temperature, dim=-1)
        next_ids = torch.multinomial(probs0, num_samples=1)
    gen_buf = torch.empty((B, max_new), dtype=torch.long, device=device)
    gen_buf[:, 0] = next_ids.squeeze(-1)
    done_mask = torch.zeros(B, dtype=torch.bool, device=device)
    for sid in stop_ids:
        done_mask |= next_ids.squeeze(-1) == sid
    steps_done = 1
    ones_col = torch.ones((B, 1), dtype=torch.bool, device=device)
    max_pos_idx = model.cfg.max_seq_len - 1
    for step_idx in range(1, max_new):
        if bool(done_mask.all().item()):
            break
        kv_valid = torch.cat((kv_valid, ones_col), dim=1)
        step_pos = pos_ids.clamp(max=max_pos_idx)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, past_kv = model(
                next_ids,
                pos_ids=step_pos,
                past_key_values=past_kv,
                use_cache=True,
                key_padding_mask=kv_valid,
            )
        pos_ids = (pos_ids + 1).clamp(max=max_pos_idx)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            next_ids = next_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)
        gen_buf[:, step_idx] = next_ids.squeeze(-1)
        for sid in stop_ids:
            done_mask |= next_ids.squeeze(-1) == sid
        steps_done = step_idx + 1
    rows = gen_buf[:, :steps_done].tolist()
    for p_idx, orig_idx in enumerate(valid_indices):
        group_out = []
        for g_idx in range(G):
            seq = rows[p_idx * G + g_idx]
            if stop_ids:
                cut = len(seq)
                for k_i, tok_val in enumerate(seq):
                    if tok_val in stop_ids:
                        cut = k_i + 1
                        break
                seq = seq[:cut]
            group_out.append(seq)
        out[orig_idx] = group_out
    return out


def _completion_logprobs(model: Model, prompt_ids: list[int], comp_ids: list[int], device: torch.device) -> torch.Tensor:
    seq = (prompt_ids + comp_ids)[: model.cfg.max_seq_len]
    prompt_len = min(len(prompt_ids), len(seq))
    comp_len = len(seq) - prompt_len
    if comp_len <= 0 or prompt_len <= 0:
        return torch.empty(0, device=device)
    seq_t = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
    logits = model(seq_t)[0].float()
    start = prompt_len - 1
    log_probs = F.log_softmax(logits[start : start + comp_len], dim=-1)
    targets = torch.tensor(comp_ids[:comp_len], dtype=torch.long, device=device).unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


def _completion_logprobs_batch(model: Model, prompt_ids: list[int], comp_list: list[list[int]], device: torch.device) -> list[torch.Tensor]:
    if not comp_list:
        return []
    max_seq = model.cfg.max_seq_len
    prompt_len = min(len(prompt_ids), max_seq)
    if prompt_len <= 0:
        return [torch.empty(0, device=device) for _ in comp_list]
    seqs = [(prompt_ids + c)[:max_seq] for c in comp_list]
    comp_lens = [max(0, len(s) - prompt_len) for s in seqs]
    max_len = max((len(s) for s in seqs), default=0)
    if max_len <= prompt_len:
        return [torch.empty(0, device=device) for _ in comp_list]
    sw = int(getattr(model.cfg, "sliding_window", 0))
    chunk_size = len(seqs)
    if sw > 0 and max_len > sw and chunk_size > 2:
        chunk_size = 2
    results: list[torch.Tensor] = []
    start = prompt_len - 1
    for c0 in range(0, len(seqs), chunk_size):
        sub_seqs = seqs[c0 : c0 + chunk_size]
        sub_lens = comp_lens[c0 : c0 + chunk_size]
        sub_comps = comp_list[c0 : c0 + chunk_size]
        sub_max = max(len(s) for s in sub_seqs)
        xb = torch.zeros((len(sub_seqs), sub_max), dtype=torch.long, device=device)
        for i, s in enumerate(sub_seqs):
            xb[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        logits = model(xb).float()
        for i, clen in enumerate(sub_lens):
            if clen <= 0:
                results.append(torch.empty(0, device=device))
                continue
            lp = F.log_softmax(logits[i, start : start + clen], dim=-1)
            targets = torch.tensor(sub_comps[i][:clen], dtype=torch.long, device=device).unsqueeze(-1)
            results.append(lp.gather(-1, targets).squeeze(-1))
    return results


def _kl_k3(new_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    log_ratio = (ref_logp - new_logp).clamp(min=-20.0, max=20.0)
    return (torch.exp(log_ratio) - 1.0 - log_ratio).clamp(min=0.0)


@torch.no_grad()
def _rollouts_for_prompt(model: Model, ref_model: Model | None, tok, prompt_ids: list[int], answer: str, effort: str, cfg: Config, device: torch.device):
    was_training = model.training
    model.eval()
    target_budget = _effort_budget(cfg, effort)
    gen_cap = min(max(target_budget + 64, cfg.grpo_max_new_tokens), cfg.max_seq_len - len(prompt_ids))
    max_new = max(1, gen_cap)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    format_reward = float(getattr(cfg, "grpo_format_reward", 0.0))
    budget_penalty = float(getattr(cfg, "grpo_budget_penalty", 0.15))
    completions = _sample_group(model, tok, prompt_ids, cfg.grpo_group_size, max_new, cfg.grpo_temperature, device)
    non_empty = [c for c in completions if c]
    if not non_empty:
        if was_training:
            model.train()
        return []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        old_logps = _completion_logprobs_batch(model, prompt_ids, non_empty, device)
        ref_logps = _completion_logprobs_batch(ref_model, prompt_ids, non_empty, device) if ref_model is not None else old_logps
    rollouts = []
    for comp_ids, old_logp, ref_logp in zip(non_empty, old_logps, ref_logps):
        if old_logp.numel() == 0 or ref_logp.numel() == 0:
            continue
        decoded = tok.decode(comp_ids, skip_special_tokens=True)
        reward, is_correct = _score_completion(
            decoded,
            answer,
            len(comp_ids),
            target_budget,
            format_reward=format_reward,
            budget_penalty=budget_penalty,
        )
        rollouts.append((comp_ids, old_logp.detach(), ref_logp.detach(), reward, is_correct))
    if was_training:
        model.train()
    return rollouts


@torch.no_grad()
def _score_candidate_batch(
    model: Model,
    ref_model: Model | None,
    tok,
    candidates: list[tuple[list[int], str, str]],
    needed: int,
    cfg: Config,
    device: torch.device,
) -> tuple[list[tuple[list[int], list, list[float]]], float, int]:
    was_training = model.training
    model.eval()
    prompt_list = [c[0] for c in candidates]
    L_max = max((len(p) for p in prompt_list), default=1)
    max_target = max(_effort_budget(cfg, c[2]) for c in candidates)
    gen_cap = min(max(max_target + 64, cfg.grpo_max_new_tokens), cfg.max_seq_len - L_max)
    max_new = max(1, gen_cap)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    format_reward = float(getattr(cfg, "grpo_format_reward", 0.0))
    budget_penalty = float(getattr(cfg, "grpo_budget_penalty", 0.15))
    stop_ids = set()
    unk_id = getattr(tok, "unk_token_id", None)
    cands = [tok.eos_token_id]
    if hasattr(tok, "convert_tokens_to_ids"):
        for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            cands.append(tok.convert_tokens_to_ids(marker))
    for cand in cands:
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            stop_ids.add(int(cand))
    all_completions = _sample_multi_prompts(
        model, tok, prompt_list, cfg.grpo_group_size, max_new, cfg.grpo_temperature, device
    )
    accepted = []
    reward_sum = 0.0
    reward_count = 0
    for (prompt_ids, answer, effort), completions in zip(candidates, all_completions):
        non_empty = [c for c in completions if c]
        if not non_empty:
            continue
        target_budget = _effort_budget(cfg, effort)
        scored = []
        for comp_ids in non_empty:
            decoded = tok.decode(comp_ids, skip_special_tokens=True)
            reward, is_correct = _score_completion(
                decoded,
                answer,
                len(comp_ids),
                target_budget,
                format_reward=format_reward,
                budget_penalty=budget_penalty,
            )
            truncated = len(comp_ids) >= max_new and (not stop_ids or comp_ids[-1] not in stop_ids)
            scored.append((comp_ids, reward, is_correct, truncated))
        rewards = torch.tensor([s[1] for s in scored], dtype=torch.float32)
        reward_sum += float(rewards.sum().item())
        reward_count += len(scored)
        if len(accepted) >= needed:
            continue
        has_finished_neg = any((not s[2]) and (not s[3]) for s in scored)
        kept = [s for s in scored if s[2] or (not s[3]) or (not has_finished_neg)]
        n_correct = sum(1 for s in kept if s[2])
        if len(kept) < 2 or n_correct == 0 or n_correct == len(kept):
            continue
        kept_rewards = torch.tensor([s[1] for s in kept], dtype=torch.float32)
        if float(kept_rewards.std(unbiased=False).item()) == 0.0:
            continue
        comp_only = [s[0] for s in kept]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            old_logps = _completion_logprobs_batch(model, prompt_ids, comp_only, device)
            ref_logps = _completion_logprobs_batch(ref_model, prompt_ids, comp_only, device) if ref_model is not None else old_logps
        rollouts = []
        for (comp_ids, reward, is_correct, _), old_logp, ref_logp in zip(kept, old_logps, ref_logps):
            if old_logp.numel() == 0 or ref_logp.numel() == 0:
                continue
            rollouts.append((comp_ids, old_logp.detach(), ref_logp.detach(), reward, is_correct))
        if not rollouts:
            continue
        r_vec = torch.tensor([r[3] for r in rollouts], dtype=torch.float32)
        n_c = sum(1 for r in rollouts if r[4])
        if n_c == 0 or n_c == len(rollouts) or float(r_vec.std(unbiased=False).item()) == 0.0:
            continue
        advantages = (r_vec - r_vec.mean()).tolist()
        accepted.append((prompt_ids, rollouts, advantages))
    if was_training:
        model.train()
    return accepted, reward_sum, reward_count


def _eval_split_examples(cfg: Config) -> dict[str, list[tuple[str, str]]]:
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    per_bench = max(1, getattr(cfg, "grpo_eval_samples", 32))
    out: dict[str, list[tuple[str, str]]] = {}

    try:
        ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
        ds = _split_train_val(ds, max(128, per_bench), take_val=True)
        items = []
        for ex in ds:
            ans = extract_answer(ex["answer"])
            if ans is not None:
                items.append((f"{ex['question']}\n\nPut your final answer inside \\boxed{{}}.", ans))
                if len(items) >= per_bench:
                    break
        if items:
            out["gsm8k"] = items
    except Exception as exc:
        print(f"[grpo] gsm8k eval skipped: {type(exc).__name__}: {exc}")

    try:
        math_iters = [
            iter(_split_train_val(load_dataset("EleutherAI/hendrycks_math", name=name, split="train", cache_dir=cache_dir), 32, take_val=True))
            for name in MATH_CONFIGS
        ]
        items = []
        alive = list(range(len(math_iters)))
        while alive and len(items) < per_bench:
            for idx in list(alive):
                if len(items) >= per_bench:
                    break
                try:
                    ex = next(math_iters[idx])
                except StopIteration:
                    alive.remove(idx)
                    continue
                ans = extract_answer(ex["solution"])
                if ans is not None:
                    items.append((f"{ex['problem']}\n\nPut your final answer inside \\boxed{{}}.", ans))
        if items:
            out["math"] = items
    except Exception as exc:
        print(f"[grpo] math eval skipped: {type(exc).__name__}: {exc}")

    try:
        arc_iters = [
            iter(_split_train_val(load_dataset("allenai/ai2_arc", name=name, split="train", cache_dir=cache_dir), 64, take_val=True))
            for name in ("ARC-Challenge", "ARC-Easy")
        ]
        items = []
        alive = list(range(len(arc_iters)))
        while alive and len(items) < per_bench:
            for idx in list(alive):
                if len(items) >= per_bench:
                    break
                try:
                    ex = next(arc_iters[idx])
                except StopIteration:
                    alive.remove(idx)
                    continue
                ans = _normalize_answer(ex.get("answerKey"))
                choices = ex.get("choices") or {}
                texts = choices.get("text") or []
                labels = choices.get("label") or []
                if ans is None or not texts:
                    continue
                options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
                items.append((f"{ex['question']}\n{options}\nPut the final answer letter inside \\boxed{{}}.", ans))
        if items:
            out["arc"] = items
    except Exception as exc:
        print(f"[grpo] arc eval skipped: {type(exc).__name__}: {exc}")

    try:
        ds = load_dataset("argilla/apigen-function-calling", split="train", cache_dir=cache_dir)
        max_eval_id = max(64, per_bench) * 2
        items = []
        for ex in ds:
            ex_id = ex.get("id")
            if isinstance(ex_id, int) and ex_id >= max_eval_id:
                break
            query = (ex.get("query") or "").strip()
            tools = _extract_tools_list(ex.get("tools"))
            raw_ans = _parse_json_or_literal(ex.get("answers"))
            canon = _canonical_tool_calls_list(raw_ans)
            if query and tools and canon is not None:
                items.append((query, canon, format_tools_system_block(tools)))
                if len(items) >= per_bench:
                    break
        if items:
            out["tool"] = items
    except Exception as exc:
        print(f"[grpo] tool eval skipped: {type(exc).__name__}: {exc}")

    return out


@torch.no_grad()
def evaluate_grpo(model: Model, cfg: Config, tok, device: torch.device) -> tuple[float, dict[str, float]]:
    benchmarks = _eval_split_examples(cfg)
    was_training = model.training
    model.eval()
    eval_budget = max(_effort_budget(cfg, "medium"), int(getattr(cfg, "grpo_max_new_tokens", 512)))
    max_prompt = max(1, cfg.max_seq_len - min(eval_budget, cfg.max_seq_len - 1))
    scores: dict[str, float] = {}
    eval_batch = max(1, int(getattr(cfg, "grpo_rollout_prompts", 8)) * max(1, int(getattr(cfg, "grpo_group_size", 8)) // 2))
    for name, items in benchmarks.items():
        correct = 0
        prompt_ids_all = []
        answers_all = []
        for entry in items:
            if len(entry) == 3:
                question, ans, extra_sys = entry
            else:
                question, ans, extra_sys = entry[0], entry[1], ""
            sys_content = effort_system_prompt("medium")
            if extra_sys:
                sys_content = f"{sys_content}\n\n{extra_sys}"
            prompt_text = tok.apply_chat_template(
                [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": question},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids_all.append(tok(prompt_text, add_special_tokens=False).input_ids[-max_prompt:])
            answers_all.append(ans)
        for b0 in range(0, len(prompt_ids_all), eval_batch):
            sub_p = prompt_ids_all[b0 : b0 + eval_batch]
            sub_a = answers_all[b0 : b0 + eval_batch]
            comps = _sample_multi_prompts(model, tok, sub_p, 1, eval_budget, 0.0, device)
            for comp_group, ans in zip(comps, sub_a):
                comp_ids = comp_group[0] if comp_group else []
                decoded = tok.decode(comp_ids, skip_special_tokens=True)
                if isinstance(ans, list):
                    pred = extract_tool_calls(decoded)
                    if pred is not None and pred == ans:
                        correct += 1
                else:
                    pred = extract_answer(decoded)
                    if pred == ans:
                        correct += 1
        scores[f"{name}_acc"] = correct / len(items)
    try:
        lm_loss, _ = evaluate_lm(model, cfg, tok, device)
        if lm_loss == lm_loss:
            scores["lm_loss"] = lm_loss
    except Exception as exc:
        print(f"[grpo] general lm eval skipped: {type(exc).__name__}: {exc}")
    if was_training:
        model.train()
    acc_vals = [v for k, v in scores.items() if k.endswith("_acc")]
    if not acc_vals:
        return float("nan"), scores
    return sum(acc_vals) / len(acc_vals), scores


def save_grpo_checkpoint(path: str, step: int, model: Model, ref_model: Model | None, optimizer: torch.optim.Optimizer, cfg: Config, *, complete: bool = False, metrics: dict | None = None) -> None:
    extra = dict(
        optimizer=optimizer.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    if ref_model is not None:
        extra["ref_model"] = ref_model.state_dict()
    payload = build_payload(cfg, "grpo", step, model, complete=complete, metrics=metrics, **extra)
    save_payload(path, payload)


def train_grpo(cfg: Config, tok, device: torch.device | None = None, checkpoint: str | None = None) -> Model:
    rank, world, local_rank, is_ddp = _dist_info()
    is_main = rank == 0
    if device is None:
        if torch.cuda.is_available():
            if is_ddp:
                torch.cuda.set_device(local_rank)
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif is_ddp and device.type == "cuda":
        torch.cuda.set_device(local_rank)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    ckpt_payload = torch.load(checkpoint, map_location=device, weights_only=False) if (checkpoint and os.path.exists(checkpoint)) else None
    rl_overrides = {"use_mtp": False}
    if isinstance(ckpt_payload, dict) and isinstance(ckpt_payload.get("config"), dict):
        for k in ("max_seq_len", "rope_theta", "rope_scaling_factor", "rope_original_max_len", "rope_yarn_beta_fast", "rope_yarn_beta_slow"):
            if hasattr(cfg, k) and ckpt_payload["config"].get(k) is not None:
                rl_overrides[k] = ckpt_payload["config"][k]
    use_ref = float(getattr(cfg, "grpo_kl_coef", 0.0)) > 0.0
    rl_cfg = Config(**{**vars(cfg), **rl_overrides})
    model = Model(rl_cfg).to(device)
    ref_model = Model(rl_cfg).to(device) if use_ref else None
    start_step = 0
    optimizer = build_adamw(model, lr=cfg.grpo_lr, weight_decay=0.0)
    if ckpt_payload is not None:
        if isinstance(ckpt_payload, dict) and "model" in ckpt_payload:
            clean_m = {k: v for k, v in _strip_compile_prefix(ckpt_payload["model"]).items() if not k.startswith("mtp.")}
            model.load_state_dict(clean_m)
            if ckpt_payload.get("stage") == "grpo" and "optimizer" in ckpt_payload:
                if ref_model is not None:
                    if "ref_model" in ckpt_payload:
                        clean_r = {k: v for k, v in _strip_compile_prefix(ckpt_payload["ref_model"]).items() if not k.startswith("mtp.")}
                        ref_model.load_state_dict(clean_r)
                    else:
                        ref_model.load_state_dict(model.state_dict())
                optimizer.load_state_dict(ckpt_payload["optimizer"])
                start_step = int(ckpt_payload.get("step", 0))
                if "rng_torch" in ckpt_payload:
                    torch.set_rng_state(ckpt_payload["rng_torch"].cpu())
                if ckpt_payload.get("rng_cuda") is not None and torch.cuda.is_available():
                    cuda_states = [s.cpu() for s in ckpt_payload["rng_cuda"]]
                    if len(cuda_states) == torch.cuda.device_count():
                        torch.cuda.set_rng_state_all(cuda_states)
                    elif cuda_states:
                        torch.cuda.set_rng_state(cuda_states[0])
            elif ref_model is not None:
                ref_model.load_state_dict(model.state_dict())
        else:
            load_model_checkpoint(checkpoint, model, device)
            if ref_model is not None:
                ref_model.load_state_dict(model.state_dict())
    elif ref_model is not None:
        ref_model.load_state_dict(model.state_dict())
    cfg = rl_cfg
    _sync_tied_embeddings(model)
    if ref_model is not None:
        _sync_tied_embeddings(ref_model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    if is_ddp:
        torch.manual_seed(cfg.seed + rank * 1009)
    total_steps = max(1, cfg.grpo_steps)
    if start_step >= total_steps:
        if is_main:
            status = read_status(cfg, "grpo")
            save_status(cfg, "grpo", complete=True, step=start_step, metric_name=status.get("metric_name", "val_acc"), latest_metric=status.get("latest_metric"), best_metric=status.get("best_metric"))
        return model
    warmup_steps = min(cfg.grpo_warmup_steps, total_steps)
    min_ratio = cfg.grpo_min_lr / cfg.grpo_lr if cfg.grpo_lr > 0 else 1.0
    clip_eps_low = cfg.grpo_clip_eps
    clip_eps_high = getattr(cfg, "grpo_clip_eps_high", cfg.grpo_clip_eps)
    loss_type = str(getattr(cfg, "grpo_loss_type", "sapo"))
    tau_pos = float(getattr(cfg, "grpo_tau_pos", 1.0))
    tau_neg = float(getattr(cfg, "grpo_tau_neg", 1.05))
    max_resample_factor = max(1, getattr(cfg, "grpo_max_resample_factor", 4))
    eval_interval = getattr(cfg, "grpo_eval_interval", 25)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    stream_epoch = start_step + rank * 100_003
    prompt_iter = iter(_prompt_stream(cfg, seed_offset=stream_epoch))
    effort_rng = random.Random(cfg.seed + start_step + 77 + rank * 997)
    max_prompt = max(1, cfg.max_seq_len - min(cfg.grpo_max_new_tokens, cfg.max_seq_len - 1))
    save_interval = getattr(cfg, "grpo_save_interval", 0)
    latest_path, best_path, _ = stage_paths(cfg, "grpo")
    status = read_status(cfg, "grpo") if is_main else {}
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    local_target = max(1, (cfg.grpo_prompts_per_step + world - 1) // world) if is_ddp else cfg.grpo_prompts_per_step
    start = time.time()
    model.train()
    saved_final = False
    last_completed = start_step
    for step in range(start_step + 1, total_steps + 1):
        mult = _lr_multiplier(step, total_steps, warmup_steps, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = cfg.grpo_lr * mult
        optimizer.zero_grad(set_to_none=True)
        reward_sum = 0.0
        reward_count = 0
        loss_sum = 0.0
        active_groups = []
        max_attempts = local_target * max_resample_factor
        rollout_prompts = max(1, int(getattr(cfg, "grpo_rollout_prompts", local_target)))
        attempts_used = 0
        while len(active_groups) < local_target and attempts_used < max_attempts:
            batch_p = min(rollout_prompts, max_attempts - attempts_used)
            candidates = []
            for _ in range(batch_p):
                try:
                    question, answer, extra_sys = next(prompt_iter)
                except StopIteration:
                    stream_epoch += 1
                    prompt_iter = iter(_prompt_stream(cfg, seed_offset=stream_epoch))
                    try:
                        question, answer, extra_sys = next(prompt_iter)
                    except StopIteration as exc:
                        raise RuntimeError("No GRPO prompt sources available") from exc
                effort = effort_rng.choices(("low", "medium", "high"), weights=(0.3, 0.4, 0.3), k=1)[0]
                sys_content = effort_system_prompt(effort)
                if extra_sys:
                    sys_content = f"{sys_content}\n\n{extra_sys}"
                prompt_text = tok.apply_chat_template(
                    [
                        {"role": "system", "content": sys_content},
                        {"role": "user", "content": question},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
                if len(prompt_ids) > max_prompt:
                    prompt_ids = prompt_ids[-max_prompt:]
                candidates.append((prompt_ids, answer, effort))
            attempts_used += len(candidates)
            needed = local_target - len(active_groups)
            accepted, b_rsum, b_rcnt = _score_candidate_batch(
                model, ref_model, tok, candidates, needed, cfg, device
            )
            reward_sum += b_rsum
            reward_count += b_rcnt
            active_groups.extend(accepted)
        total_tokens = sum(int(old_logp.numel()) for _, rollouts, _ in active_groups for _, old_logp, _, _, _ in rollouts)
        local_seqs = sum(len(rollouts) for _, rollouts, _ in active_groups)
        if is_ddp:
            cnt_t = torch.tensor([float(local_seqs), float(total_tokens)], device=device, dtype=torch.float64)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            global_seqs = int(cnt_t[0].item())
            global_tokens = int(cnt_t[1].item())
        else:
            global_seqs = local_seqs
            global_tokens = total_tokens
        if global_seqs > 0 and global_tokens > 0:
            if total_tokens > 0 and local_seqs > 0:
                for prompt_ids, rollouts, advantages in active_groups:
                    comp_list = [r[0] for r in rollouts]
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        new_logps = _completion_logprobs_batch(model, prompt_ids, comp_list, device)
                        group_loss = torch.zeros((), dtype=torch.float32, device=device)
                        for new_logp, (_, old_logp, ref_logp, _, _), adv in zip(new_logps, rollouts, advantages):
                            n_tok = int(new_logp.numel())
                            if n_tok == 0:
                                continue
                            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                            kl_tok = _kl_k3(new_logp, ref_logp) if use_ref else torch.zeros_like(new_logp)
                            if loss_type == "sapo":
                                ratio = torch.exp((new_logp - old_logp).clamp(min=-20.0, max=20.0))
                                tau = tau_pos if adv >= 0.0 else tau_neg
                                pg_tok = -(4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_t
                                tok_loss = pg_tok.sum() + cfg.grpo_kl_coef * kl_tok.sum()
                                loss_piece = tok_loss / global_tokens
                                loss_sum += float(tok_loss.item())
                            elif loss_type == "cispo":
                                ratio = torch.exp((new_logp - old_logp).clamp(min=-20.0, max=20.0))
                                clipped_is = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high).detach()
                                pg_tok = -(clipped_is * new_logp * adv_t)
                                tok_loss = pg_tok.sum() + cfg.grpo_kl_coef * kl_tok.sum()
                                loss_piece = tok_loss / global_tokens
                                loss_sum += float(tok_loss.item())
                            elif loss_type == "gspo":
                                seq_ratio = torch.exp((new_logp - old_logp).mean().clamp(min=-20.0, max=20.0))
                                pg_seq = -torch.min(
                                    seq_ratio * adv_t,
                                    torch.clamp(seq_ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high) * adv_t,
                                )
                                seq_loss = pg_seq + cfg.grpo_kl_coef * kl_tok.mean()
                                loss_piece = seq_loss / global_seqs
                                loss_sum += float(seq_loss.item()) * n_tok
                            else:
                                ratio = torch.exp((new_logp - old_logp).clamp(min=-20.0, max=20.0))
                                pg_tok = -torch.min(
                                    ratio * adv_t,
                                    torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high) * adv_t,
                                )
                                tok_loss = pg_tok.sum() + cfg.grpo_kl_coef * kl_tok.sum()
                                loss_piece = tok_loss / global_tokens
                                loss_sum += float(tok_loss.item())
                            group_loss = group_loss + loss_piece
                    if group_loss.requires_grad:
                        group_loss.backward()
            if is_ddp:
                for p in model.parameters():
                    if p.requires_grad:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        last_completed = step
        if is_ddp:
            stats = torch.tensor([reward_sum, float(reward_count), loss_sum, float(len(active_groups))], device=device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            g_rsum, g_rcnt, g_lsum, g_groups = float(stats[0].item()), int(stats[1].item()), float(stats[2].item()), int(stats[3].item())
        else:
            g_rsum, g_rcnt, g_lsum, g_groups = reward_sum, reward_count, loss_sum, len(active_groups)
        avg_reward = g_rsum / max(1, g_rcnt)
        avg_loss = g_lsum / max(1, global_tokens)
        metrics = {"reward": avg_reward, "loss": avg_loss}
        if is_main and (step == 1 or step % cfg.log_interval == 0 or step == total_steps):
            elapsed = max(time.time() - start, 1e-9)
            print(
                f"grpo step {step}/{total_steps} | reward {avg_reward:.4f} | "
                f"loss {avg_loss:.4f} | groups {g_groups}/{local_target * world} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {elapsed:.1f}s"
            )
        need_eval = eval_interval > 0 and (step % eval_interval == 0 or step == total_steps)
        need_save = (save_interval > 0 and step % save_interval == 0 and step != total_steps) or step == total_steps
        if is_main and need_eval:
            val_acc, eval_scores = evaluate_grpo(model, cfg, tok, device)
            if val_acc == val_acc:
                parts = [f"val_acc {val_acc:.4f}"] + [f"{k} {v:.4f}" for k, v in sorted(eval_scores.items())]
                print(f"[grpo eval step {step}] " + " | ".join(parts))
                metric_name = "val_acc"
                latest_metric = val_acc
                metrics["val_acc"] = val_acc
                metrics.update(eval_scores)
                if best_metric is None or val_acc > best_metric:
                    best_metric = val_acc
                    save_grpo_checkpoint(best_path, step, model, ref_model, optimizer, cfg, complete=False, metrics=metrics)
            was_tr = model.training
            try:
                model.eval()
                t1_txt = tok.apply_chat_template([{"role": "system", "content": effort_system_prompt("medium")}, {"role": "user", "content": "Hi!"}], tokenize=False, add_generation_prompt=True)
                t1_ids = _sample_completion(model, tok, tok(t1_txt, add_special_tokens=False).input_ids, 96, 0.0, device)
                t1_out = tok.decode(t1_ids, skip_special_tokens=True).strip()
                t1_clean = t1_out.split("</think>")[-1].strip() if "</think>" in t1_out else t1_out
                t2_txt = tok.apply_chat_template([{"role": "system", "content": effort_system_prompt("medium")}, {"role": "user", "content": "Hi!"}, {"role": "assistant", "content": t1_clean}, {"role": "user", "content": "What is 3 squared?"}], tokenize=False, add_generation_prompt=True)
                t2_ids = _sample_completion(model, tok, tok(t2_txt, add_special_tokens=False).input_ids, 128, 0.0, device)
                t2_out = tok.decode(t2_ids, skip_special_tokens=True).strip()
                print(f"[grpo chat step {step}] T1: {t1_out.replace(chr(10), ' ')[:120]} || T2: {t2_out.replace(chr(10), ' ')[:160]}")
            except Exception:
                pass
            finally:
                if was_tr:
                    model.train()
        if is_main and save_interval > 0 and step % save_interval == 0 and step != total_steps:
            save_grpo_checkpoint(latest_path, step, model, ref_model, optimizer, cfg, complete=False, metrics=metrics)
            save_status(cfg, "grpo", complete=False, step=step, metric_name=metric_name or "reward", latest_metric=latest_metric if latest_metric is not None else avg_reward, best_metric=best_metric)
        if is_main and step == total_steps:
            if best_metric is None:
                metric_name = "reward"
                latest_metric = avg_reward
                best_metric = avg_reward
                save_grpo_checkpoint(best_path, step, model, ref_model, optimizer, cfg, complete=False, metrics=metrics)
            elif latest_metric is None:
                latest_metric = avg_reward
            save_grpo_checkpoint(latest_path, step, model, ref_model, optimizer, cfg, complete=True, metrics=metrics)
            save_status(cfg, "grpo", complete=True, step=step, metric_name=metric_name or "reward", latest_metric=latest_metric, best_metric=best_metric)
            saved_final = True
        if is_ddp and (need_eval or need_save):
            dist.barrier()
    if is_main and not saved_final:
        metrics = {"reward": latest_metric if latest_metric is not None else 0.0}
        save_grpo_checkpoint(latest_path, last_completed, model, ref_model, optimizer, cfg, complete=False, metrics=metrics)
        save_status(cfg, "grpo", complete=False, step=last_completed, metric_name=metric_name or "reward", latest_metric=latest_metric, best_metric=best_metric)
    return model


if __name__ == "__main__":
    import sys
    from tokenizer import load_tokenizer
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_grpo, _, _ = stage_paths(cfg, "grpo")
        opd_handoff = stage_handoff_path(cfg, "opd")
        sft_handoff = stage_handoff_path(cfg, "sft")
        handoff = opd_handoff if (getattr(cfg, "opd_teacher_model", None) and os.path.exists(opd_handoff)) else sft_handoff
        checkpoint = latest_grpo if os.path.exists(latest_grpo) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_grpo(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
    if dist.is_initialized():
        dist.destroy_process_group()
