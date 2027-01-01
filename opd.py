import os
import random
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from grpo import (
    _completion_logprobs_batch,
    _kl_k3,
    _prompt_stream,
    _sample_multi_prompts,
    _sync_tied_embeddings,
    evaluate_grpo,
)
from model import Model
from sft import effort_system_prompt
from train import _dist_info, _lr_multiplier, _strip_compile_prefix, build_adamw, load_model_checkpoint


def _tokenizers_compatible(student_tok, teacher_tok) -> bool:
    if teacher_tok is student_tok:
        return True
    try:
        probe = "Solve 2x + 3 = 11.\n<think>\n2x = 8\n</think>\n\\boxed{4}"
        s_ids = student_tok(probe, add_special_tokens=False).input_ids
        t_ids = teacher_tok(probe, add_special_tokens=False).input_ids
        return s_ids == t_ids
    except Exception:
        return False


def _supports_span_projection(student_tok, teacher_tok) -> bool:
    if not hasattr(student_tok, "batch_decode") or not bool(getattr(teacher_tok, "is_fast", False)):
        return False
    try:
        enc = teacher_tok("x", add_special_tokens=False, return_offsets_mapping=True)
        return hasattr(enc, "offset_mapping") and len(enc.offset_mapping) > 0
    except Exception:
        return False


def _special_token_id_set(tok) -> set[int]:
    ids: set[int] = set()
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tok, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|end|>"):
        try:
            cid = tok.convert_tokens_to_ids(marker)
            if isinstance(cid, int) and cid >= 0 and cid != getattr(tok, "unk_token_id", -1):
                ids.add(cid)
        except Exception:
            pass
    return ids


def _load_teacher_model(teacher_name: str, device: torch.device, use_bf16: bool, is_ddp: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    teacher_tok = AutoTokenizer.from_pretrained(teacher_name, trust_remote_code=True)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    if device.type != "cuda":
        teacher_model = AutoModelForCausalLM.from_pretrained(
            teacher_name,
            trust_remote_code=True,
            dtype=dtype,
        ).to(device)
        return teacher_model, teacher_tok
    try:
        import accelerate
        has_accelerate = accelerate is not None
    except ImportError:
        has_accelerate = False
    if not has_accelerate:
        teacher_model = AutoModelForCausalLM.from_pretrained(
            teacher_name,
            trust_remote_code=True,
            dtype=dtype,
        ).to(device)
        return teacher_model, teacher_tok
    if is_ddp:
        try:
            teacher_model = AutoModelForCausalLM.from_pretrained(
                teacher_name,
                trust_remote_code=True,
                dtype=dtype,
                device_map={"": device},
            )
            return teacher_model, teacher_tok
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_name,
        trust_remote_code=True,
        dtype=dtype,
        device_map="auto",
    )
    return teacher_model, teacher_tok


@torch.no_grad()
def _teacher_token_logprobs_aligned(
    teacher_model,
    prompt_ids: list[int],
    comp_list: list[list[int]],
    device: torch.device,
    use_bf16: bool,
) -> list[torch.Tensor]:
    if not comp_list:
        return []
    prompt_len = len(prompt_ids)
    max_comp = max((len(c) for c in comp_list), default=0)
    if max_comp == 0:
        return [torch.empty(0, dtype=torch.float32, device=device) for _ in comp_list]
    t_device = next(teacher_model.parameters()).device
    batch_size = len(comp_list)
    total_len = prompt_len + max_comp
    pad_id = int(getattr(getattr(teacher_model, "config", None), "pad_token_id", None) or 0)
    seq = torch.full((batch_size, total_len), pad_id, dtype=torch.long, device=t_device)
    attn_mask = torch.zeros((batch_size, total_len), dtype=torch.long, device=t_device)
    prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=t_device)
    for i, comp in enumerate(comp_list):
        seq[i, :prompt_len] = prompt_t
        attn_mask[i, :prompt_len] = 1
        if comp:
            seq[i, prompt_len : prompt_len + len(comp)] = torch.tensor(comp, dtype=torch.long, device=t_device)
            attn_mask[i, prompt_len : prompt_len + len(comp)] = 1
    with torch.autocast(device_type=t_device.type, dtype=torch.bfloat16, enabled=(use_bf16 and t_device.type == "cuda")):
        if isinstance(teacher_model, Model):
            out = teacher_model(seq[:, :-1], key_padding_mask=attn_mask[:, :-1].bool(), use_cache=False)
        else:
            out = teacher_model(input_ids=seq[:, :-1], attention_mask=attn_mask[:, :-1], use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out
    comp_logits = logits[:, prompt_len - 1 : prompt_len - 1 + max_comp, :].float()
    log_probs = F.log_softmax(comp_logits, dim=-1)
    targets = seq[:, prompt_len : prompt_len + max_comp].to(comp_logits.device)
    gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    results: list[torch.Tensor] = []
    for i, comp in enumerate(comp_list):
        results.append(gathered[i, : len(comp)].to(device=device, dtype=torch.float32))
    return results


@torch.no_grad()
def _teacher_token_logprobs_span_aligned(
    teacher_model,
    teacher_tok,
    student_tok,
    special_ids: set[int],
    messages: list[dict[str, str]],
    comp_list: list[list[int]],
    device: torch.device,
    use_bf16: bool,
) -> list[torch.Tensor]:
    if not comp_list:
        return []
    t_device = next(teacher_model.parameters()).device
    try:
        prompt_text = teacher_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
    prompt_ids = teacher_tok(prompt_text, add_special_tokens=False).input_ids
    results = [torch.zeros(len(c), dtype=torch.float32, device=device) for c in comp_list]
    if not prompt_ids:
        return results
    max_len = int(getattr(getattr(teacher_model, "config", None), "max_position_embeddings", 8192) or 8192)
    pad_id = int(getattr(getattr(teacher_model, "config", None), "pad_token_id", None) or getattr(teacher_tok, "pad_token_id", None) or 0)
    built: list[tuple[int, list[int], int, int, list[int], list[tuple[int, int]], list[tuple[int, int]]]] = []
    for idx, comp in enumerate(comp_list):
        clean_pos = [i for i, tid in enumerate(comp) if tid not in special_ids]
        if not clean_pos:
            continue
        clean_ids = [comp[i] for i in clean_pos]
        full_text = student_tok.decode(clean_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not full_text:
            continue
        s_spans: list[tuple[int, int]] | None = None
        if bool(getattr(student_tok, "is_fast", False)):
            try:
                s_enc = student_tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
                if len(s_enc.input_ids) == len(clean_ids):
                    s_spans = list(s_enc.offset_mapping)
            except Exception:
                s_spans = None
        if s_spans is None:
            prefixes = student_tok.batch_decode(
                [clean_ids[: k + 1] for k in range(len(clean_ids))],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            full_text = prefixes[-1] if prefixes else ""
            if not full_text:
                continue
            s_spans = []
            prev = 0
            for p in prefixes:
                cur = max(prev, len(p))
                s_spans.append((prev, cur))
                prev = cur
        t_enc = teacher_tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = list(t_enc.input_ids)
        t_spans = list(t_enc.offset_mapping)
        if not t_ids:
            continue
        if len(t_ids) >= max_len:
            t_ids = t_ids[: max_len - 1]
            t_spans = t_spans[: max_len - 1]
        keep_p = max(1, max_len - len(t_ids))
        p_ids = prompt_ids[-keep_p:]
        full_ids = (p_ids + t_ids)[:max_len]
        c_start = len(p_ids)
        c_len = len(full_ids) - c_start
        if c_len > 0:
            built.append((idx, full_ids, c_start, c_len, clean_pos, s_spans, t_spans[:c_len]))
    if not built:
        return results
    batch_max = max(len(item[1]) for item in built)
    seq = torch.full((len(built), batch_max), pad_id, dtype=torch.long, device=t_device)
    attn_mask = torch.zeros((len(built), batch_max), dtype=torch.long, device=t_device)
    for b_i, (_, full_ids, _, _, _, _, _) in enumerate(built):
        seq[b_i, : len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=t_device)
        attn_mask[b_i, : len(full_ids)] = 1
    with torch.autocast(device_type=t_device.type, dtype=torch.bfloat16, enabled=(use_bf16 and t_device.type == "cuda")):
        if isinstance(teacher_model, Model):
            out = teacher_model(seq[:, :-1], key_padding_mask=attn_mask[:, :-1].bool(), use_cache=False)
        else:
            out = teacher_model(input_ids=seq[:, :-1], attention_mask=attn_mask[:, :-1], use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out
    for b_i, (orig_idx, _, c_start, c_len, clean_pos, s_spans, t_spans) in enumerate(built):
        c_logits = logits[b_i, c_start - 1 : c_start - 1 + c_len, :].float()
        lps = F.log_softmax(c_logits, dim=-1)
        tgt = seq[b_i, c_start : c_start + c_len].to(c_logits.device)
        t_lp_list = lps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).detach().cpu().tolist()
        if isinstance(t_lp_list, float):
            t_lp_list = [t_lp_list]
        proj = [0.0] * len(comp_list[orig_idx])
        j = 0
        n_t = len(t_spans)
        for idx_clean, (sa, sb) in enumerate(s_spans):
            if sb <= sa:
                continue
            while j < n_t and t_spans[j][1] <= sa:
                j += 1
            k = j
            acc = 0.0
            while k < n_t and t_spans[k][0] < sb:
                ta, tb = t_spans[k]
                if tb > ta:
                    ov = min(sb, tb) - max(sa, ta)
                    if ov > 0:
                        acc += (ov / (tb - ta)) * float(t_lp_list[k])
                k += 1
            proj[clean_pos[idx_clean]] = acc
        results[orig_idx] = torch.tensor(proj, dtype=torch.float32, device=device)
    return results


@torch.no_grad()
def _teacher_seq_mean_logprobs_cross(
    teacher_model,
    teacher_tok,
    student_tok,
    messages: list[dict[str, str]],
    comp_list: list[list[int]],
    use_bf16: bool,
) -> list[float]:
    if not comp_list:
        return []
    t_device = next(teacher_model.parameters()).device
    try:
        prompt_text = teacher_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
    prompt_ids = teacher_tok(prompt_text, add_special_tokens=False).input_ids
    if not prompt_ids:
        return [0.0 for _ in comp_list]
    max_len = int(getattr(getattr(teacher_model, "config", None), "max_position_embeddings", 8192) or 8192)
    pad_id = int(getattr(getattr(teacher_model, "config", None), "pad_token_id", None) or getattr(teacher_tok, "pad_token_id", None) or 0)
    built: list[tuple[int, list[int], int, int]] = []
    scores = [0.0 for _ in comp_list]
    for idx, comp in enumerate(comp_list):
        comp_text = student_tok.decode(comp, skip_special_tokens=True)
        comp_ids = teacher_tok(comp_text, add_special_tokens=False).input_ids
        if not comp_ids:
            continue
        keep_p = max(1, max_len - len(comp_ids))
        p_ids = prompt_ids[-keep_p:]
        full_ids = (p_ids + comp_ids)[:max_len]
        c_start = len(p_ids)
        c_len = len(full_ids) - c_start
        if c_len > 0:
            built.append((idx, full_ids, c_start, c_len))
    if not built:
        return scores
    batch_max = max(len(item[1]) for item in built)
    seq = torch.full((len(built), batch_max), pad_id, dtype=torch.long, device=t_device)
    attn_mask = torch.zeros((len(built), batch_max), dtype=torch.long, device=t_device)
    for b_i, (_, full_ids, _, _) in enumerate(built):
        seq[b_i, : len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=t_device)
        attn_mask[b_i, : len(full_ids)] = 1
    with torch.autocast(device_type=t_device.type, dtype=torch.bfloat16, enabled=(use_bf16 and t_device.type == "cuda")):
        if isinstance(teacher_model, Model):
            out = teacher_model(seq[:, :-1], key_padding_mask=attn_mask[:, :-1].bool(), use_cache=False)
        else:
            out = teacher_model(input_ids=seq[:, :-1], attention_mask=attn_mask[:, :-1], use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out
    for b_i, (orig_idx, _, c_start, c_len) in enumerate(built):
        c_logits = logits[b_i, c_start - 1 : c_start - 1 + c_len, :].float()
        lps = F.log_softmax(c_logits, dim=-1)
        tgt = seq[b_i, c_start : c_start + c_len].to(c_logits.device)
        scores[orig_idx] = float(lps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())
    return scores


def save_opd_checkpoint(
    path: str,
    step: int,
    model: Model,
    ref_model: Model | None,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    *,
    stage: str = "opd",
    complete: bool = False,
    metrics: dict | None = None,
) -> None:
    extra = dict(
        optimizer=optimizer.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    if ref_model is not None:
        extra["ref_model"] = ref_model.state_dict()
    payload = build_payload(
        cfg,
        stage,
        step,
        model,
        complete=complete,
        metrics=metrics,
        **extra,
    )
    save_payload(path, payload)


def train_opd(
    cfg: Config,
    tok,
    device: torch.device | None = None,
    checkpoint: str | None = None,
    teacher_model=None,
    teacher_tok=None,
) -> Model:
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
    teacher_name = getattr(cfg, "opd_teacher_model", None)
    opd_overrides = {"use_mtp": False} if hasattr(cfg, "use_mtp") else {}
    if teacher_model is None and not teacher_name:
        if is_main:
            print("[opd] skipped: opd_teacher_model is not set")
        return Model(Config(**{**vars(cfg), **opd_overrides})).to(device)

    torch.manual_seed(cfg.seed + 2048)
    ckpt_payload = torch.load(checkpoint, map_location=device, weights_only=False) if (checkpoint and os.path.exists(checkpoint)) else None
    if isinstance(ckpt_payload, dict) and isinstance(ckpt_payload.get("config"), dict):
        for k in ("max_seq_len", "rope_theta", "rope_scaling_factor", "rope_original_max_len", "rope_yarn_beta_fast", "rope_yarn_beta_slow"):
            if hasattr(cfg, k) and ckpt_payload["config"].get(k) is not None:
                opd_overrides[k] = ckpt_payload["config"][k]
    kl_coef = float(getattr(cfg, "opd_kl_coef", 0.0))
    use_ref = kl_coef > 0.0
    opd_cfg = Config(**{**vars(cfg), **opd_overrides})
    model = Model(opd_cfg).to(device)
    ref_model = Model(opd_cfg).to(device) if use_ref else None
    optimizer = build_adamw(model, lr=float(getattr(cfg, "opd_lr", 8e-6)), weight_decay=0.0)
    start_step = 0

    if ckpt_payload is not None:
        if isinstance(ckpt_payload, dict) and "model" in ckpt_payload:
            clean_m = {k: v for k, v in _strip_compile_prefix(ckpt_payload["model"]).items() if not k.startswith("mtp.")}
            model.load_state_dict(clean_m)
            if ckpt_payload.get("stage") == "opd" and "optimizer" in ckpt_payload:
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

    _sync_tied_embeddings(model)
    if ref_model is not None:
        _sync_tied_embeddings(ref_model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    if is_ddp:
        torch.manual_seed(cfg.seed + 2048 + rank * 1009)

    total_steps = max(1, int(getattr(cfg, "opd_steps", 1000)))
    latest_path, best_path, _ = stage_paths(cfg, "opd")
    status = read_status(cfg, "opd") if is_main else {}
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    if start_step >= total_steps:
        if is_main:
            save_status(cfg, "opd", complete=True, step=start_step, metric_name=metric_name or "val_acc", latest_metric=latest_metric, best_metric=best_metric)
        return model

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if teacher_model is None:
        teacher_model, teacher_tok = _load_teacher_model(teacher_name, device, use_bf16, is_ddp)
    if teacher_tok is None:
        teacher_tok = tok
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    aligned_tok = _tokenizers_compatible(tok, teacher_tok)
    span_tok = (not aligned_tok) and _supports_span_projection(tok, teacher_tok)
    dense_tok = aligned_tok or span_tok
    special_ids = _special_token_id_set(tok)
    if aligned_tok:
        mode_tag = "token-level reverse-KL"
    elif span_tok:
        mode_tag = "span-projected token-level reverse-KL"
    else:
        mode_tag = "cross-tokenizer sequence reverse-KL"
    if is_main:
        print(f"[opd] mode={mode_tag} | teacher={teacher_name or type(teacher_model).__name__} | world={world}", flush=True)

    prompts_per_step = max(1, int(getattr(cfg, "opd_prompts_per_step", 4)))
    local_prompts = max(1, (prompts_per_step + world - 1) // world) if is_ddp else prompts_per_step
    group_size = max(1, int(getattr(cfg, "opd_group_size", 4)))
    opd_lr = float(getattr(cfg, "opd_lr", 5e-6))
    opd_min_lr = float(getattr(cfg, "opd_min_lr", 5e-7))
    warmup_steps = min(int(getattr(cfg, "opd_warmup_steps", 50)), total_steps)
    adv_clip = float(getattr(cfg, "opd_adv_clip", 5.0))
    max_new = max(16, int(getattr(cfg, "opd_max_new_tokens", 1024)))
    temperature = float(getattr(cfg, "opd_temperature", 0.85))
    tau_pos = float(getattr(cfg, "grpo_tau_pos", 1.0))
    tau_neg = float(getattr(cfg, "grpo_tau_neg", 1.05))
    eval_interval = int(getattr(cfg, "opd_eval_interval", 100))
    save_interval = int(getattr(cfg, "opd_save_interval", 100))
    min_ratio = opd_min_lr / opd_lr if opd_lr > 0 else 1.0
    max_prompt = max(1, opd_cfg.max_seq_len - min(max_new, opd_cfg.max_seq_len - 1))

    stream_epoch = start_step + 31 + rank * 100_003
    prompt_iter = iter(_prompt_stream(opd_cfg, seed_offset=stream_epoch))
    effort_rng = random.Random(opd_cfg.seed + start_step + 503 + rank * 997)
    t0 = time.time()
    model.train()

    for step in range(start_step + 1, total_steps + 1):
        mult = _lr_multiplier(step, total_steps, warmup_steps, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = opd_lr * mult
        optimizer.zero_grad(set_to_none=True)

        step_loss_tok_sum = 0.0
        step_rkl_tok_sum = 0.0
        local_seqs = 0
        local_active_tokens = 0.0
        cand_prompts: list[list[int]] = []
        cand_messages: list[list[dict[str, str]]] = []
        cand_t_prompts: list[list[int]] = []
        native_teacher = not isinstance(teacher_model, Model)

        for _ in range(local_prompts):
            try:
                item = next(prompt_iter)
            except StopIteration:
                stream_epoch += 1
                prompt_iter = iter(_prompt_stream(opd_cfg, seed_offset=stream_epoch))
                item = next(prompt_iter)
            question = item[0]
            extra_sys = item[2] if len(item) >= 3 else ""
            effort = effort_rng.choices(("low", "medium", "high"), weights=(0.3, 0.5, 0.2), k=1)[0]
            sys_content = effort_system_prompt(effort)
            if extra_sys:
                sys_content = f"{sys_content}\n\n{extra_sys}"
            messages = [{"role": "system", "content": sys_content}, {"role": "user", "content": question}]
            t_messages = (
                [{"role": "system", "content": extra_sys}, {"role": "user", "content": question}]
                if extra_sys
                else [{"role": "user", "content": question}]
            ) if native_teacher else messages
            prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids[-max_prompt:]
            if aligned_tok and native_teacher:
                try:
                    t_text = teacher_tok.apply_chat_template(t_messages, tokenize=False, add_generation_prompt=True)
                except Exception:
                    t_text = prompt_text
                t_prompt_ids = teacher_tok(t_text, add_special_tokens=False).input_ids[-max_prompt:] or prompt_ids
            else:
                t_prompt_ids = prompt_ids
            cand_prompts.append(prompt_ids)
            cand_messages.append(t_messages)
            cand_t_prompts.append(t_prompt_ids)

        was_tr = model.training
        model.eval()
        sampled_groups = _sample_multi_prompts(model, tok, cand_prompts, group_size, max_new, temperature, device)
        if was_tr:
            model.train()

        prompt_batches: list[tuple[list[int], list[int], list[dict[str, str]], list[list[int]]]] = []
        for prompt_ids, t_prompt_ids, t_messages, comp_group in zip(cand_prompts, cand_t_prompts, cand_messages, sampled_groups):
            comp_list = [c for c in comp_group if len(c) > 0]
            if comp_list:
                prompt_batches.append((prompt_ids, t_prompt_ids, t_messages, comp_list))
                local_seqs += len(comp_list)
                for comp in comp_list:
                    if dense_tok:
                        n_act = sum(0.0 if tid in special_ids else 1.0 for tid in comp)
                        local_active_tokens += max(1.0, n_act)
                    else:
                        local_active_tokens += float(len(comp))

        if is_ddp:
            cnt_t = torch.tensor([float(local_seqs), float(local_active_tokens)], device=device, dtype=torch.float64)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            global_seqs = int(cnt_t[0].item())
            global_tokens = max(1.0, float(cnt_t[1].item()))
        else:
            global_seqs = local_seqs
            global_tokens = max(1.0, float(local_active_tokens))

        if global_seqs > 0:
            if local_seqs > 0:
                for prompt_ids, t_prompt_ids, messages, comp_list in prompt_batches:
                    with torch.no_grad():
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            old_logps = [lp.detach() for lp in _completion_logprobs_batch(model, prompt_ids, comp_list, device)]
                            if ref_model is not None:
                                ref_logps = [lp.detach() for lp in _completion_logprobs_batch(ref_model, prompt_ids, comp_list, device)]
                            else:
                                ref_logps = old_logps
                        if aligned_tok:
                            teacher_logps = _teacher_token_logprobs_aligned(teacher_model, t_prompt_ids, comp_list, device, use_bf16)
                            seq_advs = None
                        elif span_tok:
                            teacher_logps = _teacher_token_logprobs_span_aligned(
                                teacher_model, teacher_tok, tok, special_ids, messages, comp_list, device, use_bf16
                            )
                            seq_advs = None
                        else:
                            t_means = _teacher_seq_mean_logprobs_cross(teacher_model, teacher_tok, tok, messages, comp_list, use_bf16)
                            raw_advs = [tm - float(olp.mean().item()) if olp.numel() > 0 else 0.0 for tm, olp in zip(t_means, old_logps)]
                            mean_a = sum(raw_advs) / len(raw_advs)
                            seq_advs = [max(-adv_clip, min(adv_clip, a - mean_a)) for a in raw_advs]
                            teacher_logps = None

                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        new_logps = _completion_logprobs_batch(model, prompt_ids, comp_list, device)
                        group_loss = torch.zeros((), dtype=torch.float32, device=device)
                        for idx_c, (comp, new_lp, old_lp, ref_lp) in enumerate(zip(comp_list, new_logps, old_logps, ref_logps)):
                            n_tok = int(new_lp.numel())
                            if n_tok == 0:
                                continue
                            kl_tok = _kl_k3(new_lp, ref_lp) if use_ref else torch.zeros_like(new_lp)
                            ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
                            if dense_tok and teacher_logps is not None:
                                t_lp = teacher_logps[idx_c][:n_tok]
                                adv_tok = (t_lp - old_lp).clamp(min=-adv_clip, max=adv_clip)
                                tok_mask = torch.tensor(
                                    [0.0 if tid in special_ids else 1.0 for tid in comp[:n_tok]],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                if float(tok_mask.sum().item()) == 0.0:
                                    tok_mask = torch.ones_like(tok_mask)
                                tau_t = torch.where(adv_tok >= 0.0, torch.full_like(adv_tok, tau_pos), torch.full_like(adv_tok, tau_neg))
                                pg_tok = -(4.0 / tau_t) * torch.sigmoid(tau_t * (ratio - 1.0)) * adv_tok
                                tok_loss_sum = (pg_tok * tok_mask).sum() + kl_coef * (kl_tok * tok_mask).sum()
                                rkl_tok_sum = float(((old_lp - t_lp) * tok_mask).sum().item())
                            else:
                                adv_s = seq_advs[idx_c]
                                adv_t = torch.tensor(adv_s, dtype=torch.float32, device=device)
                                tau = tau_pos if adv_s >= 0.0 else tau_neg
                                pg_tok = -(4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_t
                                tok_loss_sum = pg_tok.sum() + kl_coef * kl_tok.sum()
                                rkl_tok_sum = -adv_s * n_tok
                            step_loss_tok_sum += float(tok_loss_sum.item())
                            step_rkl_tok_sum += rkl_tok_sum
                            group_loss = group_loss + tok_loss_sum / global_tokens
                    if group_loss.requires_grad:
                        group_loss.backward()
            if is_ddp:
                for p in model.parameters():
                    if p.requires_grad:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            torch.nn.utils.clip_grad_norm_(model.parameters(), opd_cfg.grad_clip)
            optimizer.step()

        if is_ddp:
            stats = torch.tensor([step_loss_tok_sum, step_rkl_tok_sum], device=device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            g_loss_sum, g_rkl_sum = float(stats[0].item()), float(stats[1].item())
        else:
            g_loss_sum, g_rkl_sum = step_loss_tok_sum, step_rkl_tok_sum
        avg_loss = g_loss_sum / global_tokens
        avg_rkl = g_rkl_sum / global_tokens
        metrics = {"loss": avg_loss, "rev_kl": avg_rkl}
        if is_main and (step == 1 or step % opd_cfg.log_interval == 0 or step == total_steps):
            print(
                f"opd step {step}/{total_steps} | loss {avg_loss:.4f} | rev_kl {avg_rkl:.4f} | "
                f"seqs {global_seqs} | lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s",
                flush=True,
            )

        need_eval = eval_interval > 0 and (step % eval_interval == 0 or step == total_steps)
        need_save = (save_interval > 0 and step % save_interval == 0 and step != total_steps) or step == total_steps
        if is_main and need_eval:
            val_acc, eval_scores = evaluate_grpo(model, opd_cfg, tok, device)
            if val_acc == val_acc:
                parts = [f"val_acc {val_acc:.4f}"] + [f"{k} {v:.4f}" for k, v in sorted(eval_scores.items())]
                print(f"[opd eval step {step}] " + " | ".join(parts), flush=True)
                metric_name = "val_acc"
                latest_metric = val_acc
                metrics["val_acc"] = val_acc
                metrics.update(eval_scores)
                if best_metric is None or val_acc > best_metric:
                    best_metric = val_acc
                    save_opd_checkpoint(best_path, step, model, ref_model, optimizer, opd_cfg, complete=False, metrics=metrics)

        if is_main and save_interval > 0 and step % save_interval == 0 and step != total_steps:
            save_opd_checkpoint(latest_path, step, model, ref_model, optimizer, opd_cfg, complete=False, metrics=metrics)
            save_status(
                cfg,
                "opd",
                complete=False,
                step=step,
                metric_name=metric_name or "rev_kl",
                latest_metric=latest_metric if latest_metric is not None else avg_rkl,
                best_metric=best_metric,
            )

        if is_main and step == total_steps:
            if best_metric is None:
                metric_name = "rev_kl"
                latest_metric = avg_rkl
                best_metric = avg_rkl
                save_opd_checkpoint(best_path, step, model, ref_model, optimizer, opd_cfg, complete=False, metrics=metrics)
            elif latest_metric is None:
                latest_metric = avg_rkl
            save_opd_checkpoint(latest_path, step, model, ref_model, optimizer, opd_cfg, complete=True, metrics=metrics)
            save_status(
                cfg,
                "opd",
                complete=True,
                step=step,
                metric_name=metric_name or "rev_kl",
                latest_metric=latest_metric,
                best_metric=best_metric,
            )
        if is_ddp and (need_eval or need_save):
            dist.barrier()

    return model


if __name__ == "__main__":
    import sys
    from tokenizer import load_tokenizer
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_opd, _, _ = stage_paths(cfg, "opd")
        handoff = stage_handoff_path(cfg, "sft")
        checkpoint = latest_opd if os.path.exists(latest_opd) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_opd(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
    if dist.is_initialized():
        dist.destroy_process_group()
