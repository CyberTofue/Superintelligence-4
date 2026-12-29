import contextlib
import datetime
import inspect
import math
import os
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from config import Config
from checkpoints import build_payload, read_status, save_payload, save_status, stage_paths
from data import build_eval_loader, build_loader, build_longctx_loader, dropped_sources
from model import Model, build_flex_masks

_ADAMW_HAS_FUSED = "fused" in inspect.signature(optim.AdamW).parameters

_POLAR_SWITCH_PS2_55 = (
    (
        (1, 0, 0, 1.0, -1.039372688617118, 0.0011376825939118764),
        (0, 1, 1, 164.07644513428048, 49.58061223879703, 0.000500089059050944),
        (1, 0, 0, 1.0, 4.238519015111072, 2.9096036081096996),
        (0, 1, 0, 1.0, -0.7099643179341211, -3.188845137257469),
        (1, 0, 1, 1.0, 0.10116427259090495, 0.36987195573416237),
    ),
    (
        (1, 0, 0, 3.6023274985419302, -6.053717133712312, 0.03621204508077079),
        (0, 1, 1, 1.0, 2.8221769622596162, 1.4534435713646865),
        (1, 0, 1, 1.0, 0.5287633553256361, -0.15855532053714858),
        (0, 1, 0, 1.0, -0.3880284725332113, -0.745819141374713),
        (1, 0, 1, 1.0, 2.072314176413394, 3.287628403409071),
    ),
)

_POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _dist_info() -> tuple[int, int, int, bool]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, 0, False
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=2))
    return rank, world, local_rank, True


def _orthogonalize(G: torch.Tensor, steps: int = 5, ortho: str = "polar_switch") -> torch.Tensor:
    X = G.float()
    norm = X.norm()
    if ortho == "polar_switch":
        X = (X / (norm + 1e-7)).to(torch.float16 if G.is_cuda else torch.float32)
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.transpose(0, 1)
        work = [None, None]
        for circuit in _POLAR_SWITCH_PS2_55:
            work[0] = X @ X.transpose(0, 1)
            for dst, src, add, alpha, beta, diag in circuit:
                B = torch.addmm(work[add], work[src], work[src], beta=beta, alpha=alpha)
                if diag != 0.0:
                    B.diagonal().add_(diag)
                work[dst] = B
            X = work[circuit[-1][0]] @ X
        if transposed:
            X = X.transpose(0, 1)
        return X.to(G.dtype)
    polar_express = ortho == "polar_express"
    scale = (norm * 1.01 + 1e-7) if polar_express else (norm + 1e-7)
    X = (X / scale).to(torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)
    if polar_express:
        for i in range(steps):
            a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
            A = X @ X.transpose(0, 1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            A = X @ X.transpose(0, 1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.transpose(0, 1)
    return X.to(G.dtype)


class Muon(optim.Optimizer):
    def __init__(self, params, lr: float = 4e-4, momentum: float = 0.95, weight_decay: float = 0.1, nesterov: bool = True, ns_steps: int = 5, cautious_wd: bool = True, ortho: str = "polar_switch", normuon: bool = True, beta2: float = 0.95):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            cautious_wd=cautious_wd,
            ortho=ortho,
            normuon=normuon,
            beta2=beta2,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(f"Muon requires >=2D parameters, got {p.shape}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            cautious_wd = group.get("cautious_wd", False)
            ortho = group.get("ortho", "polar_switch")
            normuon = group.get("normuon", True)
            beta2 = group.get("beta2", 0.95)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                update = _orthogonalize(update, group["ns_steps"], ortho=ortho)
                if normuon:
                    if "second_momentum_buffer" not in state:
                        state["second_momentum_buffer"] = torch.zeros_like(p[..., 0:1])
                    v_buf = state["second_momentum_buffer"]
                    vnorm = update.float().norm(dim=(-2, -1), keepdim=True)
                    v_mean = torch.mean(update.float() * update.float(), dim=-1, keepdim=True).to(v_buf.dtype)
                    v_buf.lerp_(v_mean, 1.0 - beta2)
                    scaled = update.float() / v_buf.float().sqrt().add_(1e-10)
                    vnorm_new = scaled.norm(dim=(-2, -1), keepdim=True)
                    update = (scaled * (vnorm / vnorm_new.add_(1e-10))).to(update.dtype)
                update = update * (0.2 * math.sqrt(max(p.size(0), p.size(1))))
                if wd:
                    if cautious_wd:
                        mask = (update * p >= 0).to(dtype=p.dtype)
                        p.addcmul_(p, mask, value=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


_MUON_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".o_proj.weight",
    ".g_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".proj.weight",
)


def build_adamw(model: Model, lr: float, weight_decay: float = 0.0, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8) -> optim.AdamW:
    decay = []
    nodecay = []
    seen = set()
    all_cuda = True
    for name, p in model.named_parameters():
        if not p.requires_grad or p in seen:
            continue
        seen.add(p)
        if not p.is_cuda:
            all_cuda = False
        if weight_decay > 0.0 and p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            decay.append(p)
        else:
            nodecay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if nodecay:
        groups.append({"params": nodecay, "weight_decay": 0.0})
    kwargs = {"fused": True} if (_ADAMW_HAS_FUSED and all_cuda and len(seen) > 0) else {}
    return optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kwargs)


def build_optimizers(model: Model, cfg: Config) -> tuple[Muon, optim.AdamW]:
    muon_params = []
    adam_decay = []
    adam_nodecay = []
    seen = set()
    all_adam_cuda = True
    for name, p in model.named_parameters():
        if not p.requires_grad or p in seen:
            continue
        seen.add(p)
        if p.ndim >= 2 and name.endswith(_MUON_SUFFIXES):
            muon_params.append(p)
        elif p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            adam_decay.append(p)
            all_adam_cuda = all_adam_cuda and p.is_cuda
        else:
            adam_nodecay.append(p)
            all_adam_cuda = all_adam_cuda and p.is_cuda
    muon = Muon(
        muon_params,
        lr=getattr(cfg, "muon_lr", cfg.lr),
        momentum=getattr(cfg, "muon_momentum", 0.95),
        weight_decay=getattr(cfg, "muon_weight_decay", 0.1),
        ns_steps=getattr(cfg, "muon_ns_steps", 5),
        cautious_wd=bool(getattr(cfg, "muon_cautious_wd", True)),
        ortho=str(getattr(cfg, "muon_ortho", "polar_switch")),
        normuon=bool(getattr(cfg, "muon_normuon", True)),
        beta2=float(getattr(cfg, "muon_beta2", 0.95)),
    )
    adam_kwargs = {"fused": True} if (_ADAMW_HAS_FUSED and all_adam_cuda and (adam_decay or adam_nodecay)) else {}
    adam = optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": cfg.weight_decay},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        **adam_kwargs,
    )
    for opt in (muon, adam):
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return muon, adam


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float, cooldown_fraction: float = 0.0) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    if total_steps <= warmup_steps:
        return 1.0
    cooldown_steps = int(total_steps * cooldown_fraction) if cooldown_fraction > 0 else 0
    if cooldown_steps > 0:
        stable_end = max(warmup_steps, total_steps - cooldown_steps)
        if step <= stable_end:
            return 1.0
        progress = min(1.0, max(0.0, (step - stable_end) / max(1, total_steps - stable_end)))
        return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(progress))
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: Model, cfg: Config, tok, device: torch.device) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_loss = 0.0
    correct = 0
    tokens = 0
    eos_id = getattr(tok, "eos_token_id", None)
    for xb, yb in build_eval_loader(cfg, tok):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        targets = yb.masked_fill(xb == eos_id, -100) if eos_id is not None else yb
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb, eos_token_id=eos_id)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100, reduction="sum")
        mask = targets != -100
        total_loss += loss.item()
        correct += int(((logits.argmax(dim=-1) == targets) & mask).sum().item())
        tokens += int(mask.sum().item())
    if was_training:
        model.train()
    if tokens == 0:
        return float("nan"), float("nan")
    return total_loss / tokens, correct / tokens


def _set_lr(optimizers, mult: float) -> None:
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * mult


@torch.no_grad()
def sample_text(model: Model, tok, prompt: str, max_new_tokens: int, device: torch.device, temperature: float = 0.8, top_k: int = 50) -> str:
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ids = tok(prompt, add_special_tokens=False).input_ids
    if not ids:
        ids = [tok.bos_token_id if tok.bos_token_id is not None else 0]
    ids = ids[-model.cfg.max_seq_len :]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    generated = list(ids)
    past_kv = None
    for _ in range(max(0, max_new_tokens)):
        if past_kv is not None and past_kv[0][0].shape[2] >= model.cfg.max_seq_len:
            break
        step_in = x if past_kv is None else x[:, -1:]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, past_kv = model(step_in, past_key_values=past_kv, use_cache=True)
        next_logits = logits[:, -1, :].float()
        if temperature <= 0.0:
            next_id = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                values, _ = torch.topk(next_logits, k)
                next_logits[next_logits < values[:, [-1]]] = float("-inf")
            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        token = int(next_id.item())
        generated.append(token)
        x = next_id
        if tok.eos_token_id is not None and token == tok.eos_token_id:
            break
    if was_training:
        model.train()
    return tok.decode(generated, skip_special_tokens=True)


def _strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        out[k] = v
    return out


def save_checkpoint(path: str, step: int, tokens_seen: int, model: Model, muon: Muon, adam: optim.AdamW, cfg: Config, *, stage: str = "pretrain", complete: bool = False, metrics: dict | None = None) -> None:
    payload = build_payload(
        cfg, stage, step, model, complete=complete, metrics=metrics,
        tokens_seen=tokens_seen,
        muon=muon.state_dict(),
        adam=adam.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    save_payload(path, payload)


def load_model_checkpoint(path: str, model: Model, device: torch.device) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    clean = _strip_compile_prefix(state)
    if model.mtp is None:
        clean = {k: v for k, v in clean.items() if not k.startswith("mtp.")}
    model.load_state_dict(clean, strict=model.mtp is not None)
    if getattr(model.cfg, "tie_embeddings", True):
        model.lm_head.weight = model.tok_emb.weight


def load_checkpoint(path: str, model: Model, muon: Muon, adam: optim.AdamW, device: torch.device) -> tuple[int, int]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_compile_prefix(payload["model"]))
    if getattr(model.cfg, "tie_embeddings", True):
        model.lm_head.weight = model.tok_emb.weight
    muon.load_state_dict(payload["muon"])
    adam.load_state_dict(payload["adam"])
    if "rng_torch" in payload:
        torch.set_rng_state(payload["rng_torch"].cpu())
    if payload.get("rng_cuda") is not None and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in payload["rng_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])
    return int(payload["step"]), int(payload["tokens_seen"])


def _chunked_ce_and_acc(raw_model: Model, hidden: torch.Tensor, targets: torch.Tensor, chunk_size: int = 2048) -> tuple[torch.Tensor, int, int]:
    B, T, D = hidden.shape
    flat_h = hidden.reshape(B * T, D)
    flat_t = targets.reshape(B * T)
    valid_total = int((flat_t != -100).sum().item())
    if valid_total == 0:
        return hidden.sum() * 0.0, 0, 0
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    correct = 0
    for off in range(0, flat_h.size(0), chunk_size):
        h_c = flat_h[off : off + chunk_size]
        t_c = flat_t[off : off + chunk_size]
        logits_c = raw_model._project_logits(h_c)
        loss_sum = loss_sum + F.cross_entropy(logits_c, t_c, ignore_index=-100, reduction="sum").float()
        with torch.no_grad():
            m = t_c != -100
            correct += int(((logits_c.argmax(dim=-1) == t_c) & m).sum().item())
    return loss_sum / valid_total, correct, valid_total


def _compute_pretrain_loss(model_fn, raw_model: Model, xb: torch.Tensor, yb: torch.Tensor, eos_id: int | None, block_masks, use_mtp: bool, mtp_weight: float):
    targets = yb.masked_fill(xb == eos_id, -100) if eos_id is not None else yb
    use_chunked = xb.shape[1] > 4096
    if use_chunked:
        if use_mtp and xb.shape[1] > 2:
            hidden, mtp_hiddens = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks, return_mtp=True, return_hidden=True)
            main_loss, correct, valid_toks = _chunked_ce_and_acc(raw_model, hidden, targets)
            mtp_losses = []
            for k_idx, mtp_h in enumerate(mtp_hiddens):
                offset = k_idx + 1
                mtp_targets = yb[:, offset:]
                if eos_id is not None:
                    cross_doc = xb[:, :-offset] == eos_id
                    for j in range(1, offset + 1):
                        end = None if j == offset else (j - offset)
                        cross_doc = cross_doc | (xb[:, j:end] == eos_id)
                    mtp_targets = mtp_targets.masked_fill(cross_doc, -100)
                if (mtp_targets != -100).any():
                    ml, _, _ = _chunked_ce_and_acc(raw_model, mtp_h, mtp_targets)
                    mtp_losses.append(ml)
            total_loss = main_loss + mtp_weight * torch.stack(mtp_losses).mean() if mtp_losses else main_loss
            return main_loss, total_loss, correct, valid_toks
        hidden = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks, return_hidden=True)
        main_loss, correct, valid_toks = _chunked_ce_and_acc(raw_model, hidden, targets)
        return main_loss, main_loss, correct, valid_toks
    if use_mtp and xb.shape[1] > 2:
        logits, mtp_logits_list = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks, return_mtp=True)
        main_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        mtp_losses = []
        for k_idx, mtp_logits in enumerate(mtp_logits_list):
            offset = k_idx + 1
            mtp_targets = yb[:, offset:]
            if eos_id is not None:
                cross_doc = xb[:, :-offset] == eos_id
                for j in range(1, offset + 1):
                    end = None if j == offset else (j - offset)
                    cross_doc = cross_doc | (xb[:, j:end] == eos_id)
                mtp_targets = mtp_targets.masked_fill(cross_doc, -100)
            if (mtp_targets != -100).any():
                mtp_losses.append(F.cross_entropy(mtp_logits.reshape(-1, mtp_logits.size(-1)), mtp_targets.reshape(-1), ignore_index=-100))
        if mtp_losses:
            mtp_loss = torch.stack(mtp_losses).mean()
            total_loss = main_loss + mtp_weight * mtp_loss
        else:
            total_loss = main_loss
        with torch.no_grad():
            mask = targets != -100
            correct = int(((logits.argmax(dim=-1) == targets) & mask).sum().item())
            valid_toks = int(mask.sum().item())
        return main_loss, total_loss, correct, valid_toks
    logits = model_fn(xb, eos_token_id=eos_id, block_masks=block_masks)
    main_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
    with torch.no_grad():
        mask = targets != -100
        correct = int(((logits.argmax(dim=-1) == targets) & mask).sum().item())
        valid_toks = int(mask.sum().item())
    return main_loss, main_loss, correct, valid_toks


def _run_lm_stage(
    cfg: Config,
    tok,
    device: torch.device | None,
    *,
    stage: str,
    loader_fn,
    resume_path: str | None = None,
    init_weights_path: str | None = None,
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
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed + rank)
    raw_model = Model(cfg).to(device)
    muon, adam = build_optimizers(raw_model, cfg)
    optimizers = (muon, adam)
    start_step = 0
    tokens_seen = 0
    if resume_path and os.path.exists(resume_path):
        start_step, tokens_seen = load_checkpoint(resume_path, raw_model, muon, adam, device)
    elif init_weights_path and os.path.exists(init_weights_path):
        load_model_checkpoint(init_weights_path, raw_model, device)
    grad_accum = max(1, cfg.grad_accum_steps // world) if is_ddp else cfg.grad_accum_steps
    tokens_per_step = cfg.micro_batch_size * grad_accum * world * cfg.max_seq_len
    total_steps = max(1, cfg.total_tokens // tokens_per_step)
    latest_path, best_path, _ = stage_paths(cfg, stage)
    status = read_status(cfg, stage) if is_main else {}
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    if start_step >= total_steps:
        if is_main:
            save_status(cfg, stage, complete=True, step=start_step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        return raw_model
    train_model = raw_model
    use_compile = device.type == "cuda" and getattr(cfg, "compile_model", True)
    if use_compile:
        try:
            train_model = torch.compile(raw_model)
        except Exception as exc:
            if is_main:
                print(f"[{stage}] torch.compile skipped: {type(exc).__name__}: {exc}")
            train_model = raw_model
            use_compile = False
    use_chunked_ddp = is_ddp and (cfg.max_seq_len > 4096)
    if is_ddp and not use_chunked_ddp:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        train_model = DDP(train_model, **ddp_kwargs)
    use_flex = use_compile
    use_mtp = getattr(raw_model, "mtp", None) is not None and float(getattr(cfg, "mtp_loss_weight", 0.0)) > 0.0
    mtp_weight = float(getattr(cfg, "mtp_loss_weight", 0.1))
    rank_seed_offset = start_step + rank * 100_003
    data_iter = iter(loader_fn(cfg, tok, start_tokens=tokens_seen // world, seed_offset=rank_seed_offset))
    warmup_steps = min(cfg.warmup_steps, total_steps)
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 1.0
    cooldown_fraction = getattr(cfg, "cooldown_fraction", 0.0)
    phase1_fraction = min(1.0, max(0.0, float(getattr(cfg, "phase1_fraction", 0.7)))) if stage == "pretrain" else 0.0
    phase_boundary = int(total_steps * phase1_fraction) if stage == "pretrain" else 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    log_interval = getattr(cfg, "log_interval", 10)
    eval_interval = getattr(cfg, "eval_interval", 0)
    sample_interval = getattr(cfg, "sample_interval", 500)
    sample_tokens = getattr(cfg, "sample_tokens", 64)
    sample_prompt = getattr(cfg, "sample_prompt", "The")
    save_interval = getattr(cfg, "save_interval", 0)
    window_start = time.time()
    window_tokens = 0
    train_model.train()
    for step in range(start_step + 1, total_steps + 1):
        _set_lr(optimizers, _lr_multiplier(step, total_steps, warmup_steps, min_ratio, cooldown_fraction))
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_correct = 0
        step_tokens = 0
        micro_done = 0
        for micro_idx in range(grad_accum):
            try:
                xb, yb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader_fn(cfg, tok, start_tokens=tokens_seen // world, seed_offset=step + rank * 100_003))
                try:
                    xb, yb = next(data_iter)
                except StopIteration:
                    break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            eos_id = getattr(tok, "eos_token_id", None)
            block_masks = None
            if use_flex:
                try:
                    block_masks = build_flex_masks(xb, cfg, eos_token_id=eos_id)
                except Exception as exc:
                    if is_main:
                        print(f"[{stage}] flex_attention disabled: {type(exc).__name__}: {exc}")
                    use_flex = False
                    block_masks = None
            sync_ctx = train_model.no_sync() if (is_ddp and not use_chunked_ddp and micro_idx < grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                try:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        main_loss, total_loss, m_corr, m_toks = _compute_pretrain_loss(
                            train_model, raw_model, xb, yb, eos_id, block_masks, use_mtp, mtp_weight
                        )
                        loss = total_loss / grad_accum
                    loss.backward()
                except Exception as exc:
                    if use_compile:
                        if is_main:
                            print(f"[{stage}] compiled step failed ({type(exc).__name__}: {exc}), falling back to eager")
                        use_compile = False
                        use_flex = False
                        train_model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if (is_ddp and not use_chunked_ddp) else raw_model
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            main_loss, total_loss, m_corr, m_toks = _compute_pretrain_loss(
                                train_model, raw_model, xb, yb, eos_id, None, use_mtp, mtp_weight
                            )
                            loss = total_loss / grad_accum
                        loss.backward()
                    else:
                        raise
            step_loss += float(main_loss.item())
            step_correct += m_corr
            step_tokens += m_toks
            micro_done += 1
        if micro_done == 0:
            break
        if micro_done < grad_accum:
            scale = grad_accum / micro_done
            for p in raw_model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        if use_chunked_ddp:
            for p in raw_model.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        for opt in optimizers:
            opt.step()
        if is_ddp:
            stats = torch.tensor([step_loss / micro_done, float(step_correct), float(step_tokens)], device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            avg_step_loss = stats[0].item() / world
            total_step_correct = int(stats[1].item())
            total_step_tokens = int(stats[2].item())
        else:
            avg_step_loss = step_loss / micro_done
            total_step_correct = step_correct
            total_step_tokens = step_tokens
        tokens_seen += total_step_tokens
        window_tokens += total_step_tokens
        if is_main and (step == 1 or step % log_interval == 0 or step == total_steps):
            now = time.time()
            elapsed = max(now - window_start, 1e-9)
            prefix = "step" if stage == "pretrain" else f"{stage} step"
            print(
                f"{prefix} {step}/{total_steps} | tokens {tokens_seen}/{cfg.total_tokens} | "
                f"loss {avg_step_loss:.4f} | acc {total_step_correct / max(1, total_step_tokens):.4f} | "
                f"lr {adam.param_groups[0]['lr']:.2e} | muon_lr {muon.param_groups[0]['lr']:.2e} | "
                f"{window_tokens / elapsed:.0f} tok/s"
            )
            window_start = now
            window_tokens = 0
        step_metrics = {}
        if is_main and tok is not None and eval_interval > 0 and (step % eval_interval == 0 or step == total_steps):
            val_loss, val_acc = evaluate(raw_model, cfg, tok, device)
            ppl = math.exp(min(val_loss, 20.0)) if math.isfinite(val_loss) else float("nan")
            print(f"[{stage} eval step {step}] loss {val_loss:.4f} | ppl {ppl:.2f} | acc {val_acc:.4f}")
            if math.isfinite(val_loss):
                metric_name = "val_loss"
                latest_metric = val_loss
                step_metrics = {"val_loss": val_loss, "val_acc": val_acc}
                if best_metric is None or val_loss < best_metric:
                    best_metric = val_loss
                    save_checkpoint(best_path, step, tokens_seen, raw_model, muon, adam, cfg, stage=stage, complete=False, metrics=step_metrics)
        if is_main and tok is not None and sample_interval > 0 and (step % sample_interval == 0 or step == total_steps):
            text = sample_text(raw_model, tok, sample_prompt, sample_tokens, device)
            print(f"[{stage} sample step {step}] {text}")
        if phase_boundary > 0 and step == phase_boundary and phase_boundary < total_steps:
            if getattr(cfg, "reset_optimizer_at_phase", False):
                muon, adam = build_optimizers(raw_model, cfg)
                optimizers = (muon, adam)
            if is_main:
                metrics = step_metrics or {metric_name or "train_loss": latest_metric if latest_metric is not None else avg_step_loss}
                save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage=stage, complete=False, metrics=metrics)
                save_status(cfg, stage, complete=False, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        elif is_main and save_interval > 0 and step % save_interval == 0 and step != total_steps:
            metrics = step_metrics or {metric_name or "train_loss": latest_metric if latest_metric is not None else avg_step_loss}
            save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage=stage, complete=False, metrics=metrics)
            save_status(cfg, stage, complete=False, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        if is_main and step == total_steps:
            if best_metric is None:
                metric_name = "train_loss"
                latest_metric = avg_step_loss
                best_metric = avg_step_loss
                save_checkpoint(best_path, step, tokens_seen, raw_model, muon, adam, cfg, stage=stage, complete=False, metrics={"train_loss": avg_step_loss})
            elif latest_metric is None:
                latest_metric = best_metric
            metrics = step_metrics or {metric_name: latest_metric}
            save_checkpoint(latest_path, step, tokens_seen, raw_model, muon, adam, cfg, stage=stage, complete=True, metrics=metrics)
            save_status(cfg, stage, complete=True, step=step, metric_name=metric_name, latest_metric=latest_metric, best_metric=best_metric)
        if is_ddp and (step == total_steps or (eval_interval > 0 and step % eval_interval == 0)):
            dist.barrier()
    if is_main and dropped_sources:
        print(f"dropped sources: {dropped_sources}")
    return raw_model


def train(cfg: Config, tok, device: torch.device | None = None, resume_path: str | None = None) -> Model:
    ckpt_path = resume_path or getattr(cfg, "resume_path", None)
    return _run_lm_stage(cfg, tok, device, stage="pretrain", loader_fn=build_loader, resume_path=ckpt_path)


def train_longctx(cfg: Config, tok, device: torch.device | None = None, checkpoint: str | None = None) -> Model:
    target_len = int(getattr(cfg, "longctx_max_seq_len", 131072))
    orig_len = int(getattr(cfg, "rope_original_max_len", cfg.max_seq_len))
    scale = max(1.0, float(target_len) / float(max(1, orig_len)))
    lc_cfg = Config(
        **{
            **vars(cfg),
            "max_seq_len": target_len,
            "rope_theta": float(getattr(cfg, "longctx_rope_theta", cfg.rope_theta)),
            "rope_original_max_len": orig_len,
            "rope_scaling_factor": scale,
            "total_tokens": int(getattr(cfg, "longctx_tokens", 8_000_000_000)),
            "micro_batch_size": int(getattr(cfg, "longctx_micro_batch_size", 1)),
            "grad_accum_steps": int(getattr(cfg, "longctx_grad_accum_steps", 8)),
            "lr": float(getattr(cfg, "longctx_lr", 4.5e-5)),
            "min_lr": float(getattr(cfg, "longctx_min_lr", 4.5e-6)),
            "muon_lr": float(getattr(cfg, "longctx_muon_lr", 4.5e-5)),
            "warmup_steps": int(getattr(cfg, "longctx_warmup_steps", 200)),
            "cooldown_fraction": float(getattr(cfg, "longctx_cooldown_fraction", 0.25)),
            "eval_interval": int(getattr(cfg, "longctx_eval_interval", 250)),
            "save_interval": int(getattr(cfg, "longctx_save_interval", 250)),
            "seed": int(cfg.seed) + 4096,
        }
    )
    latest_lc, _, _ = stage_paths(cfg, "longctx")
    is_resume = bool(checkpoint and os.path.exists(checkpoint) and os.path.realpath(checkpoint) == os.path.realpath(latest_lc))
    return _run_lm_stage(
        lc_cfg,
        tok,
        device,
        stage="longctx",
        loader_fn=build_longctx_loader,
        resume_path=checkpoint if is_resume else None,
        init_weights_path=None if is_resume else checkpoint,
    )
