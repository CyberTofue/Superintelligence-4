import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from config import Config

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention as _raw_flex_attention
    _HAS_FLEX = True
except ImportError:
    create_block_mask = None
    _raw_flex_attention = None
    _HAS_FLEX = False

_HAS_FLEX_ATTENTION = _HAS_FLEX
_COMPILED_FLEX = None


def _detect_sdpa_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_GQA = _detect_sdpa_gqa()


def _get_flex_attention():
    global _COMPILED_FLEX
    if _COMPILED_FLEX is None and _HAS_FLEX:
        try:
            _COMPILED_FLEX = torch.compile(_raw_flex_attention)
        except Exception:
            _COMPILED_FLEX = _raw_flex_attention
    return _COMPILED_FLEX


def build_flex_masks(input_ids: torch.Tensor, cfg: Config, eos_token_id: int | None = None):
    if not _HAS_FLEX or input_ids.device.type != "cuda":
        return None
    B, T = input_ids.shape
    if T <= 1:
        return None
    sliding_window = cfg.sliding_window
    global_attention_every = cfg.global_attention_every
    has_eos = eos_token_id is not None and bool((input_ids[:, :-1] == eos_token_id).any().item())
    has_local = sliding_window > 0 and global_attention_every > 1
    if not has_eos and not (has_local and T > sliding_window):
        return None
    if has_eos:
        doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
        def global_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
        global_bm = create_block_mask(global_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        if has_local:
            def local_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (q_idx - kv_idx < sliding_window) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            local_bm = create_block_mask(local_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        else:
            local_bm = None
        return global_bm, local_bm
    def local_only(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx < sliding_window)
    local_bm = create_block_mask(local_only, B=None, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
    return None, local_bm


def _sinkhorn_knopp(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    M = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(iters):
        M = M / (M.sum(dim=-1, keepdim=True) + 1e-8)
        M = M / (M.sum(dim=-2, keepdim=True) + 1e-8)
    return M


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 1_000_000.0,
        scaling_factor: float = 1.0,
        original_max_len: int = 16384,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.theta = float(theta)
        self.scaling_factor = max(1.0, float(scaling_factor))
        self.original_max_len = max(1, int(original_max_len))
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self._needs_init = False
        self._build_cache(max_seq_len, None)

    def _compute_inv_freq(self, device: torch.device | None) -> tuple[torch.Tensor, float]:
        pos_freqs = self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        inv_freq_extrapolation = 1.0 / pos_freqs
        if self.scaling_factor <= 1.0:
            return inv_freq_extrapolation, 1.0
        inv_freq_interpolation = 1.0 / (self.scaling_factor * pos_freqs)
        half = self.head_dim // 2
        log_theta = math.log(self.theta)
        low = max(math.floor((self.head_dim * math.log(self.original_max_len / (self.beta_fast * 2.0 * math.pi))) / (2.0 * log_theta)), 0)
        high = min(math.ceil((self.head_dim * math.log(self.original_max_len / (self.beta_slow * 2.0 * math.pi))) / (2.0 * log_theta)), half - 1)
        span = max(float(high - low), 1e-3)
        ramp = ((torch.arange(half, dtype=torch.float32, device=device) - low) / span).clamp(0.0, 1.0)
        extrap_factor = 1.0 - ramp
        inv_freq = inv_freq_interpolation * (1.0 - extrap_factor) + inv_freq_extrapolation * extrap_factor
        mscale = 0.1 * math.log(self.scaling_factor) + 1.0
        return inv_freq, mscale

    def _build_cache(self, seq_len: int, device: torch.device | None = None) -> None:
        target_dev = device if device is not None else (self.inv_freq.device if hasattr(self, "inv_freq") else None)
        inv_freq, mscale = self._compute_inv_freq(target_dev)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(seq_len, device=inv_freq.device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", (emb.cos() * mscale)[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", (emb.sin() * mscale)[None, None, :, :], persistent=False)
        self.max_cached = seq_len
        self._needs_init = inv_freq.device.type == "meta"

    def forward(self, seq_len: int, pos_offset: int = 0, pos_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self._needs_init and self.inv_freq.device.type != "meta":
            self._build_cache(self.max_cached, self.inv_freq.device)
        if pos_ids is not None:
            end = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
            if end > self.max_cached:
                self._build_cache(end)
            cos = self.cos_cached[0, 0, pos_ids]
            sin = self.sin_cached[0, 0, pos_ids]
            if cos.ndim == 2:
                return cos.unsqueeze(1).unsqueeze(2), sin.unsqueeze(1).unsqueeze(2)
            return cos.unsqueeze(1), sin.unsqueeze(1)
        end = pos_offset + seq_len
        if end > self.max_cached:
            self._build_cache(end)
        return (
            self.cos_cached[:, :, pos_offset:end, :],
            self.sin_cached[:, :, pos_offset:end, :],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, n_kv, T, hd = x.shape
    return x[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd)


class ManifoldHyperConnection(nn.Module):
    def __init__(self, d_model: int, n_streams: int, sinkhorn_iters: int = 20):
        super().__init__()
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.norm = RMSNorm(n_streams * d_model)
        self.phi = nn.Linear(n_streams * d_model, 2 * n_streams + n_streams * n_streams, bias=False)
        nn.init.normal_(self.phi.weight, std=0.01)
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))
        self.b_pre = nn.Parameter(torch.full((n_streams,), -math.log(max(1, n_streams - 1))))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(eye * 4.0)

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, D = streams.shape
        flat = self.norm(streams.reshape(B, T, N * D))
        proj = self.phi(flat).float()
        p_pre, p_post, p_res = torch.split(proj, [N, N, N * N], dim=-1)
        h_pre = torch.sigmoid(self.alpha_pre.float() * p_pre + self.b_pre.float())
        h_pre = h_pre / (h_pre.sum(dim=-1, keepdim=True) + 1e-6)
        h_post = 2.0 * torch.sigmoid(self.alpha_post.float() * p_post + self.b_post.float())
        h_res = _sinkhorn_knopp(
            self.alpha_res.float() * p_res.view(B, T, N, N) + self.b_res.float(),
            iters=self.sinkhorn_iters,
        )
        x_in = torch.einsum("btn,btnd->btd", h_pre, streams.float()).to(dtype=streams.dtype)
        return x_in, h_pre, h_post, h_res

    def merge(self, streams: torch.Tensor, y: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("btnm,btmd->btnd", h_res, streams.float())
        added = torch.einsum("btn,btd->btnd", h_post, y.float())
        return (mixed + added).to(dtype=streams.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout
        self.layer_idx = layer_idx
        self.use_value_residual = cfg.value_residual and layer_idx > 0
        self.use_gate = cfg.gated_attention

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False) if self.use_gate else None
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        block_mask=None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rope(q, k, cos, sin)

        if v0 is None:
            v0_out = v
        else:
            v0_out = v0
            if self.use_value_residual:
                lam = torch.sigmoid(self.v_res_logit).to(dtype=v.dtype)
                v = (1.0 - lam) * v + lam * v0

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v) if use_cache else None

        if block_mask is not None and past_kv is None:
            flex_fn = _get_flex_attention()
            out = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=(self.n_rep > 1))
        elif _SDPA_HAS_GQA:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(attn_mask is None and past_kv is None and T > 1),
                enable_gqa=(self.n_rep > 1),
            )
        else:
            k_rep = _repeat_kv(k, self.n_rep)
            v_rep = _repeat_kv(v, self.n_rep)
            out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(attn_mask is None and past_kv is None and T > 1),
            )
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        if self.g_proj is not None:
            out = out * torch.sigmoid(self.g_proj(x))
        return self.o_proj(out), v0_out, present


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config, layer_idx: int):
        super().__init__()
        self.local = (
            cfg.sliding_window > 0
            and cfg.global_attention_every > 1
            and ((layer_idx + 1) % cfg.global_attention_every != 0)
            and (layer_idx != cfg.n_layers - 1)
        )
        self.use_mhc = getattr(cfg, "mhc_streams", 1) > 1
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, layer_idx)
        self.post_attn_norm = RMSNorm(cfg.d_model) if cfg.sandwich_norm else nn.Identity()
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.post_mlp_norm = RMSNorm(cfg.d_model) if cfg.sandwich_norm else nn.Identity()
        if self.use_mhc:
            n_streams = getattr(cfg, "mhc_streams", 4)
            sk_iters = getattr(cfg, "mhc_sinkhorn_iters", 20)
            self.mhc_attn = ManifoldHyperConnection(cfg.d_model, n_streams, sk_iters)
            self.mhc_mlp = ManifoldHyperConnection(cfg.d_model, n_streams, sk_iters)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        block_mask=None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.use_mhc:
            attn_in, _, h_post_a, h_res_a = self.mhc_attn(x)
            attn_out, v0_out, present = self.attn(
                self.attn_norm(attn_in),
                cos,
                sin,
                v0=v0,
                attn_mask=attn_mask,
                block_mask=block_mask,
                past_kv=past_kv,
                use_cache=use_cache,
            )
            x = self.mhc_attn.merge(x, self.post_attn_norm(attn_out), h_post_a, h_res_a)
            mlp_in, _, h_post_m, h_res_m = self.mhc_mlp(x)
            x = self.mhc_mlp.merge(x, self.post_mlp_norm(self.mlp(self.mlp_norm(mlp_in))), h_post_m, h_res_m)
            return x, v0_out, present
        attn_out, v0_out, present = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            v0=v0,
            attn_mask=attn_mask,
            block_mask=block_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + self.post_attn_norm(attn_out)
        x = x + self.post_mlp_norm(self.mlp(self.mlp_norm(x)))
        return x, v0_out, present


class MTPModule(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h_norm = RMSNorm(cfg.d_model)
        self.e_norm = RMSNorm(cfg.d_model)
        self.proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.block_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.post_norm = RMSNorm(cfg.d_model) if cfg.sandwich_norm else nn.Identity()

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat((self.h_norm(h), self.e_norm(next_emb)), dim=-1))
        return x + self.post_norm(self.mlp(self.block_norm(x)))


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.head_dim = cfg.d_model // cfg.n_heads
        self.mhc_streams = max(1, int(getattr(cfg, "mhc_streams", 1)))
        self.grad_checkpointing = bool(getattr(cfg, "grad_checkpointing", False))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        self.rope_global = RotaryEmbedding(
            self.head_dim,
            cfg.max_seq_len,
            cfg.rope_theta,
            scaling_factor=float(getattr(cfg, "rope_scaling_factor", 1.0)),
            original_max_len=int(getattr(cfg, "rope_original_max_len", cfg.max_seq_len)),
            beta_fast=float(getattr(cfg, "rope_yarn_beta_fast", 32.0)),
            beta_slow=float(getattr(cfg, "rope_yarn_beta_slow", 1.0)),
        )
        self.rope_local = RotaryEmbedding(self.head_dim, cfg.max_seq_len, cfg.rope_local_theta)
        self.layers = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        mtp_depth = int(getattr(cfg, "mtp_depth", 1)) if getattr(cfg, "use_mtp", False) else 0
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(max(0, mtp_depth))]) if mtp_depth > 0 else None

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        residual_std = base_std / math.sqrt(2 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if ".phi" in name:
                    continue
                std = residual_std if (name.endswith("o_proj") or name.endswith("down_proj")) else base_std
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(self.norm(h))
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            logits = (torch.tanh(logits.float() / cap) * cap).to(logits.dtype)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_offset: int | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        eos_token_id: int | None = None,
        block_masks: tuple | None = None,
        return_mtp: bool = False,
        return_hidden: bool = False,
        pos_ids: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple:
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        if pos_offset is None:
            pos_offset = past_len
        T = input_ids.shape[1]
        if pos_ids is None and pos_offset + T > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence end {pos_offset + T} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        emb = self.tok_emb(input_ids)
        x = self.embed_drop(emb)
        if self.mhc_streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, self.mhc_streams, -1).contiguous()

        kv_len = past_len + T
        global_mask = None
        local_mask = None
        global_bm = block_masks[0] if block_masks is not None else None
        local_bm = block_masks[1] if block_masks is not None else None
        has_local = self.cfg.sliding_window > 0 and self.cfg.global_attention_every > 1
        if T == 1 and past_len > 0:
            if key_padding_mask is not None:
                global_mask = key_padding_mask[:, None, None, :]
                if has_local and kv_len > self.cfg.sliding_window:
                    local_mask = global_mask.clone()
                    local_mask[:, :, :, : kv_len - self.cfg.sliding_window] = False
                else:
                    local_mask = global_mask
            elif has_local and kv_len > self.cfg.sliding_window:
                local_mask = torch.ones((1, 1, 1, kv_len), dtype=torch.bool, device=x.device)
                local_mask[:, :, :, : kv_len - self.cfg.sliding_window] = False
        elif T > 1 and block_masks is None:
            if key_padding_mask is not None and not bool(key_padding_mask.all().item()):
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                causal = k_pos[None, :] <= q_pos[:, None]
                k_valid = key_padding_mask[:, None, None, :]
                q_valid = key_padding_mask[:, past_len:kv_len]
                diag = k_pos[None, :] == q_pos[:, None]
                safe_self = (~q_valid[:, None, :, None]) & diag[None, None, :, :]
                global_mask = (causal[None, None, :, :] & k_valid) | safe_self
                if past_len == 0 and eos_token_id is not None:
                    ends = (input_ids[:, :-1] == eos_token_id) & key_padding_mask[:, :-1]
                    doc_ids = F.pad(ends.cumsum(dim=1), (1, 0))
                    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
                    global_mask = global_mask & same_doc[:, None, :, :]
                if has_local:
                    win = k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = global_mask & win[None, None, :, :]
            elif past_len > 0:
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                global_mask = k_pos[None, :] <= q_pos[:, None]
                if has_local:
                    local_mask = global_mask & (k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1))
            elif eos_token_id is not None and (input_ids[:, :-1] == eos_token_id).any():
                pos = torch.arange(T, device=x.device)
                causal = pos[None, :] <= pos[:, None]
                doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
                same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
                global_mask = causal.unsqueeze(0).unsqueeze(0) & same_doc
                if has_local:
                    win = pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = (causal & win).unsqueeze(0).unsqueeze(0) & same_doc
            elif has_local and T > self.cfg.sliding_window:
                pos = torch.arange(T, device=x.device)
                local_mask = (pos[None, :] <= pos[:, None]) & (
                    pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                )

        use_ckpt = self.grad_checkpointing and self.training and not use_cache and past_key_values is None
        v0 = None
        present_key_values = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            rope = self.rope_local if layer.local else self.rope_global
            cos, sin = rope(T, pos_offset, pos_ids=pos_ids)
            layer_bm = local_bm if layer.local else global_bm
            layer_mask = None if layer_bm is not None else (local_mask if layer.local else global_mask)
            layer_past = past_key_values[i] if past_key_values is not None else None
            if use_ckpt:
                def _run(x_in, v0_in, lyr=layer, c=cos, s=sin, am=layer_mask, bm=layer_bm):
                    xo, vo, _ = lyr(x_in, c, s, v0=v0_in, attn_mask=am, block_mask=bm, past_kv=None, use_cache=False)
                    return xo, vo
                x, v0 = grad_checkpoint(_run, x, v0, use_reentrant=False)
                present = None
            else:
                x, v0, present = layer(
                    x,
                    cos,
                    sin,
                    v0=v0,
                    attn_mask=layer_mask,
                    block_mask=layer_bm,
                    past_kv=layer_past,
                    use_cache=use_cache,
                )
            if use_cache:
                present_key_values.append(present)

        if self.mhc_streams > 1:
            x = x.mean(dim=2)

        if return_hidden:
            if return_mtp and self.mtp is not None and T > 1:
                mtp_hiddens = []
                h_mtp = x
                for k_idx, head in enumerate(self.mtp):
                    offset = k_idx + 1
                    if T <= offset:
                        break
                    h_mtp = head(h_mtp[:, :-1], emb[:, offset:])
                    mtp_hiddens.append(h_mtp)
                return x, mtp_hiddens
            return x

        logits = self._project_logits(x)
        if return_mtp and self.mtp is not None and T > 1:
            mtp_logits = []
            h_mtp = x
            for k_idx, head in enumerate(self.mtp):
                offset = k_idx + 1
                if T <= offset:
                    break
                h_mtp = head(h_mtp[:, :-1], emb[:, offset:])
                mtp_logits.append(self._project_logits(h_mtp))
            return logits, mtp_logits
        if use_cache:
            return logits, present_key_values
        return logits

    def num_parameters(self, include_mtp: bool = False) -> int:
        if include_mtp or self.mtp is None:
            return sum(p.numel() for p in self.parameters())
        mtp_ids = {id(p) for p in self.mtp.parameters()}
        return sum(p.numel() for p in self.parameters() if id(p) not in mtp_ids)
