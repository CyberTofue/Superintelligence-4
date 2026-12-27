from dataclasses import dataclass


@dataclass
class Config:

    vocab_size: int = 32064
    d_model: int = 1536
    n_layers: int = 32
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 4608
    max_seq_len: int = 16384
    rope_theta: float = 1_000_000.0
    rope_local_theta: float = 10_000.0
    rope_scaling_factor: float = 1.0
    rope_original_max_len: int = 16384
    rope_yarn_beta_fast: float = 32.0
    rope_yarn_beta_slow: float = 1.0
    sliding_window: int = 1024
    global_attention_every: int = 4
    logit_softcap: float = 30.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    sandwich_norm: bool = True
    value_residual: bool = True
    gated_attention: bool = True
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 20
    use_mtp: bool = True
    mtp_depth: int = 2
    mtp_loss_weight: float = 0.1
    grad_checkpointing: bool = True

    dropout: float = 0.0
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    micro_batch_size: int = 2
    grad_accum_steps: int = 32
    lr: float = 3e-4
    min_lr: float = 3e-5
    muon_lr: float = 3e-4
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float = 0.1
    muon_cautious_wd: bool = True
    muon_ortho: str = "polar_switch"
    muon_normuon: bool = True
    muon_beta2: float = 0.95
    warmup_steps: int = 2000
    cooldown_fraction: float = 0.1
    phase1_fraction: float = 0.7
    total_tokens: int = 500_000_000_000

    log_interval: int = 10
    eval_interval: int = 500
    eval_steps: int = 4
    sample_interval: int = 500
    sample_tokens: int = 64
    sample_prompt: str = "The"

    save_interval: int = 500
    compile_model: bool = True
    prefetch_batches: int = 8
    reset_optimizer_at_phase: bool = False
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    export_dir: str = "exports"
    pretrain_output: str = "checkpoints/pretrain/latest.pt"
    resume_path: str | None = None

    longctx_enabled: bool = True
    longctx_max_seq_len: int = 131072
    longctx_rope_theta: float = 1_000_000.0
    longctx_tokens: int = 8_000_000_000
    longctx_micro_batch_size: int = 1
    longctx_grad_accum_steps: int = 8
    longctx_lr: float = 4.5e-5
    longctx_min_lr: float = 4.5e-6
    longctx_muon_lr: float = 4.5e-5
    longctx_warmup_steps: int = 200
    longctx_cooldown_fraction: float = 0.25
    longctx_eval_interval: int = 250
    longctx_save_interval: int = 250
    longctx_output: str = "checkpoints/longctx/latest.pt"

    sft_max_seq_len: int = 16384
    sft_steps: int = 4000
    sft_lr: float = 6e-5
    sft_min_lr: float = 3e-6
    sft_warmup_steps: int = 200
    sft_eval_interval: int = 250
    sft_eval_steps: int = 8
    sft_bench_interval: int = 500
    sft_save_interval: int = 250
    sft_none_fraction: float = 0.10
    sft_low_max_tokens: int = 384
    sft_medium_max_tokens: int = 1536
    sft_high_max_tokens: int = 6144
    sft_openmath2_weight: float = 0.11
    sft_metamath_weight: float = 0.09
    sft_gsm8k_weight: float = 0.07
    sft_math_weight: float = 0.11
    sft_openmath_weight: float = 0.14
    sft_opencode_weight: float = 0.12
    sft_science_weight: float = 0.06
    sft_sciq_weight: float = 0.03
    sft_arc_weight: float = 0.01
    sft_chat_weight: float = 0.18
    sft_tool_weight: float = 0.08
    sft_output: str = "checkpoints/sft/latest.pt"

    grpo_steps: int = 3000
    grpo_prompts_per_step: int = 4
    grpo_group_size: int = 8
    grpo_lr: float = 4e-6
    grpo_min_lr: float = 4e-7
    grpo_warmup_steps: int = 150
    grpo_kl_coef: float = 0.02
    grpo_clip_eps: float = 0.2
    grpo_clip_eps_high: float = 0.28
    grpo_loss_type: str = "sapo"
    grpo_tau_pos: float = 1.0
    grpo_tau_neg: float = 1.05
    grpo_format_reward: float = 0.0
    grpo_budget_penalty: float = 0.15
    grpo_low_budget: int = 512
    grpo_medium_budget: int = 1536
    grpo_high_budget: int = 4096
    grpo_max_new_tokens: int = 2048
    grpo_temperature: float = 0.85
    grpo_max_resample_factor: int = 8
    grpo_rollout_prompts: int = 2
    grpo_eval_interval: int = 100
    grpo_eval_samples: int = 64
    grpo_gsm8k_weight: float = 0.30
    grpo_math_weight: float = 0.35
    grpo_openmath_weight: float = 0.25
    grpo_tool_weight: float = 0.10
    grpo_arc_weight: float = 0.0
    grpo_save_interval: int = 100
    grpo_output: str = "checkpoints/grpo/latest.pt"

    seed: int = 1337
