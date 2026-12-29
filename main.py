import os
import time
import torch
import torch.distributed as dist
from checkpoints import stage_complete, stage_handoff_path, stage_paths
from config import Config
from grpo import train_grpo
from model import Model
from opd import train_opd
from sft import train_sft
from tokenizer import load_tokenizer
from train import _dist_info, train, train_longctx


def _param_count(cfg: Config) -> int:
    infer_cfg = Config(**{**vars(cfg), "use_mtp": False})
    with torch.device("meta"):
        return sum(p.numel() for p in Model(infer_cfg).parameters())


def main():
    start = time.time()
    rank, world, local_rank, is_ddp = _dist_info()
    is_main = rank == 0
    if torch.cuda.is_available():
        if is_ddp:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    cfg = Config()
    tokenizer = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    n_params = _param_count(cfg)

    if is_main:
        print(f"Initialized: {(time.time() - start) * 1000:.2f} ms | device: {device} | world: {world} | params: {n_params / 1e6:.2f}M")
        print("―" * 22)

    if not stage_complete(cfg, "pretrain"):
        if is_main:
            print("Stage: pretrain")
        resume = cfg.resume_path
        if not resume:
            latest_pretrain, _, _ = stage_paths(cfg, "pretrain")
            if os.path.exists(latest_pretrain):
                resume = latest_pretrain
        train(cfg, tok=tokenizer, device=device, resume_path=resume)

    if is_ddp:
        dist.barrier()

    if getattr(cfg, "longctx_enabled", True) and stage_complete(cfg, "pretrain") and not stage_complete(cfg, "longctx"):
        if is_main:
            print("Stage: longctx")
        latest_longctx, _, _ = stage_paths(cfg, "longctx")
        checkpoint = latest_longctx if os.path.exists(latest_longctx) else stage_handoff_path(cfg, "pretrain")
        train_longctx(cfg, tok=tokenizer, device=device, checkpoint=checkpoint)

    if is_ddp:
        dist.barrier()

    pre_sft_stage = "longctx" if getattr(cfg, "longctx_enabled", True) else "pretrain"
    if stage_complete(cfg, pre_sft_stage) and not stage_complete(cfg, "sft"):
        if is_main:
            print("Stage: sft")
        latest_sft, _, _ = stage_paths(cfg, "sft")
        checkpoint = latest_sft if os.path.exists(latest_sft) else stage_handoff_path(cfg, pre_sft_stage)
        train_sft(cfg, tokenizer, device, checkpoint=checkpoint)

    if is_ddp:
        dist.barrier()

    opd_active = bool(getattr(cfg, "opd_teacher_model", None))
    if opd_active and stage_complete(cfg, "sft") and not stage_complete(cfg, "opd"):
        if is_main:
            print("Stage: opd")
        latest_opd, _, _ = stage_paths(cfg, "opd")
        checkpoint = latest_opd if os.path.exists(latest_opd) else stage_handoff_path(cfg, "sft")
        train_opd(cfg, tokenizer, device, checkpoint=checkpoint)

    if is_ddp:
        dist.barrier()

    pre_grpo_stage = "opd" if opd_active else "sft"
    if stage_complete(cfg, pre_grpo_stage) and not stage_complete(cfg, "grpo"):
        if is_main:
            print("Stage: grpo")
        latest_grpo, _, _ = stage_paths(cfg, "grpo")
        checkpoint = latest_grpo if os.path.exists(latest_grpo) else stage_handoff_path(cfg, pre_grpo_stage)
        train_grpo(cfg, tokenizer, device, checkpoint=checkpoint)

    if is_ddp:
        dist.barrier()

    if is_main and stage_complete(cfg, "grpo"):
        print("Stage: done (grpo checkpoint exists)")

    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
