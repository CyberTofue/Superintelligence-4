import json
import os
import torch
from checkpoints import FORMAT, TOKENIZER_NAME, stage_complete, stage_paths
from config import Config

_WRAPPER_PY = """import torch
import torch.nn.functional as F
from types import SimpleNamespace
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class ReasoningLMConfig(PretrainedConfig):
    model_type = "reasoning_lm"

    def __init__(
        self,
        vocab_size=32064,
        hidden_size=1536,
        num_hidden_layers=32,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=4608,
        max_position_embeddings=16384,
        rope_theta=1000000.0,
        rope_local_theta=10000.0,
        rope_scaling_factor=1.0,
        rope_original_max_len=16384,
        rope_yarn_beta_fast=32.0,
        rope_yarn_beta_slow=1.0,
        sliding_window=1024,
        global_attention_every=4,
        final_logit_softcapping=30.0,
        qk_norm=True,
        sandwich_norm=True,
        value_residual=True,
        gated_attention=True,
        mhc_streams=4,
        mhc_sinkhorn_iters=20,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta
        self.rope_scaling_factor = rope_scaling_factor
        self.rope_original_max_len = rope_original_max_len
        self.rope_yarn_beta_fast = rope_yarn_beta_fast
        self.rope_yarn_beta_slow = rope_yarn_beta_slow
        self.sliding_window = sliding_window
        self.global_attention_every = global_attention_every
        self.final_logit_softcapping = final_logit_softcapping
        self.qk_norm = qk_norm
        self.sandwich_norm = sandwich_norm
        self.value_residual = value_residual
        self.gated_attention = gated_attention
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters


class ReasoningLMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ReasoningLMConfig
    _tied_weights_keys = {"inner.lm_head.weight": "inner.tok_emb.weight"}
    _supports_cache_class = False

    def __init__(self, config):
        super().__init__(config)
        cfg = SimpleNamespace(
            vocab_size=config.vocab_size,
            d_model=config.hidden_size,
            n_layers=config.num_hidden_layers,
            n_heads=config.num_attention_heads,
            n_kv_heads=config.num_key_value_heads,
            d_ff=config.intermediate_size,
            max_seq_len=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            rope_local_theta=getattr(config, "rope_local_theta", config.rope_theta),
            rope_scaling_factor=float(getattr(config, "rope_scaling_factor", 1.0)),
            rope_original_max_len=int(getattr(config, "rope_original_max_len", config.max_position_embeddings)),
            rope_yarn_beta_fast=float(getattr(config, "rope_yarn_beta_fast", 32.0)),
            rope_yarn_beta_slow=float(getattr(config, "rope_yarn_beta_slow", 1.0)),
            sliding_window=config.sliding_window,
            global_attention_every=config.global_attention_every,
            logit_softcap=config.final_logit_softcapping,
            tie_embeddings=bool(getattr(config, "tie_word_embeddings", True)),
            qk_norm=bool(getattr(config, "qk_norm", True)),
            sandwich_norm=bool(getattr(config, "sandwich_norm", False)),
            value_residual=bool(getattr(config, "value_residual", False)),
            gated_attention=bool(getattr(config, "gated_attention", False)),
            mhc_streams=int(getattr(config, "mhc_streams", 1)),
            mhc_sinkhorn_iters=int(getattr(config, "mhc_sinkhorn_iters", 20)),
            use_mtp=False,
            mtp_depth=0,
            grad_checkpointing=False,
            dropout=0.0,
        )
        self.inner = Model(cfg)
        self.post_init()

    def get_input_embeddings(self):
        return self.inner.tok_emb

    def set_input_embeddings(self, value):
        self.inner.tok_emb = value

    def get_output_embeddings(self):
        return getattr(self.inner, "lm_head", self.inner.tok_emb)

    def set_output_embeddings(self, value):
        if hasattr(self.inner, "lm_head"):
            self.inner.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, use_cache=True, **kwargs):
        max_len = self.config.max_position_embeddings
        valid_past = (
            isinstance(past_key_values, (list, tuple))
            and len(past_key_values) == len(self.inner.layers)
        )
        if valid_past and past_key_values[0][0].shape[2] < max_len:
            input_ids = input_ids[:, -1:]
        else:
            past_key_values = None
            if input_ids.shape[1] > max_len:
                input_ids = input_ids[:, -max_len:]
        return {
            "input_ids": input_ids,
            "attention_mask": kwargs.get("attention_mask"),
            "past_key_values": past_key_values,
            "use_cache": use_cache,
        }

    def forward(self, input_ids=None, labels=None, attention_mask=None, past_key_values=None, use_cache=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids must be provided")
        valid_past = (
            isinstance(past_key_values, (list, tuple))
            and len(past_key_values) == len(self.inner.layers)
        )
        past = past_key_values if valid_past else None
        pos_ids = None
        kpm = None
        if attention_mask is not None and attention_mask.ndim == 2 and bool((attention_mask == 0).any().item()):
            kpm = attention_mask.bool()
            full_pos = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            pos_ids = full_pos[:, -input_ids.shape[1] :]
        want_cache = bool(use_cache) if use_cache is not None else False
        if want_cache:
            logits, present_kv = self.inner(input_ids, pos_ids=pos_ids, key_padding_mask=kpm, past_key_values=past, use_cache=True)
        else:
            logits = self.inner(input_ids, pos_ids=pos_ids, key_padding_mask=kpm, past_key_values=past, use_cache=False)
            present_kv = None
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=present_kv)
"""


def _strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        out[k] = v
    return out


def to_hf_state_dict(state: dict[str, torch.Tensor], tie_embeddings: bool = True) -> dict[str, torch.Tensor]:
    clean = _strip_compile_prefix(state)
    out: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for key, value in clean.items():
        if key.startswith("mtp."):
            continue
        if tie_embeddings and key == "lm_head.weight":
            continue
        tensor = value.detach().cpu().contiguous()
        if tensor.numel() > 0:
            ptr = tensor.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
        out[f"inner.{key}"] = tensor
    return out


def export_checkpoint(checkpoint_path: str, output_dir: str, save_tokenizer: bool = True) -> None:
    defaults = vars(Config())
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
        cfg = payload.get("config") or payload.get("cfg") or {}
        tokenizer_name = payload.get("tokenizer", TOKENIZER_NAME)
        ckpt_format = payload.get("format", FORMAT)
    else:
        state = payload
        cfg = {}
        tokenizer_name = TOKENIZER_NAME
        ckpt_format = FORMAT
    if not isinstance(cfg, dict):
        cfg = vars(cfg)
    merged = {**defaults, **{k: v for k, v in cfg.items() if v is not None}}
    tie_emb = bool(merged["tie_embeddings"])
    os.makedirs(output_dir, exist_ok=True)
    hf_state = to_hf_state_dict(state, tie_embeddings=tie_emb)
    safe_path = os.path.join(output_dir, "model.safetensors")
    bin_path = os.path.join(output_dir, "pytorch_model.bin")
    try:
        from safetensors.torch import save_file
        save_file(hf_state, safe_path)
        if os.path.exists(bin_path):
            os.remove(bin_path)
    except ImportError:
        torch.save(hf_state, bin_path)
        if os.path.exists(safe_path):
            os.remove(safe_path)
    here = os.path.dirname(os.path.abspath(__file__))
    model_src_path = os.path.join(here, "model.py")
    if not os.path.exists(model_src_path):
        raise FileNotFoundError(f"Required source file missing for export: {model_src_path}")
    with open(model_src_path, "r", encoding="utf-8") as rf:
        model_src = rf.read().replace("from config import Config", "from typing import Any as Config")
    with open(os.path.join(output_dir, "modeling_reasoning_lm.py"), "w", encoding="utf-8") as f:
        f.write(model_src.rstrip() + "\n\n" + _WRAPPER_PY)
    for fname in ("model.py", "config.py"):
        src = os.path.join(here, fname)
        dst = os.path.join(output_dir, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Required source file missing for export: {src}")
        with open(src, "r", encoding="utf-8") as rf, open(dst, "w", encoding="utf-8") as wf:
            wf.write(rf.read())
    first_dtype = next((str(t.dtype).removeprefix("torch.") for t in hf_state.values()), "float32")
    config = {
        "architectures": ["ReasoningLMForCausalLM"],
        "model_type": "reasoning_lm",
        "dtype": first_dtype,
        "auto_map": {
            "AutoConfig": "modeling_reasoning_lm.ReasoningLMConfig",
            "AutoModelForCausalLM": "modeling_reasoning_lm.ReasoningLMForCausalLM",
        },
        "vocab_size": merged["vocab_size"],
        "hidden_size": merged["d_model"],
        "num_hidden_layers": merged["n_layers"],
        "num_attention_heads": merged["n_heads"],
        "num_key_value_heads": merged["n_kv_heads"],
        "intermediate_size": merged["d_ff"],
        "max_position_embeddings": merged["max_seq_len"],
        "rope_theta": merged["rope_theta"],
        "rope_local_theta": merged["rope_local_theta"],
        "rope_scaling_factor": float(merged.get("rope_scaling_factor", 1.0)),
        "rope_original_max_len": int(merged.get("rope_original_max_len", merged["max_seq_len"])),
        "rope_yarn_beta_fast": float(merged.get("rope_yarn_beta_fast", 32.0)),
        "rope_yarn_beta_slow": float(merged.get("rope_yarn_beta_slow", 1.0)),
        "sliding_window": merged["sliding_window"],
        "global_attention_every": merged["global_attention_every"],
        "final_logit_softcapping": merged["logit_softcap"],
        "tie_word_embeddings": tie_emb,
        "qk_norm": bool(merged["qk_norm"]),
        "sandwich_norm": bool(merged["sandwich_norm"]),
        "value_residual": bool(merged["value_residual"]),
        "gated_attention": bool(merged["gated_attention"]),
        "mhc_streams": int(merged["mhc_streams"]),
        "mhc_sinkhorn_iters": int(merged["mhc_sinkhorn_iters"]),
        "tokenizer_name_or_path": tokenizer_name,
        "checkpoint_format": ckpt_format,
    }
    bos_id = 1 if tokenizer_name == TOKENIZER_NAME else None
    eos_id = 32000 if tokenizer_name == TOKENIZER_NAME else None
    pad_id = 32000 if tokenizer_name == TOKENIZER_NAME else None
    stop_ids = [32007, 32000] if tokenizer_name == TOKENIZER_NAME else []
    if save_tokenizer:
        try:
            from tokenizer import load_tokenizer
            tok = load_tokenizer(tokenizer_name, data_dir=merged["data_dir"])
            chat_template_str = (
                "{%- macro render_content(c) -%}"
                "{%- if c is string -%}{{- c -}}"
                "{%- elif c is iterable and c is not mapping -%}"
                "{%- set ns = namespace(parts=[]) -%}"
                "{%- for item in c -%}"
                "{%- if item is string -%}{%- set ns.parts = ns.parts + [item] -%}"
                "{%- elif item is mapping and item.get('text') is string -%}{%- set ns.parts = ns.parts + [item['text']] -%}"
                "{%- elif item is mapping and item.get('content') is string -%}{%- set ns.parts = ns.parts + [item['content']] -%}"
                "{%- endif -%}"
                "{%- endfor -%}"
                "{{- ns.parts | join('\\n') -}}"
                "{%- elif c is mapping -%}{{- c | tojson -}}"
                "{%- endif -%}"
                "{%- endmacro -%}"
                "{%- set eff_ns = namespace(effort='') -%}"
                "{%- if reasoning_effort is defined and reasoning_effort is string and reasoning_effort -%}"
                "{%- set re_low = reasoning_effort | lower -%}"
                "{%- if re_low == 'minimal' -%}{%- set eff_ns.effort = 'low' -%}"
                "{%- elif re_low in ['none', 'low', 'medium', 'high'] -%}{%- set eff_ns.effort = re_low -%}"
                "{%- endif -%}"
                "{%- elif enable_thinking is defined and enable_thinking is sameas false -%}"
                "{%- set eff_ns.effort = 'none' -%}"
                "{%- endif -%}"
                "{%- set sys_ns = namespace(chunks=[], consumed=0, has_effort=false) -%}"
                "{%- for message in messages -%}"
                "{%- if loop.index0 == sys_ns.consumed and message['role'] in ['system', 'developer'] -%}"
                "{%- set stext = render_content(message.get('content', '')) -%}"
                "{%- if 'Reasoning effort:' in stext -%}{%- set sys_ns.has_effort = true -%}{%- endif -%}"
                "{%- if stext -%}{%- set sys_ns.chunks = sys_ns.chunks + [stext] -%}{%- endif -%}"
                "{%- set sys_ns.consumed = sys_ns.consumed + 1 -%}"
                "{%- endif -%}"
                "{%- endfor -%}"
                "{%- if eff_ns.effort and not sys_ns.has_effort -%}"
                "{%- set sys_ns.chunks = ['Reasoning effort: ' + eff_ns.effort] + sys_ns.chunks -%}"
                "{%- endif -%}"
                "{%- if tools or sys_ns.chunks -%}"
                "{{- '<|system|>\\n' }}"
                "{%- if sys_ns.chunks -%}{{- sys_ns.chunks | join('\\n\\n') -}}{%- endif -%}"
                "{%- if tools -%}"
                "{%- if sys_ns.chunks -%}{{- '\\n\\n' -}}{%- endif -%}"
                "{{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>' }}"
                "{%- for tool in tools -%}"
                "{%- if tool is mapping and tool.get('type') == 'function' and tool.get('function') is mapping -%}"
                "{{- '\\n' + (tool | tojson) }}"
                "{%- elif tool is mapping and tool.get('name') -%}"
                "{%- set norm_tool = {'type': 'function', 'function': {'name': tool['name'], 'description': tool.get('description', ''), 'parameters': tool.get('parameters', {})}} -%}"
                "{{- '\\n' + (norm_tool | tojson) }}"
                "{%- else -%}"
                "{{- '\\n' + (tool | tojson) }}"
                "{%- endif -%}"
                "{%- endfor -%}"
                "{{- '\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\\n</tool_call>' }}"
                "{%- endif -%}"
                "{{- '<|end|>\\n' }}"
                "{%- endif -%}"
                "{%- set turn_ns = namespace(last_user=-1) -%}"
                "{%- for message in messages -%}"
                "{%- if message['role'] == 'user' -%}{%- set turn_ns.last_user = loop.index0 -%}{%- endif -%}"
                "{%- endfor -%}"
                "{%- for message in messages -%}"
                "{%- if loop.index0 < sys_ns.consumed -%}"
                "{%- elif message['role'] in ['system', 'developer'] -%}"
                "{{- '<|system|>\\n' + render_content(message.get('content', '')) + '<|end|>\\n' }}"
                "{%- elif message['role'] == 'user' -%}"
                "{{- '<|user|>\\n' + render_content(message.get('content', '')) + '<|end|>\\n' }}"
                "{%- elif message['role'] == 'assistant' -%}"
                "{%- set raw_content = render_content(message.get('content', '')) -%}"
                "{%- set reasoning_text = '' -%}"
                "{%- if message.get('reasoning_content') is string and message['reasoning_content'] -%}"
                "{%- set reasoning_text = message['reasoning_content'] -%}"
                "{%- elif message.get('reasoning') is string and message['reasoning'] -%}"
                "{%- set reasoning_text = message['reasoning'] -%}"
                "{%- elif '<think>' in raw_content and '</think>' in raw_content -%}"
                "{%- set reasoning_text = raw_content.split('<think>', 1)[1].split('</think>', 1)[0].strip() -%}"
                "{%- endif -%}"
                "{%- set content = raw_content.split('</think>')[-1].lstrip() if '</think>' in raw_content else raw_content -%}"
                "{{- '<|assistant|>\\n' }}"
                "{%- if loop.index0 > turn_ns.last_user and reasoning_text -%}"
                "{{- '<think>\\n' + reasoning_text + '\\n</think>\\n\\n' }}"
                "{%- endif -%}"
                "{{- content }}"
                "{%- if message.get('tool_calls') -%}"
                "{%- for tool_call in message['tool_calls'] -%}"
                "{%- set fn = tool_call['function'] if tool_call.get('function') is mapping else tool_call -%}"
                "{%- if loop.first and content -%}{{- '\\n' }}{%- elif not loop.first -%}{{- '\\n' }}{%- endif -%}"
                "{{- '<tool_call>\\n{\"name\": ' + (fn['name'] | tojson) + ', \"arguments\": ' }}"
                "{%- set fn_args = fn.get('arguments', {}) -%}"
                "{%- if fn_args is string and fn_args | trim -%}{{- fn_args }}{%- elif fn_args is string -%}{{- '{}' }}{%- else -%}{{- fn_args | tojson }}{%- endif -%}"
                "{{- '}\\n</tool_call>' }}"
                "{%- endfor -%}"
                "{%- endif -%}"
                "{{- '<|end|>\\n' }}"
                "{%- elif message['role'] == 'tool' -%}"
                "{%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' -%}{{- '<|user|>\\n' }}{%- endif -%}"
                "{%- set tcontent = render_content(message.get('content', '')) -%}"
                "{%- if tcontent.startswith('<tool_response>') -%}{{- tcontent }}{%- else -%}{{- '<tool_response>\\n' + tcontent + '\\n</tool_response>' }}{%- endif -%}"
                "{%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' -%}{{- '<|end|>\\n' }}{%- else -%}{{- '\\n' }}{%- endif -%}"
                "{%- endif -%}"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}"
                "{%- if eff_ns.effort == 'none' and not sys_ns.has_effort -%}{{- '<|assistant|>\\n<think></think>\\n\\n' }}"
                "{%- else -%}{{- '<|assistant|>\\n' }}"
                "{%- endif -%}"
                "{%- else -%}{{- eos_token }}"
                "{%- endif -%}"
            )
            tok.chat_template = chat_template_str
            tok.save_pretrained(output_dir)
            if tok.bos_token_id is not None:
                bos_id = int(tok.bos_token_id)
            if tok.eos_token_id is not None:
                eos_id = int(tok.eos_token_id)
            if tok.pad_token_id is not None:
                pad_id = int(tok.pad_token_id)
            elif eos_id is not None:
                pad_id = eos_id
            resolved_stops = []
            for cand in (tok.convert_tokens_to_ids("<|end|>"), tok.eos_token_id):
                if isinstance(cand, int) and cand >= 0 and cand != tok.unk_token_id and cand not in resolved_stops:
                    resolved_stops.append(cand)
            if resolved_stops:
                stop_ids = resolved_stops
            with open(os.path.join(output_dir, "chat_template.jinja"), "w", encoding="utf-8") as cf:
                cf.write(chat_template_str)
        except Exception as exc:
            print(f"[export] warning: tokenizer save failed: {exc}")
            with open(os.path.join(output_dir, "TOKENIZER.txt"), "w", encoding="utf-8") as f:
                f.write(f"{tokenizer_name}\n{exc}\n")
    if bos_id is not None:
        config["bos_token_id"] = bos_id
    if eos_id is not None:
        config["eos_token_id"] = eos_id
    if pad_id is not None:
        config["pad_token_id"] = pad_id
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    gen_config = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "repetition_penalty": 1.05}
    if bos_id is not None:
        gen_config["bos_token_id"] = bos_id
    if stop_ids:
        gen_config["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]
    elif eos_id is not None:
        gen_config["eos_token_id"] = eos_id
    if pad_id is not None:
        gen_config["pad_token_id"] = pad_id
    with open(os.path.join(output_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump(gen_config, f, indent=2)


def export_stage(cfg, stage: str) -> None:
    latest, best, _ = stage_paths(cfg, stage)
    out_root = getattr(cfg, "export_dir", "exports")
    seen_paths: set[str] = set()
    for kind, path in (("latest", latest), ("best", best)):
        if not os.path.exists(path):
            print(f"[export] {stage} {kind} checkpoint not found: {path}")
            continue
        real = os.path.realpath(path)
        if real in seen_paths:
            continue
        seen_paths.add(real)
        out_dir = os.path.join(out_root, stage, kind)
        export_checkpoint(path, out_dir)
        print(f"[export] {stage}/{kind} -> {out_dir}")


def export_latest_completed_stage(cfg=None) -> str | None:
    if cfg is None:
        cfg = Config()
    for stage in ("grpo", "opd", "sft", "longctx", "pretrain"):
        if stage_complete(cfg, stage):
            export_stage(cfg, stage)
            return stage
    print("[export] no completed stage checkpoint found")
    return None


if __name__ == "__main__":
    export_latest_completed_stage()
