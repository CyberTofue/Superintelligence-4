import ast
import contextlib
import json
import math
import os
import random
import re
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from data import Source, _as_text, stream_source
from model import Model, _HAS_FLEX_ATTENTION, build_flex_masks
from train import _chunked_ce_and_acc, _dist_info, _lr_multiplier, _strip_compile_prefix, build_adamw, load_model_checkpoint

EFFORT_LEVELS = ("none", "low", "medium", "high")
_SFT_MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
_SFT_OPENMATH2_SOURCE = Source(
    "openmath_instruct2_sft",
    "nvidia/OpenMathInstruct-2",
    None,
    "train_1M",
    ("problem", "generated_solution", "expected_answer"),
)
_SFT_METAMATH_SOURCE = Source(
    "metamath_sft",
    "meta-math/MetaMathQA",
    None,
    "train",
    ("query", "response"),
)
_SFT_OPENMATH_SOURCE = Source(
    "openmath_cot_sft",
    "nvidia/OpenMathReasoning",
    None,
    "cot",
    ("problem", "generated_solution", "expected_answer"),
)
_SFT_OPENCODE_SOURCE = Source(
    "opencode_sft",
    "nvidia/OpenCodeReasoning",
    "split_0",
    "split_0",
    ("input", "output"),
)
_SFT_SCIENCE_SOURCE = Source(
    "nemotron_science_sft",
    "nvidia/Llama-Nemotron-Post-Training-Dataset",
    "SFT",
    "science",
    ("input", "output"),
)
_SFT_CHAT_NEMOTRON_SOURCE = Source(
    "nemotron_chat_sft",
    "nvidia/Llama-Nemotron-Post-Training-Dataset",
    "SFT",
    "chat",
    ("input", "output"),
)
_SFT_SMOLTALK2_MAGPIE_SOURCE = Source(
    "smoltalk2_magpie_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "smoltalk_smollm3_smol_magpie_ultra_no_think",
    ("messages",),
)
_SFT_SMOLTALK2_EVERYDAY_SOURCE = Source(
    "smoltalk2_everyday_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "smoltalk_smollm3_everyday_conversations_no_think",
    ("messages",),
)
_SFT_SMOLTALK2_SYSTEMCHATS_SOURCE = Source(
    "smoltalk2_systemchats_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "smoltalk_smollm3_systemchats_30k_no_think",
    ("messages",),
)
_SFT_SMOLTALK2_OPENHERMES_SOURCE = Source(
    "smoltalk2_openhermes_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "OpenHermes_2.5_no_think",
    ("messages",),
)
_SFT_SMOLTALK2_MT_IF_THINK_SOURCE = Source(
    "smoltalk2_mt_if_think_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "multi_turn_reasoning_if_think",
    ("messages",),
)
_SFT_SMOLTALK2_SMOLAGENTS_SOURCE = Source(
    "smoltalk2_smolagents_tool_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "smolagents_toolcalling_traces_think",
    ("messages",),
)
_SFT_SMOLTALK2_HERMES_TOOL_SOURCE = Source(
    "smoltalk2_hermes_tool_sft",
    "HuggingFaceTB/smoltalk2",
    "SFT",
    "hermes_function_calling_v1_no_think",
    ("messages",),
)
_SFT_HERMES_REASONING_TOOL_SOURCE = Source(
    "hermes_reasoning_tool_sft",
    "interstellarninja/hermes_reasoning_tool_use",
    None,
    "train",
    ("conversations",),
)
_SFT_APIGEN_TOOL_SOURCE = Source(
    "apigen_tool_sft",
    "argilla/apigen-function-calling",
    None,
    "train",
    ("query", "tools", "answers"),
)
_REASONING_CUES = (
    "why",
    "how",
    "prove",
    "solve",
    "calculate",
    "compute",
    "explain",
    "compare",
    "derive",
    "find",
    "evaluate",
    "write",
    "code",
    "debug",
    "implement",
    "list",
    "difference",
    "convert",
    "translate",
    "summarize",
    "analyze",
    "analyse",
)
_STRUCTURAL_OPS = set("0123456789=+*/^%<>[]{}()`\\")


def _is_trivial_chat_prompt(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 48:
        return False
    if any(ch in _STRUCTURAL_OPS for ch in s):
        return False
    words = re.findall(r"[a-zA-Z']+", s.lower())
    if not words or len(words) > 8:
        return False
    return not any(w in _REASONING_CUES for w in words)


def _strip_trivial_thoughts(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    last_user = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            last_user = content
            out.append(msg)
        elif role == "assistant":
            if _is_trivial_chat_prompt(last_user):
                _, answer = _split_think_and_answer(content)
                out.append({"role": "assistant", "content": answer or content})
            else:
                out.append(msg)
        else:
            out.append(msg)
    return out


def _sample_adaptive_effort(rng: random.Random) -> str:
    return rng.choices(("none", "low", "medium"), weights=(0.45, 0.30, 0.25), k=1)[0]


def effort_system_prompt(effort: str) -> str:
    return f"Reasoning effort: {effort}"


def _parse_json_or_literal(raw):
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _extract_tools_list(raw_tools) -> list[dict]:
    if raw_tools is None:
        return []
    if isinstance(raw_tools, str):
        s = raw_tools.strip()
        m = re.search(r"<tools>\s*(.*?)\s*</tools>", s, flags=re.DOTALL)
        if m:
            s = m.group(1).strip()
        parsed = _parse_json_or_literal(s)
        if isinstance(parsed, list):
            return _extract_tools_list(parsed)
        if isinstance(parsed, dict):
            return _extract_tools_list([parsed])
        items: list[dict] = []
        for line in s.splitlines():
            obj = _parse_json_or_literal(line)
            if isinstance(obj, dict):
                items.extend(_extract_tools_list([obj]))
        return items
    if isinstance(raw_tools, list):
        out: list[dict] = []
        for item in raw_tools:
            if isinstance(item, str):
                out.extend(_extract_tools_list(item))
            elif isinstance(item, dict):
                if item.get("type") == "function" and isinstance(item.get("function"), dict) and item["function"].get("name"):
                    out.append(item)
                elif item.get("name"):
                    fn = {
                        "name": str(item["name"]),
                        "description": str(item.get("description") or ""),
                        "parameters": item.get("parameters") if isinstance(item.get("parameters"), dict) else {},
                    }
                    out.append({"type": "function", "function": fn})
        return out
    return []


def format_tools_system_block(tools: list[dict]) -> str:
    if not tools:
        return ""
    lines = [json.dumps(t, ensure_ascii=False) for t in tools]
    joined = "\n".join(lines)
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{joined}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n"
        "</tool_call>"
    )


def _canonicalize_tool_calls(text: str) -> str | None:
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)
    matches = list(pattern.finditer(text))
    if not matches:
        return text
    parts = []
    last_end = 0
    for m in matches:
        parts.append(text[last_end : m.start()])
        obj = _parse_json_or_literal(m.group(1))
        if not isinstance(obj, dict) or not obj.get("name"):
            return None
        args = obj.get("arguments", {})
        if isinstance(args, str):
            parsed_args = _parse_json_or_literal(args)
            if isinstance(parsed_args, dict):
                args = parsed_args
        if not isinstance(args, dict):
            return None
        payload = json.dumps({"name": str(obj["name"]), "arguments": args}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{payload}\n</tool_call>")
        last_end = m.end()
    parts.append(text[last_end:])
    return "".join(parts).strip()


def _wrap_tool_response(content: str) -> str:
    s = content.strip()
    if not s:
        return ""
    if s.startswith("<tool_response>") and s.endswith("</tool_response>"):
        return s
    return f"<tool_response>\n{s}\n</tool_response>"


def _build_tool_messages(raw_messages: list[dict], tools: list[dict], rng: random.Random) -> list[dict[str, str]] | None:
    if not tools or not isinstance(raw_messages, list):
        return None
    tool_sys = format_tools_system_block(tools)
    conv: list[dict[str, str]] = [{"role": "system", "content": tool_sys}]
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or item.get("from") or "").strip().lower()
        content = _as_text(item.get("content") if "content" in item else item.get("value"))
        if raw_role in ("system",):
            continue
        if raw_role in ("human", "user"):
            if not content:
                continue
            if conv[-1]["role"] == "user":
                conv[-1]["content"] = conv[-1]["content"] + "\n\n" + content
            else:
                conv.append({"role": "user", "content": content})
        elif raw_role in ("tool", "observation", "function"):
            wrapped = _wrap_tool_response(content)
            if not wrapped:
                continue
            if conv[-1]["role"] == "user":
                conv[-1]["content"] = conv[-1]["content"] + "\n" + wrapped
            else:
                conv.append({"role": "user", "content": wrapped})
        elif raw_role in ("gpt", "assistant"):
            raw_reasoning = _as_text(item.get("reasoning_content") if "reasoning_content" in item else item.get("reasoning"))
            reasoning, answer = _split_think_and_answer(content) if content else ("", "")
            if raw_reasoning and not reasoning:
                reasoning = raw_reasoning
            call_blocks: list[str] = []
            raw_calls = item.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        return None
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = fn.get("name")
                    if not name:
                        return None
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        parsed_args = _parse_json_or_literal(args) if args.strip() else {}
                        if isinstance(parsed_args, dict):
                            args = parsed_args
                        else:
                            return None
                    if not isinstance(args, dict):
                        return None
                    payload = json.dumps({"name": str(name), "arguments": args}, ensure_ascii=False)
                    call_blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
            fixed_answer = _canonicalize_tool_calls(answer) if answer else ""
            if fixed_answer is None:
                return None
            if call_blocks:
                calls_str = "\n".join(call_blocks)
                fixed_answer = f"{fixed_answer}\n{calls_str}" if fixed_answer else calls_str
            if not fixed_answer:
                continue
            if (
                "<tool_call>" not in fixed_answer
                and conv[-1]["role"] == "user"
                and not conv[-1]["content"].startswith("<tool_response>")
                and _is_trivial_chat_prompt(conv[-1]["content"])
            ):
                reasoning = ""
            full_asst = f"<think>\n{reasoning}\n</think>\n\n{fixed_answer}" if reasoning else fixed_answer
            if conv[-1]["role"] == "assistant":
                continue
            conv.append({"role": "assistant", "content": full_asst})
    asst_indices = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
    if not asst_indices:
        return None
    pick_idx = rng.choice(asst_indices)
    trimmed = conv[: pick_idx + 1]
    if not any(m["role"] == "user" for m in trimmed):
        return None
    return trimmed


def _extract_boxed_raw(text: str) -> str | None:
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
                    return text[start:j].strip()
                depth -= 1
        idx = text.rfind("\\boxed{", 0, idx)
    return None


def _strip_think_tags(text: str) -> str:
    return text.replace("<think>", "").replace("</think>", "").strip()


def _split_think_and_answer(output: str) -> tuple[str, str]:
    text = output.strip()
    open_idx = text.find("<think>")
    close_idx = text.find("</think>")
    if open_idx != -1 and close_idx > open_idx:
        reasoning = text[open_idx + len("<think>") : close_idx].strip()
        answer = text[close_idx + len("</think>") :].strip()
        if answer:
            return reasoning, answer
    return "", _strip_think_tags(text)


def _split_gsm8k(answer: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"<<[^>]*>>", "", answer).strip()
    match = re.search(r"####\s*([^\n]+)", cleaned)
    if not match:
        return None
    body = _strip_think_tags(cleaned[: match.start()])
    final = match.group(1).strip()
    if not final:
        return None
    return body, f"\\boxed{{{final}}}"


def _split_boxed_solution(solution: str, expected: str | None = None) -> tuple[str, str] | None:
    text = _strip_think_tags(solution)
    final = _extract_boxed_raw(text) or ((expected or "").strip() or None)
    if not final:
        return None
    return text, f"\\boxed{{{final}}}"


def _classify_effort(reasoning_tokens: int, cfg: Config) -> str | None:
    if reasoning_tokens <= getattr(cfg, "sft_low_max_tokens", 256):
        return "low"
    if reasoning_tokens <= getattr(cfg, "sft_medium_max_tokens", 1024):
        return "medium"
    if reasoning_tokens <= getattr(cfg, "sft_high_max_tokens", 4096):
        return "high"
    return None


def _build_effort_reply(reasoning: str, final_body: str, effort: str) -> str:
    if effort == "none" or not reasoning:
        return f"<think></think>\n\n{final_body}"
    return f"<think>\n{reasoning}\n</think>\n\n{final_body}"


def _sft_split_train_val(ds, reserve: int, *, take_val: bool):
    n = len(ds)
    k = min(max(1, int(reserve)), max(1, n // 10)) if n > 1 else 0
    if k <= 0:
        return ds if not take_val else (ds[:0] if isinstance(ds, list) else ds.select([]))
    idx = range(n - k, n) if take_val else range(0, n - k)
    return [ds[i] for i in idx] if isinstance(ds, list) else ds.select(idx)


def _gsm8k_sft_stream(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    base_ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
    base_ds = _sft_split_train_val(base_ds, 128, take_val=False)
    epoch = 0
    while True:
        for ex in base_ds.shuffle(seed=cfg.seed + seed_offset + epoch):
            q = (ex.get("question") or "").strip()
            split = _split_gsm8k(ex.get("answer") or "")
            if q and split is not None:
                yield f"{q}\n\nPut your final answer inside \\boxed{{}}.", split[0], split[1]
        epoch += 1


def _math_sft_stream(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    datasets = [
        _sft_split_train_val(load_dataset("EleutherAI/hendrycks_math", name=name, split="train", cache_dir=cache_dir), 32, take_val=False)
        for name in _SFT_MATH_CONFIGS
    ]
    epoch = 0
    while True:
        iters = [iter(ds.shuffle(seed=cfg.seed + seed_offset + epoch * 17 + i)) for i, ds in enumerate(datasets)]
        alive = list(range(len(iters)))
        while alive:
            for idx in list(alive):
                try:
                    ex = next(iters[idx])
                except StopIteration:
                    alive.remove(idx)
                    continue
                prob = (ex.get("problem") or "").strip()
                split = _split_boxed_solution(ex.get("solution") or "")
                if prob and split is not None:
                    yield f"{prob}\n\nPut your final answer inside \\boxed{{}}.", split[0], split[1]
        epoch += 1


def _openmath_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_OPENMATH_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            prob = (ex.get("problem") or "").strip()
            sol = (ex.get("generated_solution") or "").strip()
            ans = (ex.get("expected_answer") or "").strip()
            split = _split_boxed_solution(sol, expected=ans)
            if not prob or split is None:
                continue
            yielded = True
            yield f"{prob}\n\nPut your final answer inside \\boxed{{}}.", split[0], split[1]
        if not yielded:
            return
        epoch += 1


def _opencode_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_OPENCODE_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            prompt = _as_text(ex.get("input"))
            output = _as_text(ex.get("output"))
            if not prompt or not output:
                continue
            reasoning, answer = _split_think_and_answer(output)
            if not answer:
                continue
            yielded = True
            yield prompt, reasoning, answer
        if not yielded:
            return
        epoch += 1


def _science_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_SCIENCE_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            prompt = _as_text(ex.get("input"))
            output = _as_text(ex.get("output"))
            if not prompt or not output:
                continue
            reasoning, answer = _split_think_and_answer(output)
            if not answer:
                continue
            yielded = True
            yield prompt, reasoning, answer
        if not yielded:
            return
        epoch += 1


def _arc_sft_stream(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    datasets = [
        _sft_split_train_val(load_dataset("allenai/ai2_arc", name=name, split="train", cache_dir=cache_dir), 64, take_val=False)
        for name in ("ARC-Challenge", "ARC-Easy")
    ]
    epoch = 0
    while True:
        iters = [iter(ds.shuffle(seed=cfg.seed + seed_offset + epoch * 7 + i)) for i, ds in enumerate(datasets)]
        alive = list(range(len(iters)))
        while alive:
            for idx in list(alive):
                try:
                    ex = next(iters[idx])
                except StopIteration:
                    alive.remove(idx)
                    continue
                ans = (ex.get("answerKey") or "").strip()
                choices = ex.get("choices") or {}
                texts = choices.get("text") or []
                labels = choices.get("label") or []
                if not ans or not texts:
                    continue
                options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
                label_map = dict(zip(labels, texts))
                chosen = label_map.get(ans, "")
                prompt = f"{ex['question']}\n{options}\nPut the final answer letter inside \\boxed{{}}."
                reasoning = f"Evaluating the options, {ans} ({chosen}) best answers the question." if chosen else f"Option {ans} best answers the question."
                yield prompt, reasoning, f"\\boxed{{{ans}}}"
        epoch += 1


def _normalize_chat_messages(raw_messages) -> list[dict[str, str]] | None:
    if not isinstance(raw_messages, list):
        return None
    cleaned: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = _as_text(item.get("content"))
        if role not in ("system", "user", "assistant") or not content:
            continue
        if role == "system" and cleaned:
            continue
        if cleaned and cleaned[-1]["role"] == role:
            continue
        cleaned.append({"role": role, "content": content})
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    has_user = any(m["role"] == "user" for m in cleaned)
    has_assistant = any(m["role"] == "assistant" for m in cleaned)
    if not (has_user and has_assistant):
        return None
    return cleaned


def _nemotron_chat_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_CHAT_NEMOTRON_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            raw_in = ex.get("input")
            output = _as_text(ex.get("output"))
            if not output:
                continue
            if isinstance(raw_in, list) and len(raw_in) > 1:
                msgs = _normalize_chat_messages(list(raw_in) + [{"role": "assistant", "content": output}])
                if msgs is not None:
                    yielded = True
                    yield _strip_trivial_thoughts(msgs), "", ""
                continue
            prompt = _as_text(raw_in)
            if not prompt:
                continue
            reasoning, answer = _split_think_and_answer(output)
            if not answer:
                continue
            if _is_trivial_chat_prompt(prompt):
                reasoning = ""
            yielded = True
            yield prompt, reasoning, answer
        if not yielded:
            return
        epoch += 1


def _smoltalk_sft_stream(source: Source, cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(source, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            msgs = _normalize_chat_messages(ex.get("messages"))
            if msgs is None:
                continue
            yielded = True
            yield _strip_trivial_thoughts(msgs), "", ""
        if not yielded:
            return
        epoch += 1


def _procedural_chat_sft_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 901)
    greetings = [
        ("hi", "Hi! How can I help you?"),
        ("Hi!", "Hi! What can I help you with today?"),
        ("hello", "Hello! How can I help?"),
        ("hey", "Hey! What would you like to work on?"),
        ("thanks", "You're welcome! Let me know if you need anything else."),
    ]
    identities = [
        ("what is your name", "I'm Superintelligence 4."),
        ("What is your name?", "My name is Superintelligence 4."),
        ("who are you", "I'm Superintelligence 4, a 1.20B-parameter reasoning model."),
        ("what model are you", "Superintelligence 4 (1.20B parameters)."),
    ]
    one_word_facts = [
        ("Reply with one word only: What is the capital of France?", "Paris"),
        ("Answer in a single word: Is 17 a prime number (Yes or No)?", "Yes"),
        ("One word only: What planet is known as the Red Planet?", "Mars"),
        ("Respond with one word: What is the chemical symbol for gold?", "Au"),
        ("Choose one word only (hot or cold): What is ice?", "cold"),
    ]
    json_actions = [
        ("search", "quantum error correction"),
        ("calculate", "17 + 24"),
        ("open_file", "config.py"),
        ("summarize", "quarterly report"),
        ("fetch_status", "cluster-node-3"),
    ]
    while True:
        kind = rng.choices(
            ["greet", "identity", "direct_constraint", "json_mode", "carry_arith", "power_chain", "percent", "rate", "linear"],
            weights=[0.05, 0.04, 0.08, 0.08, 0.14, 0.22, 0.15, 0.12, 0.12],
            k=1,
        )[0]
        if kind == "greet":
            q, a = rng.choice(greetings)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "", ""
        elif kind == "identity":
            q, a = rng.choice(identities)
            if rng.random() < 0.5:
                gq, ga = rng.choice(greetings[:4])
                yield [{"role": "user", "content": gq}, {"role": "assistant", "content": ga}, {"role": "user", "content": q}, {"role": "assistant", "content": a}], "", ""
            else:
                yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "", ""
        elif kind == "direct_constraint":
            q, a = rng.choice(one_word_facts)
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "", ""
        elif kind == "json_mode":
            act, tgt = rng.choice(json_actions)
            pri = rng.randint(1, 5)
            payload = json.dumps({"action": act, "target": tgt, "priority": pri}, ensure_ascii=False)
            q = f"Return valid JSON only with keys \"action\", \"target\", and \"priority\" for action '{act}' on '{tgt}' with priority {pri}. Do not include markdown fences or extra text."
            r = f"Constructing exact JSON object with action='{act}', target='{tgt}', and priority={pri}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{payload}"}], "", ""
        elif kind == "carry_arith":
            mode = rng.choices(["add", "sub", "mul"], weights=[0.45, 0.30, 0.25], k=1)[0]
            if mode == "add":
                a = rng.randint(14, 689)
                b = rng.randint(17, 689)
                val = a + b
                a_hi, a_lo = (a // 10) * 10, a % 10
                b_hi, b_lo = (b // 10) * 10, b % 10
                q = rng.choice([f"What is {a} + {b}?", f"Compute {a} + {b}. Reply with the number only."])
                r = f"Split tens and ones: ({a_hi} + {b_hi}) + ({a_lo} + {b_lo}) = {a_hi + b_hi} + {a_lo + b_lo} = {val}."
            elif mode == "sub":
                lo = rng.randint(16, 489)
                hi = lo + rng.randint(14, 489)
                val = hi - lo
                lo_hi, lo_lo = (lo // 10) * 10, lo % 10
                mid = hi - lo_hi
                q = rng.choice([f"What is {hi} - {lo}?", f"Compute {hi} - {lo}. Reply with the number only."])
                r = f"Subtract tens then ones: {hi} - {lo_hi} = {mid}, then {mid} - {lo_lo} = {val}."
            else:
                a = rng.randint(12, 49)
                b = rng.randint(12, 39)
                val = a * b
                b_hi, b_lo = (b // 10) * 10, b % 10
                p_hi, p_lo = a * b_hi, a * b_lo
                q = rng.choice([f"What is {a} * {b}?", f"Compute {a} * {b}. Reply with the number only."])
                r = f"Distribute {b} = {b_hi} + {b_lo}: {a} * {b_hi} = {p_hi} and {a} * {b_lo} = {p_lo}, so {p_hi} + {p_lo} = {val}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{val}"}], "", ""
        elif kind == "power_chain":
            n = rng.randint(2, 20)
            exp = rng.choice([2, 2, 3])
            val = n ** exp
            word = "squared" if exp == 2 else "cubed"
            q1 = rng.choice([f"what does {n} {word} equal", f"What is {n} {word}?", f"What is {n}^{exp}?"])
            r1 = f"{n} {word} is {n} * {n} = {val}." if exp == 2 else f"{n} cubed is {n} * {n} * {n} = {val}."
            add_v = rng.randint(2, 30)
            q2 = rng.choice([f"now add {add_v}", f"add {add_v} to that"])
            r2 = f"Starting from {val}, adding {add_v} gives {val} + {add_v} = {val + add_v}."
            prefix = []
            if rng.random() < 0.4:
                iq, ia = rng.choice(identities)
                prefix = [{"role": "user", "content": iq}, {"role": "assistant", "content": ia}]
            if rng.random() < 0.5:
                yield prefix + [{"role": "user", "content": q1}, {"role": "assistant", "content": f"<think>\n{r1}\n</think>\n\n{val}"}], "", ""
            else:
                yield prefix + [{"role": "user", "content": q1}, {"role": "assistant", "content": str(val)}, {"role": "user", "content": q2}, {"role": "assistant", "content": f"<think>\n{r2}\n</think>\n\n{val + add_v}"}], "", ""
        elif kind == "percent":
            pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75])
            base = rng.choice([40, 60, 80, 100, 120, 160, 200, 240, 300, 400, 500])
            ans = (pct * base) // 100
            q = f"What is {pct}% of {base}?"
            r = f"{pct}% of {base} is ({pct} / 100) * {base} = {ans}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{ans}"}], "", ""
        elif kind == "rate":
            speed = rng.choice([30, 40, 50, 60, 70, 80, 90, 100])
            hours = rng.choice([1.5, 2, 2.5, 3, 3.5, 4])
            dist = speed * hours
            dist_s = str(int(dist)) if dist == int(dist) else f"{dist:g}"
            q = f"A train travels at {speed} miles per hour for {hours} hours. How many miles does it travel?"
            r = f"Distance is speed times time: {speed} * {hours} = {dist_s} miles."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\n{dist_s} miles"}], "", ""
        else:
            a = rng.randint(2, 12)
            x = rng.randint(1, 20)
            b = rng.randint(1, 30)
            c = a * x + b
            q = f"Solve for x: {a}x + {b} = {c}"
            r = f"Subtract {b}: {a}x = {c - b}. Divide by {a}: x = {x}."
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{r}\n</think>\n\nx = {x}"}], "", ""


def _chat_sft_stream(cfg: Config, seed_offset: int = 0):
    subsources = [
        ("nemotron_chat", 0.18, lambda: _nemotron_chat_sft_stream(cfg, seed_offset)),
        ("smoltalk2_magpie", 0.20, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_MAGPIE_SOURCE, cfg, seed_offset + 31)),
        ("smoltalk2_everyday", 0.20, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_EVERYDAY_SOURCE, cfg, seed_offset + 67)),
        ("smoltalk2_systemchats", 0.10, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_SYSTEMCHATS_SOURCE, cfg, seed_offset + 101)),
        ("smoltalk2_openhermes", 0.12, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_OPENHERMES_SOURCE, cfg, seed_offset + 127)),
        ("smoltalk2_mt_if_think", 0.16, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_MT_IF_THINK_SOURCE, cfg, seed_offset + 149)),
        ("procedural_chat_math", 0.04, lambda: _procedural_chat_sft_stream(cfg, seed_offset + 181)),
    ]
    rng = random.Random(cfg.seed + seed_offset + 409)
    iters: list = [None] * len(subsources)
    alive = list(range(len(subsources)))
    while alive:
        weights = [subsources[i][1] for i in alive]
        idx = rng.choices(alive, weights=weights, k=1)[0]
        try:
            if iters[idx] is None:
                iters[idx] = iter(subsources[idx][2]())
            yield next(iters[idx])
        except StopIteration:
            alive.remove(idx)
        except Exception as exc:
            print(f"[sft] chat subsource dropped: {subsources[idx][0]} ({type(exc).__name__}: {exc})")
            alive.remove(idx)


def _split_metamath(response: str) -> tuple[str, str] | None:
    text = _strip_think_tags(response)
    match = re.search(r"The answer is:\s*([^\n]+)", text)
    if match:
        final = match.group(1).strip()
        body = text[: match.start()].strip()
        body = re.sub(r"\n?####\s*[^\n]*$", "", body).strip()
        if final and body:
            return body, f"\\boxed{{{final}}}"
    return _split_boxed_solution(text)


def _openmath2_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_OPENMATH2_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=512, data_dir=cfg.data_dir):
            prob = (ex.get("problem") or "").strip()
            sol = (ex.get("generated_solution") or "").strip()
            ans = (ex.get("expected_answer") or "").strip()
            split = _split_boxed_solution(sol, expected=ans)
            if not prob or split is None:
                continue
            yielded = True
            yield f"{prob}\n\nPut your final answer inside \\boxed{{}}.", split[0], split[1]
        if not yielded:
            return
        epoch += 1


def _metamath_sft_stream(cfg: Config, seed_offset: int = 0):
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_METAMATH_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=512, data_dir=cfg.data_dir):
            q = (ex.get("query") or "").strip()
            resp = (ex.get("response") or "").strip()
            split = _split_metamath(resp)
            if not q or split is None:
                continue
            yielded = True
            yield f"{q}\n\nPut your final answer inside \\boxed{{}}.", split[0], split[1]
        if not yielded:
            return
        epoch += 1


def _sciq_sft_stream(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    ds = load_dataset("allenai/sciq", split="train", cache_dir=cache_dir)
    rng = random.Random(cfg.seed + seed_offset + 521)
    labels = ("A", "B", "C", "D")
    epoch = 0
    while True:
        for ex in ds.shuffle(seed=cfg.seed + seed_offset + epoch):
            q = (ex.get("question") or "").strip()
            correct = (ex.get("correct_answer") or "").strip()
            support = (ex.get("support") or "").strip()
            distractors = [
                (ex.get(k) or "").strip()
                for k in ("distractor1", "distractor2", "distractor3")
            ]
            if not q or not correct or not support or any(not d for d in distractors):
                continue
            opts = [correct] + distractors
            rng.shuffle(opts)
            ans_idx = opts.index(correct)
            ans_label = labels[ans_idx]
            options_str = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, opts))
            prompt = f"{q}\n{options_str}\nPut the final answer letter inside \\boxed{{}}."
            reasoning = f"{support}\nTherefore, option {ans_label} ({correct}) is the correct answer."
            yield prompt, reasoning, f"\\boxed{{{ans_label}}}"
        epoch += 1


def _hermes_reasoning_tool_sft_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 701)
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_HERMES_REASONING_TOOL_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            tools = _extract_tools_list(ex.get("tools"))
            msgs = _build_tool_messages(ex.get("conversations"), tools, rng)
            if msgs is None:
                continue
            yielded = True
            yield msgs, "", ""
        if not yielded:
            return
        epoch += 1


def _smoltalk2_tool_sft_stream(source: Source, cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 733)
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(source, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            kwargs = ex.get("chat_template_kwargs")
            if isinstance(kwargs, str):
                kwargs = _parse_json_or_literal(kwargs)
            if not isinstance(kwargs, dict):
                continue
            tools = _extract_tools_list(kwargs.get("xml_tools"))
            msgs = _build_tool_messages(ex.get("messages"), tools, rng)
            if msgs is None:
                continue
            yielded = True
            yield msgs, "", ""
        if not yielded:
            return
        epoch += 1


def _apigen_tool_sft_stream(cfg: Config, seed_offset: int = 0):
    skip_n = max(64, int(getattr(cfg, "grpo_eval_samples", 64))) * 2
    epoch = 0
    while True:
        yielded = False
        for ex in stream_source(_SFT_APIGEN_TOOL_SOURCE, seed=cfg.seed + seed_offset + epoch, buffer_size=256, data_dir=cfg.data_dir):
            ex_id = ex.get("id")
            if isinstance(ex_id, int) and ex_id < skip_n:
                continue
            query = (ex.get("query") or "").strip()
            tools = _extract_tools_list(ex.get("tools"))
            answers = _parse_json_or_literal(ex.get("answers"))
            if not query or not tools or not isinstance(answers, list) or not answers:
                continue
            call_blocks = []
            valid = True
            for call in answers:
                if not isinstance(call, dict) or not call.get("name"):
                    valid = False
                    break
                args = call.get("arguments", {})
                if not isinstance(args, dict):
                    valid = False
                    break
                call_blocks.append("<tool_call>\n" + json.dumps({"name": str(call["name"]), "arguments": args}, ensure_ascii=False) + "\n</tool_call>")
            if not valid or not call_blocks:
                continue
            msgs = [
                {"role": "system", "content": format_tools_system_block(tools)},
                {"role": "user", "content": query},
                {"role": "assistant", "content": "\n".join(call_blocks)},
            ]
            yielded = True
            yield msgs, "", ""
        if not yielded:
            return
        epoch += 1


def _procedural_tool_sft_stream(cfg: Config, seed_offset: int = 0):
    rng = random.Random(cfg.seed + seed_offset + 811)
    tool_bank = [
        {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between two currencies.", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}}},
        {"type": "function", "function": {"name": "search_docs", "description": "Search internal documentation by query.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "get_stock_price", "description": "Fetch the latest stock quote for a ticker symbol.", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    ]
    cities = ["Paris", "Tokyo", "London", "Warsaw", "New York", "Berlin", "Seoul", "Toronto"]
    tickers = [("AAPL", "Apple", 214.5), ("NVDA", "NVIDIA", 138.2), ("MSFT", "Microsoft", 442.8), ("GOOGL", "Alphabet", 189.4)]
    no_tool_qa = [
        ("hi", "Hi! How can I help you today?"),
        ("What is your name?", "I'm Superintelligence 4, a 1.20B-parameter reasoning language model."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("Explain what a binary search tree is in one sentence.", "A binary search tree is a tree data structure where each node's left subtree holds smaller keys and its right subtree holds larger keys."),
    ]
    while True:
        sys_block = format_tools_system_block(tool_bank)
        roll = rng.random()
        if roll < 0.45:
            if rng.random() < 0.5:
                q, a = rng.choice(no_tool_qa)
                yield [{"role": "system", "content": sys_block}, {"role": "user", "content": q}, {"role": "assistant", "content": a}], "", ""
            else:
                n = rng.randint(3, 19)
                val = n * n
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"What is {n} squared?"},
                    {"role": "assistant", "content": f"<think>\nNone of the provided tools are needed for basic arithmetic. {n} squared is {n} * {n} = {val}.\n</think>\n\n{val}"},
                ], "", ""
        elif roll < 0.70:
            city = rng.choice(cities)
            unit = rng.choice(["celsius", "fahrenheit"])
            temp = rng.randint(5, 30) if unit == "celsius" else rng.randint(40, 86)
            cond = rng.choice(["sunny", "cloudy", "rainy", "clear"])
            call_json = json.dumps({"name": "get_weather", "arguments": {"city": city, "unit": unit}}, ensure_ascii=False)
            resp_json = json.dumps({"city": city, "temperature": temp, "unit": unit, "condition": cond}, ensure_ascii=False)
            call_turn = f"<think>\nThe user wants the current weather in {city} in {unit}. I should call get_weather.\n</think>\n\n<tool_call>\n{call_json}\n</tool_call>"
            if rng.random() < 0.45:
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"What's the weather in {city} in {unit}?"},
                    {"role": "assistant", "content": call_turn},
                ], "", ""
            else:
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"What's the weather in {city} in {unit}?"},
                    {"role": "assistant", "content": call_turn},
                    {"role": "user", "content": f"<tool_response>\n{resp_json}\n</tool_response>"},
                    {"role": "assistant", "content": f"<think>\nThe tool returned {temp} degrees {unit} and {cond} for {city}.\n</think>\n\nIt is currently {temp} degrees {unit} and {cond} in {city}."},
                ], "", ""
        elif roll < 0.85:
            c1, c2 = rng.sample(cities, 2)
            t1, t2 = rng.randint(8, 28), rng.randint(8, 28)
            call1 = json.dumps({"name": "get_weather", "arguments": {"city": c1, "unit": "celsius"}}, ensure_ascii=False)
            call2 = json.dumps({"name": "get_weather", "arguments": {"city": c2, "unit": "celsius"}}, ensure_ascii=False)
            r1 = json.dumps({"city": c1, "temperature": t1, "unit": "celsius"}, ensure_ascii=False)
            r2 = json.dumps({"city": c2, "temperature": t2, "unit": "celsius"}, ensure_ascii=False)
            par_turn = f"<think>\nI need weather data for both {c1} and {c2}, so I can call get_weather twice in parallel.\n</think>\n\n<tool_call>\n{call1}\n</tool_call>\n<tool_call>\n{call2}\n</tool_call>"
            warmer = c1 if t1 >= t2 else c2
            if rng.random() < 0.5:
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"Compare the current temperatures in {c1} and {c2} in celsius."},
                    {"role": "assistant", "content": par_turn},
                ], "", ""
            else:
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"Compare the current temperatures in {c1} and {c2} in celsius."},
                    {"role": "assistant", "content": par_turn},
                    {"role": "user", "content": f"<tool_response>\n{r1}\n</tool_response>\n<tool_response>\n{r2}\n</tool_response>"},
                    {"role": "assistant", "content": f"<think>\n{c1} is {t1}C and {c2} is {t2}C, so {warmer} is warmer (or tied).\n</think>\n\n{c1} is currently {t1}C and {c2} is {t2}C."},
                ], "", ""
        else:
            sym, comp, price = rng.choice(tickers)
            call_json = json.dumps({"name": "get_stock_price", "arguments": {"ticker": sym}}, ensure_ascii=False)
            call_turn = f"<think>\nI should call get_stock_price with ticker {sym}.\n</think>\n\n<tool_call>\n{call_json}\n</tool_call>"
            if rng.random() < 0.35:
                err_json = json.dumps({"error": f"Ticker {sym} temporarily unavailable"}, ensure_ascii=False)
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"Check the latest stock price for {comp} ({sym})."},
                    {"role": "assistant", "content": call_turn},
                    {"role": "user", "content": f"<tool_response>\n{err_json}\n</tool_response>"},
                    {"role": "assistant", "content": f"<think>\nThe tool returned an error, so I should inform the user instead of guessing a price.\n</think>\n\nI couldn't retrieve the current stock price for {comp} ({sym}) because the quote service reported that the ticker is temporarily unavailable."},
                ], "", ""
            elif rng.random() < 0.5:
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"Check the latest stock price for {comp} ({sym})."},
                    {"role": "assistant", "content": call_turn},
                ], "", ""
            else:
                resp_json = json.dumps({"ticker": sym, "price_usd": price}, ensure_ascii=False)
                yield [
                    {"role": "system", "content": sys_block},
                    {"role": "user", "content": f"Check the latest stock price for {comp} ({sym})."},
                    {"role": "assistant", "content": call_turn},
                    {"role": "user", "content": f"<tool_response>\n{resp_json}\n</tool_response>"},
                    {"role": "assistant", "content": f"<think>\nThe quote for {sym} is ${price}.\n</think>\n\nThe latest stock price for {comp} ({sym}) is ${price}."},
                ], "", ""


def _tool_sft_stream(cfg: Config, seed_offset: int = 0):
    subsources = [
        ("hermes_reasoning_tool", 0.35, lambda: _hermes_reasoning_tool_sft_stream(cfg, seed_offset)),
        ("smoltalk2_smolagents", 0.20, lambda: _smoltalk2_tool_sft_stream(_SFT_SMOLTALK2_SMOLAGENTS_SOURCE, cfg, seed_offset + 41)),
        ("smoltalk2_hermes", 0.20, lambda: _smoltalk2_tool_sft_stream(_SFT_SMOLTALK2_HERMES_TOOL_SOURCE, cfg, seed_offset + 83)),
        ("apigen", 0.15, lambda: _apigen_tool_sft_stream(cfg, seed_offset + 131)),
        ("procedural_tool", 0.10, lambda: _procedural_tool_sft_stream(cfg, seed_offset + 193)),
    ]
    rng = random.Random(cfg.seed + seed_offset + 613)
    iters: list = [None] * len(subsources)
    alive = list(range(len(subsources)))
    while alive:
        weights = [subsources[i][1] for i in alive]
        idx = rng.choices(alive, weights=weights, k=1)[0]
        try:
            if iters[idx] is None:
                iters[idx] = iter(subsources[idx][2]())
            yield next(iters[idx])
        except StopIteration:
            alive.remove(idx)
        except Exception as exc:
            print(f"[sft] tool subsource dropped: {subsources[idx][0]} ({type(exc).__name__}: {exc})")
            alive.remove(idx)


def _sft_example_stream(cfg: Config, seed_offset: int = 0):
    sources = [
        ("openmath2", getattr(cfg, "sft_openmath2_weight", 0.11), lambda: _openmath2_sft_stream(cfg, seed_offset)),
        ("metamath", getattr(cfg, "sft_metamath_weight", 0.09), lambda: _metamath_sft_stream(cfg, seed_offset)),
        ("gsm8k", getattr(cfg, "sft_gsm8k_weight", 0.07), lambda: _gsm8k_sft_stream(cfg, seed_offset)),
        ("math", getattr(cfg, "sft_math_weight", 0.11), lambda: _math_sft_stream(cfg, seed_offset)),
        ("openmath", getattr(cfg, "sft_openmath_weight", 0.14), lambda: _openmath_sft_stream(cfg, seed_offset)),
        ("opencode", getattr(cfg, "sft_opencode_weight", 0.12), lambda: _opencode_sft_stream(cfg, seed_offset)),
        ("science", getattr(cfg, "sft_science_weight", 0.06), lambda: _science_sft_stream(cfg, seed_offset)),
        ("sciq", getattr(cfg, "sft_sciq_weight", 0.03), lambda: _sciq_sft_stream(cfg, seed_offset)),
        ("arc", getattr(cfg, "sft_arc_weight", 0.01), lambda: _arc_sft_stream(cfg, seed_offset)),
        ("chat", getattr(cfg, "sft_chat_weight", 0.18), lambda: _chat_sft_stream(cfg, seed_offset)),
        ("tool", getattr(cfg, "sft_tool_weight", 0.08), lambda: _tool_sft_stream(cfg, seed_offset)),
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
            print(f"[sft] source dropped: {sources[idx][0]} ({type(exc).__name__}: {exc})")
            alive.remove(idx)


def format_sft_example(question: str, answer: str, tok, max_seq_len: int, effort: str = "medium") -> tuple[list[int], list[int]]:
    sys_msg = {"role": "system", "content": effort_system_prompt(effort)}
    user_msg = {"role": "user", "content": question}
    prompt_text = tok.apply_chat_template([sys_msg, user_msg], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(
        [sys_msg, user_msg, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if full_ids[: len(prompt_ids)] != prompt_ids:
        answer_ids = tok(answer, add_special_tokens=False).input_ids
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        full_ids = prompt_ids + answer_ids + eos
    prompt_len = min(len(prompt_ids), len(full_ids))
    full_ids = full_ids[:max_seq_len]
    labels = ([-100] * prompt_len + full_ids[prompt_len:])[: len(full_ids)]
    return full_ids, labels


def _classify_messages_effort(messages: list[dict[str, str]], tok, cfg: Config) -> str | None:
    last_content = None
    for msg in messages:
        if msg["role"] == "assistant":
            last_content = msg["content"]
    if last_content is None:
        return "none"
    reasoning, _ = _split_think_and_answer(last_content)
    if not reasoning:
        return "none"
    r_len = len(tok(reasoning, add_special_tokens=False).input_ids)
    return _classify_effort(r_len, cfg)


def format_sft_messages(messages: list[dict[str, str]], tok, max_seq_len: int, effort: str = "none") -> tuple[list[int], list[int]]:
    sys_content = effort_system_prompt(effort)
    start_idx = 0
    if messages and messages[0]["role"] == "system":
        extra_sys = messages[0]["content"].strip()
        if extra_sys:
            sys_content = f"{sys_content}\n\n{extra_sys}"
        start_idx = 1
    body = messages[start_idx:]
    last_asst = -1
    for idx, msg in enumerate(body):
        if msg["role"] == "assistant":
            last_asst = idx
    if last_asst < 0:
        return [], []
    last_real_user = -1
    for idx, msg in enumerate(body[: last_asst + 1]):
        if msg["role"] == "user" and not msg["content"].strip().startswith("<tool_response>"):
            last_real_user = idx
    conv: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
    for idx, msg in enumerate(body[: last_asst + 1]):
        role = msg["role"]
        content = msg["content"].strip()
        if role == "assistant":
            reasoning, answer = _split_think_and_answer(content)
            if idx < last_asst:
                if idx > last_real_user and reasoning:
                    content = f"<think>\n{reasoning}\n</think>\n\n{answer}"
                else:
                    content = answer
            else:
                content = _build_effort_reply(reasoning, answer, effort if reasoning else "none")
        conv.append({"role": role, "content": content})
    start_text = tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    start_ids = tok(start_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if len(start_ids) >= len(full_ids) or full_ids[: len(start_ids)] != start_ids:
        end_tok = getattr(tok, "eos_token", None) or "<|im_end|>"
        target_ids = tok(conv[-1]["content"] + end_tok, add_special_tokens=False).input_ids
        full_ids = start_ids + target_ids
    full_ids = full_ids[:max_seq_len]
    labels = ([-100] * len(start_ids) + full_ids[len(start_ids) :])[: len(full_ids)]
    return full_ids, labels


def _bucket_seq_len(raw_len: int, max_seq_len: int | None = None) -> int:
    if max_seq_len is not None and max_seq_len <= 256:
        return min(raw_len, max_seq_len)
    size = 256
    while size < raw_len and (max_seq_len is None or size < max_seq_len):
        size *= 2
    return min(size, max_seq_len) if max_seq_len is not None else size


def _pack_sft_batch(buf_ids: list[list[int]], buf_labels: list[list[int]], pad_id: int, max_seq_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    raw_max = max(len(seq) for seq in buf_ids)
    max_len = _bucket_seq_len(raw_max, max_seq_len)
    xb = torch.full((len(buf_ids), max_len), pad_id, dtype=torch.long)
    yb = torch.full((len(buf_ids), max_len), -100, dtype=torch.long)
    for i, (seq_ids, seq_labels) in enumerate(zip(buf_ids, buf_labels)):
        n = min(len(seq_ids), max_len)
        xb[i, :n] = torch.tensor(seq_ids[:n], dtype=torch.long)
        yb[i, :n] = torch.tensor(seq_labels[:n], dtype=torch.long)
    return xb, yb


def _sft_batches(cfg: Config, tok, seed_offset: int = 0):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
    rng = random.Random(cfg.seed + seed_offset + 991)
    none_prob = float(getattr(cfg, "sft_none_fraction", 0.10))
    sft_seq_len = min(int(cfg.max_seq_len), int(getattr(cfg, "sft_max_seq_len", cfg.max_seq_len)))
    sort_pool_size = max(cfg.micro_batch_size, cfg.micro_batch_size * 16)
    pool: list[tuple[list[int], list[int]]] = []
    recent_math: list[tuple[str, str]] = []
    recent_chat: list[tuple[str, str]] = []
    for question, reasoning, final_body in _sft_example_stream(cfg, seed_offset=seed_offset):
        if isinstance(question, list):
            if len(question) >= 2 and question[0]["role"] == "user" and question[1]["role"] == "assistant":
                u0 = question[0]["content"].strip()
                _, a0 = _split_think_and_answer(question[1]["content"])
                if 2 <= len(u0) < 260 and 2 <= len(a0) < 400:
                    recent_chat.append((u0, a0))
                    if len(recent_chat) > 64:
                        recent_chat.pop(0)
            trimmed = list(question)
            if recent_math and trimmed and trimmed[0]["role"] == "user" and rng.random() < 0.30:
                mq, ma = rng.choice(recent_math)
                trimmed = [{"role": "user", "content": mq}, {"role": "assistant", "content": ma}] + trimmed
            elif len(recent_chat) >= 2 and trimmed and trimmed[0]["role"] == "user" and rng.random() < 0.15:
                cq, ca = rng.choice(recent_chat)
                if cq != trimmed[0]["content"].strip():
                    trimmed = [{"role": "user", "content": cq}, {"role": "assistant", "content": ca}] + trimmed
            ids, labels = [], []
            while trimmed:
                effort = _classify_messages_effort(trimmed, tok, cfg)
                if effort is not None:
                    sys_effort = _sample_adaptive_effort(rng) if effort == "none" else effort
                    ids, labels = format_sft_messages(trimmed, tok, sft_seq_len, effort=sys_effort)
                    if len(ids) < sft_seq_len:
                        break
                trimmed.pop()
                while trimmed and trimmed[-1]["role"] != "assistant":
                    trimmed.pop()
            if not trimmed or len(ids) < 2 or len(ids) >= sft_seq_len or not any(label != -100 for label in labels[1:]):
                continue
        else:
            if len(question) < 280 and final_body:
                recent_math.append((question, final_body))
                if len(recent_math) > 64:
                    recent_math.pop(0)
            if not reasoning:
                effort = "none"
                sys_effort = _sample_adaptive_effort(rng)
            elif rng.random() < none_prob:
                effort = "none"
                sys_effort = "none"
            else:
                r_len = len(tok(reasoning, add_special_tokens=False).input_ids)
                effort = _classify_effort(r_len, cfg)
                if effort is None:
                    continue
                sys_effort = effort
            reply = _build_effort_reply(reasoning, final_body, effort)
            if recent_chat and rng.random() < 0.15:
                cq, ca = rng.choice(recent_chat)
                stitched = [
                    {"role": "user", "content": cq},
                    {"role": "assistant", "content": ca},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": reply},
                ]
                ids, labels = format_sft_messages(stitched, tok, sft_seq_len, effort=sys_effort)
            else:
                ids, labels = format_sft_example(question, reply, tok, sft_seq_len, effort=sys_effort)
            if len(ids) < 2 or len(ids) >= sft_seq_len or not any(label != -100 for label in labels[1:]):
                continue
        pool.append((ids, labels))
        if len(pool) >= sort_pool_size:
            pool.sort(key=lambda pair: len(pair[0]))
            batches = [pool[i : i + cfg.micro_batch_size] for i in range(0, len(pool), cfg.micro_batch_size)]
            rng.shuffle(batches)
            for batch in batches:
                yield _pack_sft_batch([p[0] for p in batch], [p[1] for p in batch], pad_id, sft_seq_len)
            pool = []
    if pool:
        pool.sort(key=lambda pair: len(pair[0]))
        for i in range(0, len(pool), cfg.micro_batch_size):
            batch = pool[i : i + cfg.micro_batch_size]
            yield _pack_sft_batch([p[0] for p in batch], [p[1] for p in batch], pad_id, sft_seq_len)


@torch.no_grad()
def evaluate_sft(model: Model, cfg: Config, tok, device: torch.device) -> tuple[float, float]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        return float("nan"), float("nan")
    try:
        cache_dir = os.path.join(cfg.data_dir, "datasets")
        os.makedirs(cache_dir, exist_ok=True)
        ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
        ds = _sft_split_train_val(ds, 128, take_val=True)
    except Exception as exc:
        print(f"[sft] eval skipped: {type(exc).__name__}: {exc}")
        return float("nan"), float("nan")
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    max_batches = max(1, getattr(cfg, "sft_eval_steps", 8))
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    batches_done = 0
    buf_ids, buf_labels = [], []
    for ex in ds:
        q = (ex.get("question") or "").strip()
        split = _split_gsm8k(ex.get("answer") or "")
        if not q or split is None:
            continue
        r_len = len(tok(split[0], add_special_tokens=False).input_ids)
        effort = _classify_effort(r_len, cfg) or "medium"
        reply = _build_effort_reply(split[0], split[1], effort)
        ids, labels = format_sft_example(f"{q}\n\nPut your final answer inside \\boxed{{}}.", reply, tok, cfg.max_seq_len, effort=effort)
        if len(ids) < 2 or not any(label != -100 for label in labels[1:]):
            continue
        buf_ids.append(ids)
        buf_labels.append(labels)
        if len(buf_ids) == cfg.micro_batch_size:
            xb, yb = _pack_sft_batch(buf_ids, buf_labels, pad_id, cfg.max_seq_len)
            buf_ids, buf_labels = [], []
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if xb.shape[1] > 2048 or int(getattr(model.cfg, "vocab_size", 32064)) > 65535:
                    hidden = model(xb, return_hidden=True)
                    chunk_mean, corr_c, tok_c = _chunked_ce_and_acc(model, hidden[:, :-1, :], yb[:, 1:])
                    total_loss += float(chunk_mean.item()) * tok_c
                    total_correct += corr_c
                    total_tokens += tok_c
                else:
                    logits = model(xb)
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = yb[:, 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    mask = shift_labels != -100
                    total_loss += loss.item()
                    total_correct += int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
                    total_tokens += int(mask.sum().item())
            batches_done += 1
            if batches_done >= max_batches:
                break
    if was_training:
        model.train()
    if total_tokens == 0:
        return float("nan"), float("nan")
    return total_loss / total_tokens, total_correct / total_tokens


def save_sft_checkpoint(path: str, step: int, tokens_seen: int, model: Model, optimizer: torch.optim.Optimizer, cfg: Config, *, stage: str = "sft", complete: bool = False, metrics: dict | None = None) -> None:
    payload = build_payload(
        cfg, stage, step, model, complete=complete, metrics=metrics,
        tokens_seen=tokens_seen,
        optimizer=optimizer.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    save_payload(path, payload)


def train_sft(cfg: Config, tok, device: torch.device | None = None, checkpoint: str | None = None) -> Model:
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
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False) if (checkpoint and os.path.exists(checkpoint)) else None
    sft_overrides = {"use_mtp": False}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        for k in ("max_seq_len", "rope_theta", "rope_scaling_factor", "rope_original_max_len", "rope_yarn_beta_fast", "rope_yarn_beta_slow"):
            if hasattr(cfg, k) and ckpt["config"].get(k) is not None:
                sft_overrides[k] = ckpt["config"][k]
    sft_cfg = Config(**{**vars(cfg), **sft_overrides})
    raw_model = Model(sft_cfg).to(device)
    optimizer = build_adamw(raw_model, lr=cfg.sft_lr, weight_decay=0.0)
    start_step, tokens_seen = 0, 0
    if ckpt is not None:
        if isinstance(ckpt, dict) and "model" in ckpt:
            clean = {k: v for k, v in _strip_compile_prefix(ckpt["model"]).items() if not k.startswith("mtp.")}
            raw_model.load_state_dict(clean)
            if getattr(raw_model.cfg, "tie_embeddings", True):
                raw_model.lm_head.weight = raw_model.tok_emb.weight
            if ckpt.get("stage") == "sft" and "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = int(ckpt.get("step", 0))
                tokens_seen = int(ckpt.get("tokens_seen", 0))
                if "rng_torch" in ckpt:
                    torch.set_rng_state(ckpt["rng_torch"].cpu())
                if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
                    cuda_states = [s.cpu() for s in ckpt["rng_cuda"]]
                    if len(cuda_states) == torch.cuda.device_count():
                        torch.cuda.set_rng_state_all(cuda_states)
                    elif cuda_states:
                        torch.cuda.set_rng_state(cuda_states[0])
        else:
            load_model_checkpoint(checkpoint, raw_model, device)
    if is_ddp:
        torch.manual_seed(cfg.seed + rank)
    cfg = sft_cfg
    start_tokens = tokens_seen
    total_steps = max(1, cfg.sft_steps)
    grad_accum = max(1, cfg.grad_accum_steps // world) if is_ddp else cfg.grad_accum_steps
    warmup_steps = min(cfg.sft_warmup_steps, total_steps)
    min_ratio = cfg.sft_min_lr / cfg.sft_lr if cfg.sft_lr > 0 else 1.0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eval_interval = getattr(cfg, "sft_eval_interval", 50)
    save_interval = getattr(cfg, "sft_save_interval", 0)
    latest_path, best_path, _ = stage_paths(cfg, "sft")
    status = read_status(cfg, "sft") if is_main else {}
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    best_bench = best_metric if metric_name == "bench_acc" else None
    best_val_loss = best_metric if metric_name == "val_loss" else None
    if start_step >= total_steps:
        if is_main:
            save_status(cfg, "sft", complete=True, step=start_step, metric_name=metric_name or "val_loss", latest_metric=latest_metric, best_metric=best_metric)
        return raw_model
    loader = iter(_sft_batches(cfg, tok, seed_offset=start_step + rank * 100_003))
    use_compile = bool(getattr(cfg, "compile_model", True)) and device.type == "cuda"
    train_model = raw_model
    if use_compile:
        try:
            train_model = torch.compile(raw_model)
        except Exception as exc:
            if is_main:
                print(f"[sft] torch.compile skipped: {type(exc).__name__}: {exc}")
            train_model = raw_model
            use_compile = False
    use_chunked_sft = int(getattr(cfg, "vocab_size", 32064)) > 65535 or int(getattr(cfg, "sft_max_seq_len", cfg.max_seq_len)) > 4096
    use_chunked_ddp = is_ddp and use_chunked_sft
    if is_ddp and not use_chunked_ddp:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        train_model = DDP(train_model, **ddp_kwargs)
    use_flex = use_compile and _HAS_FLEX_ATTENTION
    flex_cache: dict[int, tuple | None] = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_model.train()
    start = time.time()

    def _run_sft_micro(m, xb_in: torch.Tensor, yb_in: torch.Tensor, b_masks, denom: float, sync_final: bool) -> tuple[float, int, int]:
        if use_chunked_sft:
            sync_ctx = m.no_sync() if (is_ddp and not use_chunked_ddp and not sync_final) else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    hidden = m(xb_in, block_masks=b_masks, return_hidden=True) if b_masks is not None else m(xb_in, return_hidden=True)
                    raw_loss, correct, n_toks = _chunked_ce_and_acc(raw_model, hidden[:, :-1, :], yb_in[:, 1:])
                    tok_sum = raw_loss * float(n_toks) if n_toks > 0 else raw_loss
                    loss = tok_sum / denom
                loss.backward()
            loss_val = float(tok_sum.item())
            del hidden, raw_loss, tok_sum, loss
            return loss_val, correct, n_toks
        chunk_size = xb_in.shape[0]
        if b_masks is None and cfg.sliding_window > 0 and xb_in.shape[1] > cfg.sliding_window and chunk_size > 4:
            chunk_size = 4
        if chunk_size >= xb_in.shape[0]:
            sync_ctx = m.no_sync() if (is_ddp and not sync_final) else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = m(xb_in, block_masks=b_masks) if b_masks is not None else m(xb_in)
                    shift_logits = logits[:, :-1, :]
                    shift_labels = yb_in[:, 1:]
                    tok_sum = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = tok_sum / denom
                loss.backward()
            with torch.no_grad():
                mask = shift_labels != -100
                loss_val = float(tok_sum.item())
                correct = int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
                n_toks = int(mask.sum().item())
            del logits, shift_logits, shift_labels, tok_sum, loss
            return loss_val, correct, n_toks
        sum_loss = 0.0
        total_correct = 0
        total_valid = 0
        for c0 in range(0, xb_in.shape[0], chunk_size):
            cx = xb_in[c0 : c0 + chunk_size]
            cy = yb_in[c0 : c0 + chunk_size]
            is_last_chunk = (c0 + chunk_size) >= xb_in.shape[0]
            sync_ctx = m.no_sync() if (is_ddp and not (sync_final and is_last_chunk)) else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = m(cx)
                    shift_logits = logits[:, :-1, :]
                    shift_labels = cy[:, 1:]
                    chunk_sum = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = chunk_sum / denom
                loss.backward()
            with torch.no_grad():
                mask = shift_labels != -100
                sum_loss += float(chunk_sum.item())
                total_correct += int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
                total_valid += int(mask.sum().item())
            del logits, shift_logits, shift_labels, chunk_sum, loss
        return sum_loss, total_correct, total_valid

    for step in range(start_step + 1, total_steps + 1):
        mult = _lr_multiplier(step, total_steps, warmup_steps, min_ratio, 0.0)
        for group in optimizer.param_groups:
            group["lr"] = cfg.sft_lr * mult
        optimizer.zero_grad(set_to_none=True)
        micro_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(grad_accum):
            try:
                xb_cpu, yb_cpu = next(loader)
            except StopIteration:
                loader = iter(_sft_batches(cfg, tok, seed_offset=step + rank * 100_003))
                try:
                    xb_cpu, yb_cpu = next(loader)
                except StopIteration:
                    break
            micro_batches.append((xb_cpu, yb_cpu))
        if not micro_batches:
            break
        local_valid = sum(int((yb_cpu[:, 1:] != -100).sum().item()) for _, yb_cpu in micro_batches)
        if is_ddp:
            tok_cnt = torch.tensor([float(local_valid)], device=device, dtype=torch.float64)
            dist.all_reduce(tok_cnt, op=dist.ReduceOp.SUM)
            global_valid = max(1.0, float(tok_cnt[0].item()))
        else:
            global_valid = max(1.0, float(local_valid))
        denom = max(1e-8, global_valid / float(world))
        step_loss_sum = 0.0
        step_correct = 0
        step_tokens = 0
        micro_total = len(micro_batches)
        while True:
            step_loss_sum = 0.0
            step_correct = 0
            step_tokens = 0
            fell_back = False
            for micro_idx, (xb_cpu, yb_cpu) in enumerate(micro_batches):
                xb = xb_cpu.to(device, non_blocking=True)
                yb = yb_cpu.to(device, non_blocking=True)
                block_masks = None
                if use_flex:
                    seq_len = int(xb.shape[1])
                    if seq_len not in flex_cache:
                        try:
                            flex_cache[seq_len] = build_flex_masks(xb, cfg)
                        except Exception as exc:
                            if is_main:
                                print(f"[sft] flex_attention disabled: {type(exc).__name__}: {exc}")
                            use_flex = False
                            flex_cache.clear()
                    if use_flex:
                        block_masks = flex_cache.get(seq_len)
                sync_final = (not is_ddp) or (micro_idx == micro_total - 1)
                try:
                    m_loss, m_correct, m_tokens = _run_sft_micro(train_model, xb, yb, block_masks, denom, sync_final)
                except Exception as exc:
                    if use_compile:
                        if is_main:
                            print(f"[sft] compiled step failed ({type(exc).__name__}: {exc}), falling back to eager")
                        use_compile = False
                        use_flex = False
                        flex_cache.clear()
                        train_model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if (is_ddp and not use_chunked_ddp) else raw_model
                        optimizer.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        fell_back = True
                        break
                    raise
                step_loss_sum += m_loss
                step_correct += m_correct
                step_tokens += m_tokens
            if not fell_back:
                break
        if use_chunked_ddp:
            for p in raw_model.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        optimizer.step()
        if is_ddp:
            stats = torch.tensor([step_loss_sum, float(step_correct), float(step_tokens)], device=device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            g_loss_sum, g_correct, g_tokens = float(stats[0].item()), int(stats[1].item()), int(stats[2].item())
        else:
            g_loss_sum, g_correct, g_tokens = step_loss_sum, step_correct, step_tokens
        tokens_seen += g_tokens
        avg_loss = g_loss_sum / max(1, g_tokens)
        avg_acc = g_correct / max(1, g_tokens)
        if is_main and (step == 1 or step % cfg.log_interval == 0 or step == total_steps):
            elapsed = max(time.time() - start, 1e-9)
            print(
                f"sft step {step}/{total_steps} | tokens {tokens_seen} | "
                f"loss {avg_loss:.4f} | acc {avg_acc:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {(tokens_seen - start_tokens) / elapsed:.0f} tok/s"
            )
        step_metrics = {}
        need_eval = eval_interval > 0 and (step % eval_interval == 0 or step == total_steps)
        bench_interval = int(getattr(cfg, "sft_bench_interval", 0))
        need_bench = bench_interval > 0 and step >= bench_interval and (step % bench_interval == 0 or step == total_steps)
        need_save = (save_interval > 0 and step % save_interval == 0 and step != total_steps) or step == total_steps
        if is_main and need_eval:
            val_loss, val_acc = evaluate_sft(raw_model, cfg, tok, device)
            if math.isfinite(val_loss):
                ppl = math.exp(min(val_loss, 20.0))
                print(f"[sft eval step {step}] val_loss {val_loss:.4f} | ppl {ppl:.2f} | val_acc {val_acc:.4f}")
                step_metrics = {"val_loss": val_loss, "val_acc": val_acc, "train_loss": avg_loss}
                if best_bench is None:
                    metric_name = "val_loss"
                    latest_metric = val_loss
                    if best_val_loss is None or val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_metric = val_loss
                        save_sft_checkpoint(best_path, step, tokens_seen, raw_model, optimizer, cfg, complete=False, metrics=step_metrics)
        if is_main and need_bench:
            try:
                from grpo import evaluate_grpo
                b_acc, b_scores = evaluate_grpo(raw_model, cfg, tok, device)
                if math.isfinite(b_acc):
                    parts = [f"val_acc {b_acc:.4f}"] + [f"{k} {v:.4f}" for k, v in sorted(b_scores.items())]
                    print(f"[sft bench step {step}] " + " | ".join(parts))
                    step_metrics["bench_acc"] = b_acc
                    step_metrics.update(b_scores)
                    metric_name = "bench_acc"
                    latest_metric = b_acc
                    if best_bench is None or b_acc >= best_bench:
                        best_bench = b_acc
                        best_metric = b_acc
                        save_sft_checkpoint(best_path, step, tokens_seen, raw_model, optimizer, cfg, complete=False, metrics=step_metrics)
            except Exception as exc:
                print(f"[sft bench step {step}] skipped: {type(exc).__name__}: {exc}")
        if is_main and save_interval > 0 and step % save_interval == 0 and step != total_steps:
            metrics = step_metrics or {"train_loss": avg_loss, "train_acc": avg_acc}
            save_sft_checkpoint(latest_path, step, tokens_seen, raw_model, optimizer, cfg, complete=False, metrics=metrics)
            save_status(cfg, "sft", complete=False, step=step, metric_name=metric_name or "train_loss", latest_metric=latest_metric if latest_metric is not None else avg_loss, best_metric=best_metric)
        if is_main and step == total_steps:
            if best_metric is None:
                metric_name = "train_loss"
                latest_metric = avg_loss
                best_metric = avg_loss
                save_sft_checkpoint(best_path, step, tokens_seen, raw_model, optimizer, cfg, complete=False, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
            elif latest_metric is None:
                latest_metric = avg_loss
            metrics = step_metrics or {"train_loss": avg_loss, "train_acc": avg_acc}
            save_sft_checkpoint(latest_path, step, tokens_seen, raw_model, optimizer, cfg, complete=True, metrics=metrics)
            save_status(cfg, "sft", complete=True, step=step, metric_name=metric_name or "train_loss", latest_metric=latest_metric, best_metric=best_metric)
        if is_ddp and (need_eval or need_bench or need_save):
            dist.barrier()
    return raw_model


if __name__ == "__main__":
    import sys
    from tokenizer import load_tokenizer
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_sft, _, _ = stage_paths(cfg, "sft")
        lc_handoff = stage_handoff_path(cfg, "longctx")
        pt_handoff = stage_handoff_path(cfg, "pretrain")
        handoff = lc_handoff if (getattr(cfg, "longctx_enabled", True) and os.path.exists(lc_handoff)) else pt_handoff
        checkpoint = latest_sft if os.path.exists(latest_sft) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_sft(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
    if dist.is_initialized():
        dist.destroy_process_group()
