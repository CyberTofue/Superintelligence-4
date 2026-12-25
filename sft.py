import math
import os
import random
import re
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from data import Source, _as_text, stream_source
from model import Model, _HAS_FLEX_ATTENTION, build_flex_masks
from train import _lr_multiplier, _strip_compile_prefix, build_adamw, load_model_checkpoint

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
_GREETING_LEAK_PHRASES = (
    "okay, the user just said",
    "acknowledge their greeting",
    "how can i assist you today",
    "keep it friendly and open-ended",
    "keep the tone positive and welcoming",
)


def _has_greeting_leak(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _GREETING_LEAK_PHRASES)


def effort_system_prompt(effort: str) -> str:
    return f"Reasoning effort: {effort}"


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


def _gsm8k_sft_stream(cfg: Config, seed_offset: int = 0):
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    base_ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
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
        load_dataset("EleutherAI/hendrycks_math", name=name, split="train", cache_dir=cache_dir)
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
        load_dataset("allenai/ai2_arc", name=name, split="train", cache_dir=cache_dir)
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
                    yield msgs, "", ""
                continue
            prompt = _as_text(raw_in)
            if not prompt:
                continue
            reasoning, answer = _split_think_and_answer(output)
            if not answer:
                continue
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
            if any(m["role"] == "assistant" and _has_greeting_leak(m["content"]) for m in msgs):
                continue
            yielded = True
            yield msgs, "", ""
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
        ("what is your name", "I'm Superintelligence 4, a 1.02B-parameter reasoning language model."),
        ("What is your name?", "I am Superintelligence 4, a reasoning language model."),
        ("who are you", "I'm Superintelligence 4, a 1.02B-parameter reasoning assistant built for math, science, code, and everyday chat."),
        ("what model are you", "I'm Superintelligence 4 (1.02B parameters)."),
    ]
    while True:
        kind = rng.choices(["greet", "identity", "power_chain", "percent", "rate", "linear"], weights=[0.14, 0.14, 0.24, 0.18, 0.15, 0.15], k=1)[0]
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
            if rng.random() < 0.5:
                yield [{"role": "user", "content": q1}, {"role": "assistant", "content": f"<think>\n{r1}\n</think>\n\n{val}"}], "", ""
            else:
                yield [{"role": "user", "content": q1}, {"role": "assistant", "content": str(val)}, {"role": "user", "content": q2}, {"role": "assistant", "content": f"<think>\n{r2}\n</think>\n\n{val + add_v}"}], "", ""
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
        ("smoltalk2_mt_if_think", 0.10, lambda: _smoltalk_sft_stream(_SFT_SMOLTALK2_MT_IF_THINK_SOURCE, cfg, seed_offset + 149)),
        ("procedural_chat_math", 0.10, lambda: _procedural_chat_sft_stream(cfg, seed_offset + 181)),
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


def _sft_example_stream(cfg: Config, seed_offset: int = 0):
    sources = [
        ("openmath2", getattr(cfg, "sft_openmath2_weight", 0.18), lambda: _openmath2_sft_stream(cfg, seed_offset)),
        ("metamath", getattr(cfg, "sft_metamath_weight", 0.10), lambda: _metamath_sft_stream(cfg, seed_offset)),
        ("gsm8k", getattr(cfg, "sft_gsm8k_weight", 0.08), lambda: _gsm8k_sft_stream(cfg, seed_offset)),
        ("math", getattr(cfg, "sft_math_weight", 0.12), lambda: _math_sft_stream(cfg, seed_offset)),
        ("openmath", getattr(cfg, "sft_openmath_weight", 0.16), lambda: _openmath_sft_stream(cfg, seed_offset)),
        ("opencode", getattr(cfg, "sft_opencode_weight", 0.12), lambda: _opencode_sft_stream(cfg, seed_offset)),
        ("science", getattr(cfg, "sft_science_weight", 0.06), lambda: _science_sft_stream(cfg, seed_offset)),
        ("sciq", getattr(cfg, "sft_sciq_weight", 0.03), lambda: _sciq_sft_stream(cfg, seed_offset)),
        ("arc", getattr(cfg, "sft_arc_weight", 0.01), lambda: _arc_sft_stream(cfg, seed_offset)),
        ("chat", getattr(cfg, "sft_chat_weight", 0.14), lambda: _chat_sft_stream(cfg, seed_offset)),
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
    conv: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
    for idx, msg in enumerate(body[: last_asst + 1]):
        role = msg["role"]
        content = msg["content"].strip()
        if role == "assistant":
            reasoning, answer = _split_think_and_answer(content)
            if idx < last_asst:
                content = answer
            else:
                content = _build_effort_reply(reasoning, answer, effort if reasoning else "none")
        conv.append({"role": role, "content": content})
    start_text = tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    start_ids = tok(start_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if len(start_ids) >= len(full_ids) or full_ids[: len(start_ids)] != start_ids:
        target_ids = tok(conv[-1]["content"] + "<|end|>", add_special_tokens=False).input_ids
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
    sort_pool_size = max(cfg.micro_batch_size, cfg.micro_batch_size * 16)
    pool: list[tuple[list[int], list[int]]] = []
    for question, reasoning, final_body in _sft_example_stream(cfg, seed_offset=seed_offset):
        if isinstance(question, list):
            trimmed = list(question)
            ids, labels = [], []
            while trimmed:
                effort = _classify_messages_effort(trimmed, tok, cfg)
                if effort is not None:
                    if effort == "none":
                        effort = rng.choices(["none", "low", "medium"], weights=[0.50, 0.25, 0.25], k=1)[0]
                    ids, labels = format_sft_messages(trimmed, tok, cfg.max_seq_len, effort=effort)
                    if len(ids) < cfg.max_seq_len:
                        break
                trimmed.pop()
                while trimmed and trimmed[-1]["role"] != "assistant":
                    trimmed.pop()
            if not trimmed or len(ids) < 2 or len(ids) >= cfg.max_seq_len or not any(label != -100 for label in labels[1:]):
                continue
        else:
            if not reasoning or rng.random() < none_prob:
                effort = "none"
            else:
                r_len = len(tok(reasoning, add_special_tokens=False).input_ids)
                effort = _classify_effort(r_len, cfg)
                if effort is None:
                    continue
            reply = _build_effort_reply(reasoning, final_body, effort)
            ids, labels = format_sft_example(question, reply, tok, cfg.max_seq_len, effort=effort)
            if len(ids) < 2 or len(ids) >= cfg.max_seq_len or not any(label != -100 for label in labels[1:]):
                continue
        pool.append((ids, labels))
        if len(pool) >= sort_pool_size:
            pool.sort(key=lambda pair: len(pair[0]))
            batches = [pool[i : i + cfg.micro_batch_size] for i in range(0, len(pool), cfg.micro_batch_size)]
            rng.shuffle(batches)
            for batch in batches:
                yield _pack_sft_batch([p[0] for p in batch], [p[1] for p in batch], pad_id, cfg.max_seq_len)
            pool = []
    if pool:
        pool.sort(key=lambda pair: len(pair[0]))
        for i in range(0, len(pool), cfg.micro_batch_size):
            batch = pool[i : i + cfg.micro_batch_size]
            yield _pack_sft_batch([p[0] for p in batch], [p[1] for p in batch], pad_id, cfg.max_seq_len)


@torch.no_grad()
def evaluate_sft(model: Model, cfg: Config, tok, device: torch.device) -> tuple[float, float]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        return float("nan"), float("nan")
    try:
        cache_dir = os.path.join(cfg.data_dir, "datasets")
        os.makedirs(cache_dir, exist_ok=True)
        ds = load_dataset("openai/gsm8k", name="main", split="test", cache_dir=cache_dir)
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
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    sft_cfg = Config(**{**vars(cfg), "use_mtp": False})
    model = Model(sft_cfg).to(device)
    optimizer = build_adamw(model, lr=cfg.sft_lr, weight_decay=0.0)
    start_step, tokens_seen = 0, 0
    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            clean = {k: v for k, v in _strip_compile_prefix(ckpt["model"]).items() if not k.startswith("mtp.")}
            model.load_state_dict(clean)
            if getattr(model.cfg, "tie_embeddings", True):
                model.lm_head.weight = model.tok_emb.weight
            if ckpt.get("stage") == "sft" and "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = int(ckpt.get("step", 0))
                tokens_seen = int(ckpt.get("tokens_seen", 0))
                if "rng_torch" in ckpt:
                    torch.set_rng_state(ckpt["rng_torch"].cpu())
                if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
        else:
            load_model_checkpoint(checkpoint, model, device)
    start_tokens = tokens_seen
    total_steps = max(1, cfg.sft_steps)
    warmup_steps = min(cfg.sft_warmup_steps, total_steps)
    min_ratio = cfg.sft_min_lr / cfg.sft_lr if cfg.sft_lr > 0 else 1.0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eval_interval = getattr(cfg, "sft_eval_interval", 50)
    save_interval = getattr(cfg, "sft_save_interval", 0)
    latest_path, best_path, _ = stage_paths(cfg, "sft")
    status = read_status(cfg, "sft")
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")
    best_bench = best_metric if metric_name == "bench_acc" else None
    best_val_loss = best_metric if metric_name == "val_loss" else None
    if start_step >= total_steps:
        save_status(cfg, "sft", complete=True, step=start_step, metric_name=metric_name or "val_loss", latest_metric=latest_metric, best_metric=best_metric)
        return model
    loader = iter(_sft_batches(cfg, tok, seed_offset=start_step))
    use_compile = bool(getattr(cfg, "compile_model", True)) and device.type == "cuda"
    use_flex = use_compile and _HAS_FLEX_ATTENTION
    train_model = torch.compile(model) if use_compile else model
    flex_cache: dict[int, tuple | None] = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_model.train()
    start = time.time()

    def _run_sft_micro(m, xb_in: torch.Tensor, yb_in: torch.Tensor, b_masks, accum_steps: int) -> tuple[float, int, int]:
        chunk_size = xb_in.shape[0]
        if b_masks is None and cfg.sliding_window > 0 and xb_in.shape[1] > cfg.sliding_window and chunk_size > 4:
            chunk_size = 4
        if chunk_size >= xb_in.shape[0]:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = m(xb_in, block_masks=b_masks) if b_masks is not None else m(xb_in)
                shift_logits = logits[:, :-1, :]
                shift_labels = yb_in[:, 1:]
                raw_loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
                loss = raw_loss / accum_steps
            loss.backward()
            with torch.no_grad():
                mask = shift_labels != -100
                loss_val = raw_loss.item()
                correct = int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
                n_toks = int(mask.sum().item())
            del logits, shift_logits, shift_labels, raw_loss, loss
            return loss_val, correct, n_toks
        total_valid = int((yb_in[:, 1:] != -100).sum().item())
        if total_valid == 0:
            return 0.0, 0, 0
        sum_loss = 0.0
        total_correct = 0
        for c0 in range(0, xb_in.shape[0], chunk_size):
            cx = xb_in[c0 : c0 + chunk_size]
            cy = yb_in[c0 : c0 + chunk_size]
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
                loss = chunk_sum / (total_valid * accum_steps)
            loss.backward()
            with torch.no_grad():
                mask = shift_labels != -100
                sum_loss += chunk_sum.item()
                total_correct += int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
            del logits, shift_logits, shift_labels, chunk_sum, loss
        return sum_loss / total_valid, total_correct, total_valid

    for step in range(start_step + 1, total_steps + 1):
        mult = _lr_multiplier(step, total_steps, warmup_steps, min_ratio, 0.0)
        for group in optimizer.param_groups:
            group["lr"] = cfg.sft_lr * mult
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_correct = 0
        step_tokens = 0
        micro_done = 0
        for _ in range(cfg.grad_accum_steps):
            try:
                xb, yb = next(loader)
            except StopIteration:
                loader = iter(_sft_batches(cfg, tok, seed_offset=step))
                try:
                    xb, yb = next(loader)
                except StopIteration:
                    break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            block_masks = None
            if use_flex:
                seq_len = int(xb.shape[1])
                if seq_len not in flex_cache:
                    try:
                        flex_cache[seq_len] = build_flex_masks(xb, cfg)
                    except Exception as exc:
                        print(f"[sft] flex_attention disabled: {type(exc).__name__}: {exc}")
                        use_flex = False
                        flex_cache.clear()
                if use_flex:
                    block_masks = flex_cache.get(seq_len)
            try:
                m_loss, m_correct, m_tokens = _run_sft_micro(train_model, xb, yb, block_masks, cfg.grad_accum_steps)
            except Exception as exc:
                if use_compile:
                    print(f"[sft] compiled step failed ({type(exc).__name__}: {exc}), falling back to eager")
                    use_compile = False
                    use_flex = False
                    flex_cache.clear()
                    train_model = model
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    m_loss, m_correct, m_tokens = _run_sft_micro(train_model, xb, yb, None, cfg.grad_accum_steps)
                else:
                    raise
            step_loss += m_loss
            step_correct += m_correct
            step_tokens += m_tokens
            micro_done += 1
        if micro_done == 0:
            break
        if micro_done < cfg.grad_accum_steps:
            scale = cfg.grad_accum_steps / micro_done
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        tokens_seen += step_tokens
        avg_loss = step_loss / micro_done
        avg_acc = step_correct / max(1, step_tokens)
        if step == 1 or step % cfg.log_interval == 0 or step == total_steps:
            elapsed = max(time.time() - start, 1e-9)
            print(
                f"sft step {step}/{total_steps} | tokens {tokens_seen} | "
                f"loss {avg_loss:.4f} | acc {avg_acc:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {(tokens_seen - start_tokens) / elapsed:.0f} tok/s"
            )
        step_metrics = {}
        if eval_interval > 0 and (step % eval_interval == 0 or step == total_steps):
            val_loss, val_acc = evaluate_sft(model, cfg, tok, device)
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
                        save_sft_checkpoint(best_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics=step_metrics)
        bench_interval = int(getattr(cfg, "sft_bench_interval", 0))
        if bench_interval > 0 and step >= bench_interval and (step % bench_interval == 0 or step == total_steps):
            try:
                from grpo import evaluate_grpo
                b_acc, b_scores = evaluate_grpo(model, cfg, tok, device)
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
                        save_sft_checkpoint(best_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics=step_metrics)
            except Exception as exc:
                print(f"[sft bench step {step}] skipped: {type(exc).__name__}: {exc}")
        if save_interval > 0 and step % save_interval == 0 and step != total_steps:
            metrics = step_metrics or {"train_loss": avg_loss, "train_acc": avg_acc}
            save_sft_checkpoint(latest_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics=metrics)
            save_status(cfg, "sft", complete=False, step=step, metric_name=metric_name or "train_loss", latest_metric=latest_metric if latest_metric is not None else avg_loss, best_metric=best_metric)
        if step == total_steps:
            if best_metric is None:
                metric_name = "train_loss"
                latest_metric = avg_loss
                best_metric = avg_loss
                save_sft_checkpoint(best_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
            elif latest_metric is None:
                latest_metric = avg_loss
            metrics = step_metrics or {"train_loss": avg_loss, "train_acc": avg_acc}
            save_sft_checkpoint(latest_path, step, tokens_seen, model, optimizer, cfg, complete=True, metrics=metrics)
            save_status(cfg, "sft", complete=True, step=step, metric_name=metric_name or "train_loss", latest_metric=latest_metric, best_metric=best_metric)
    return model


if __name__ == "__main__":
    import sys
    from tokenizer import load_tokenizer
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_sft, _, _ = stage_paths(cfg, "sft")
        handoff = stage_handoff_path(cfg, "pretrain")
        checkpoint = latest_sft if os.path.exists(latest_sft) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_sft(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
