from __future__ import annotations
import gzip
import itertools
import json
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator
import fsspec
import numpy as np
import torch
from datasets import load_dataset, load_dataset_builder
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub.errors import (
    BadRequestError,
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)


@dataclass(frozen=True)
class Source:
    name: str
    path: str
    config: str | None
    split: str
    text_keys: tuple[str, ...]
    gated: bool = False
    builder: str | None = None
    columns: tuple[str, ...] | None = None
    exclude_files: tuple[str, ...] = ()


SOURCES: dict[str, Source] = {
    "fineweb_edu": Source("fineweb_edu", "HuggingFaceFW/fineweb-edu", "default", "train", ("text",)),
    "stackv2_edu": Source("stackv2_edu", "common-pile/stackv2_edu_filtered", None, "train", ("text",)),
    "openwebmath": Source("openwebmath", "open-web-math/open-web-math", None, "train", ("text",)),
    "code_reasoning": Source("code_reasoning", "nvidia/OpenCodeReasoning", "split_0", "split_0", ("input", "output")),
    "arxiv": Source("arxiv", "hf://datasets/common-pile/arxiv_papers_filtered/arxiv-papers-*.json.gz", None, "train", ("text",), builder="json"),
    "wiki": Source("wiki", "allenai/dolmino-mix-1124", "wiki", "train", ("text",)),
    "stackexchange": Source("stackexchange", "allenai/dolmino-mix-1124", "stackexchange", "train", ("text",)),
    "pes2o": Source("pes2o", "allenai/dolmino-mix-1124", "pes2o", "train", ("text",)),
    "algebraic": Source(
        "algebraic",
        "typeof/algebraic-stack",
        None,
        "train",
        ("text",),
        columns=("text",),
        exclude_files=(
            "github-MATLAB-train-0001.parquet",
            "github-MATLAB-train-0002.parquet",
            "github-MATLAB-train-0003.parquet",
            "github-coq-train-0001.parquet",
            "github-coq-train-0002.parquet",
        ),
    ),
    "finemath": Source("finemath", "HuggingFaceTB/finemath", "finemath-3plus", "train", ("text",)),
    "natural_reasoning": Source("natural_reasoning", "facebook/natural_reasoning", None, "train", ("question", "reference_answer", "responses")),
    "cosmopedia": Source("cosmopedia", "HuggingFaceTB/cosmopedia", "web_samples_v2", "train", ("text",)),
    "nemotron_math": Source("nemotron_math", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "math", ("input", "output")),
    "nemotron_code": Source("nemotron_code", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "code", ("input", "output")),
    "nemotron_science": Source("nemotron_science", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "science", ("input", "output")),
}

EVAL_SOURCE = Source("wikitext_val", "Salesforce/wikitext", "wikitext-103-raw-v1", "validation", ("text",))

PHASE_1: dict[str, float] = {
    "fineweb_edu": 0.50,
    "cosmopedia": 0.10,
    "stackv2_edu": 0.10,
    "finemath": 0.08,
    "openwebmath": 0.05,
    "wiki": 0.04,
    "stackexchange": 0.04,
    "pes2o": 0.03,
    "arxiv": 0.02,
    "algebraic": 0.02,
    "code_reasoning": 0.02,
}

PHASE_2: dict[str, float] = {
    "fineweb_edu": 0.30,
    "finemath": 0.18,
    "openwebmath": 0.08,
    "cosmopedia": 0.07,
    "stackv2_edu": 0.06,
    "natural_reasoning": 0.07,
    "nemotron_math": 0.07,
    "nemotron_code": 0.05,
    "code_reasoning": 0.04,
    "nemotron_science": 0.03,
    "pes2o": 0.015,
    "stackexchange": 0.015,
    "algebraic": 0.01,
    "arxiv": 0.005,
    "wiki": 0.005,
}

LONGCTX_MIX: dict[str, float] = {
    "fineweb_edu": 0.24,
    "arxiv": 0.16,
    "pes2o": 0.14,
    "stackv2_edu": 0.14,
    "cosmopedia": 0.08,
    "algebraic": 0.06,
    "finemath": 0.06,
    "openwebmath": 0.04,
    "stackexchange": 0.04,
    "wiki": 0.04,
}


def _as_text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _as_text(item)))
    if isinstance(value, dict):
        for key in ("content", "response", "text", "value", "answer", "question"):
            if key in value:
                text = _as_text(value[key])
                if text:
                    return text
        return "\n".join(part for item in value.values() if (part := _as_text(item)))
    return ""


def _extract(example: dict, keys: tuple[str, ...]) -> str:
    parts = []
    for key in keys:
        text = _as_text(example.get(key))
        if text:
            parts.append(text)
    if not parts:
        parts = [text for value in example.values() if len(text := _as_text(value)) > 64]
    return "\n".join(parts)[:500_000]


_RESOLVED_FILES: dict[tuple[str, str], tuple[list[str], str]] = {}


def _source_files(source: Source, data_dir: str) -> tuple[list[str], str]:
    meta_dir = os.path.join(data_dir, "metadata")
    key = (source.name, os.path.abspath(meta_dir))
    if key in _RESOLVED_FILES:
        return _RESOLVED_FILES[key]
    os.makedirs(meta_dir, exist_ok=True)
    manifest_path = os.path.join(meta_dir, f"{source.name}.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                isinstance(cached, dict)
                and cached.get("path") == source.path
                and cached.get("config") == source.config
                and cached.get("split") == source.split
                and cached.get("files")
                and cached.get("builder")
                and not any(ex in p for p in cached["files"] for ex in source.exclude_files)
            ):
                result = (list(cached["files"]), str(cached["builder"]))
                _RESOLVED_FILES[key] = result
                return result
        except Exception:
            pass
    if source.builder:
        builder = load_dataset_builder(source.builder, data_files={source.split: source.path}, cache_dir=meta_dir)
    else:
        builder = load_dataset_builder(source.path, name=source.config, cache_dir=meta_dir)
    files = builder.config.data_files
    if isinstance(files, dict):
        files = files.get(source.split)
    files = list(files or [])
    if source.exclude_files:
        files = [f for f in files if not any(ex in f for ex in source.exclude_files)]
    if not files:
        raise ValueError(f"no data files found for {source.name}")
    detected_builder = source.builder or getattr(builder, "name", None)
    if detected_builder not in ("parquet", "json", "arrow", "csv", "text"):
        detected_builder = "parquet" if files[0].split("?")[0].endswith(".parquet") else "json"
    tmp_path = f"{manifest_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "path": source.path,
                "config": source.config,
                "split": source.split,
                "builder": detected_builder,
                "files": files,
            },
            f,
        )
    os.replace(tmp_path, manifest_path)
    _RESOLVED_FILES[key] = (files, detected_builder)
    return files, detected_builder


def _shuffle_stream(ds, *, seed: int, buffer_size: int):
    try:
        return ds.shuffle(seed=seed, buffer_size=buffer_size, max_buffer_input_shards=1)
    except TypeError:
        return ds.shuffle(seed=seed, buffer_size=buffer_size)


def _stream_jsonl_gz(files: list[str], *, seed: int = 0, buffer_size: int = 256) -> Iterator[dict]:
    rng = random.Random(seed)
    order = list(files)
    rng.shuffle(order)
    buf: list[dict] = []
    for path in order:
        try:
            with fsspec.open(path, "rb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="rb") as gz:
                    for line in gz:
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        if len(buf) < buffer_size:
                            buf.append(obj)
                        else:
                            idx = rng.randrange(buffer_size)
                            yield buf[idx]
                            buf[idx] = obj
        except Exception:
            continue
    rng.shuffle(buf)
    yield from buf


def stream_source(source: Source, *, seed: int = 0, buffer_size: int = 1000, data_dir: str = "data") -> Iterator[dict]:
    files, builder = _source_files(source, data_dir)
    if builder == "json" and files and all(f.split("?")[0].endswith(".json.gz") for f in files):
        yield from _stream_jsonl_gz(files, seed=seed, buffer_size=min(buffer_size, 256))
        return
    rank_tag = os.environ.get("RANK", "")
    cache_dir = os.path.join(data_dir, f"cache_r{rank_tag}" if rank_tag else "cache")
    os.makedirs(cache_dir, exist_ok=True)
    wrapped = [
        "blockcache://::" + path if path.startswith(("hf://", "http://", "https://")) else path
        for path in files
    ]
    options = {"blockcache": {"cache_storage": cache_dir, "expiry_time": 0, "check_files": False}}
    kwargs = {"columns": list(source.columns)} if source.columns else {}
    ds = load_dataset(
        builder,
        data_files={source.split: wrapped},
        split=source.split,
        streaming=True,
        storage_options=options,
        cache_dir=os.path.join(data_dir, "metadata"),
        **kwargs,
    )
    ds = _shuffle_stream(ds, seed=seed, buffer_size=buffer_size)
    yield from ds


def _stream(source: Source, *, seed: int = 0, buffer_size: int = 1000, data_dir: str = "data") -> Iterator[str]:
    for example in stream_source(source, seed=seed, buffer_size=buffer_size, data_dir=data_dir):
        text = _extract(example, source.text_keys)
        if text:
            yield text


dropped_sources: dict[str, str] = {}

_PERMANENT_ERRORS = (
    GatedRepoError,
    RepositoryNotFoundError,
    EntryNotFoundError,
    RevisionNotFoundError,
    BadRequestError,
    DatasetNotFoundError,
)
_PERMANENT_RUNTIME_MARKERS = (
    "dataset scripts are no longer supported",
    "trust_remote_code",
    "config name is missing",
    "bad split",
    "unknown config",
)


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, _PERMANENT_ERRORS):
        return False
    if isinstance(exc, HfHubHTTPError):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        return status is None or status in (408, 425, 429) or status >= 500
    if isinstance(exc, (ValueError, TypeError, NotImplementedError)):
        return False
    if isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in _PERMANENT_RUNTIME_MARKERS):
        return False
    return True


def _weighted(
    weights: dict[str, float],
    *,
    seed: int,
    stream_fn: Callable[[str], Iterator[str]] | None = None,
    data_dir: str = "data",
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[tuple[str, str]]:
    if stream_fn is None:
        stream_fn = lambda n: _stream(SOURCES[n], seed=seed, data_dir=data_dir)
    rng = random.Random(seed)
    iterators: dict[str, Iterator[str] | None] = {name: None for name in weights}
    failures = {name: 0 for name in weights}
    yielded = {name: 0 for name in weights}
    replay = {name: 0 for name in weights}
    alive = set(weights)
    while alive:
        live = sorted(alive)
        name = rng.choices(live, weights=[weights[n] for n in live], k=1)[0]
        try:
            if iterators[name] is None:
                iterators[name] = iter(stream_fn(name))
            while replay[name]:
                replay[name] -= 1
                next(iterators[name])
            doc = next(iterators[name])
            failures[name] = 0
        except StopIteration:
            alive.discard(name)
        except Exception as exc:
            transient = _is_transient(exc)
            if transient and failures[name] < max_retries:
                failures[name] += 1
                delay = min(base_delay * 2 ** (failures[name] - 1), max_delay)
                print(f"[data] retry {failures[name]}/{max_retries} for {name} in {delay:.1f}s: {type(exc).__name__}: {exc}")
                sleep_fn(delay)
                iterators[name] = None
                replay[name] = yielded[name]
                continue
            reason = "transient, retries exhausted" if transient else "permanent"
            dropped_sources[name] = f"{reason}: {type(exc).__name__}: {exc}"
            print(f"[data] source dropped: {name} ({reason}): {type(exc).__name__}: {exc}")
            alive.discard(name)
        else:
            yielded[name] += 1
            yield name, doc


def _pack(documents: Iterable[tuple[str, str]], tokenizer, seq_len: int, token_budget: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    if token_budget <= 0:
        return
    buffer: list[int] = []
    produced = 0
    eos = tokenizer.eos_token_id
    for _, text in documents:
        buffer.extend(tokenizer(text, add_special_tokens=False).input_ids)
        if eos is not None:
            buffer.append(eos)
        offset = 0
        limit = len(buffer)
        while limit - offset >= seq_len + 1:
            x = buffer[offset : offset + seq_len]
            y = buffer[offset + 1 : offset + seq_len + 1]
            yield (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long))
            produced += seq_len
            offset += seq_len
            if produced >= token_budget:
                return
        if offset:
            buffer = buffer[offset:]


class PhaseLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, tokenizer, start_tokens: int = 0, seed_offset: int = 0):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.start_tokens = max(0, int(start_tokens))
        self.seed_offset = int(seed_offset)

    def __iter__(self):
        p1_frac = min(1.0, max(0.0, float(getattr(self.cfg, "phase1_fraction", 0.7))))
        p1_budget = int(self.cfg.total_tokens * p1_frac)
        dropped_sources.clear()
        phases = (
            (1, PHASE_1, p1_budget, 1),
            (2, PHASE_2, self.cfg.total_tokens - p1_budget, 2),
        )
        skipped = self.start_tokens
        for idx, phase, budget, phase_seed in phases:
            if skipped >= budget:
                skipped -= budget
                continue
            remaining = budget - skipped
            skipped = 0
            docs = _weighted(
                phase,
                seed=self.cfg.seed + phase_seed + self.seed_offset,
                data_dir=self.cfg.data_dir,
            )
            packed = _pack(docs, self.tokenizer, self.cfg.max_seq_len, remaining)
            for batch in self._batched(packed):
                yield batch
            missing = sorted(set(phase) & set(dropped_sources))
            print(
                f"[data] phase {idx} done: {len(phase) - len(missing)}/{len(phase)} sources active"
                + (f", dropped: {', '.join(missing)}" if missing else "")
            )

    def _batched(self, pairs):
        while True:
            chunk = list(itertools.islice(pairs, self.cfg.micro_batch_size))
            if len(chunk) < self.cfg.micro_batch_size:
                return
            yield (torch.stack([x for x, _ in chunk]), torch.stack([y for _, y in chunk]))


class _PrefetchLoader:
    def __init__(self, dataset, prefetch: int = 8, pin_memory: bool = False):
        self.dataset = dataset
        self.prefetch = max(1, int(prefetch))
        self.pin_memory = pin_memory

    def __iter__(self):
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()
        sentinel = object()

        def worker():
            try:
                for xb, yb in self.dataset:
                    if stop.is_set():
                        return
                    if self.pin_memory:
                        xb = xb.pin_memory()
                        yb = yb.pin_memory()
                    while not stop.is_set():
                        try:
                            q.put((xb, yb), timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                q.put(exc)
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()


class ShardLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, shard_dir: str, seed_offset: int = 0):
        self.cfg = cfg
        self.shard_dir = shard_dir
        self.seed_offset = int(seed_offset)

    def __iter__(self):
        p1_seq = int(getattr(self.cfg, "phase1_seq_len", 0) or self.cfg.max_seq_len)
        if p1_seq <= 0 or p1_seq > self.cfg.max_seq_len or self.cfg.max_seq_len % p1_seq != 0:
            p1_seq = self.cfg.max_seq_len
        bs = self.cfg.micro_batch_size * (self.cfg.max_seq_len // p1_seq)
        rank = int(os.environ.get("RANK", "0"))
        world = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        all_files = sorted(
            os.path.join(self.shard_dir, f)
            for f in os.listdir(self.shard_dir)
            if f.endswith(".bin")
        )
        my_files = [f for i, f in enumerate(all_files) if i % world == rank]
        if not my_files:
            my_files = all_files
        rng = random.Random(self.cfg.seed + self.seed_offset)
        rng.shuffle(my_files)
        shard_dtype = np.uint32 if int(getattr(self.cfg, "vocab_size", 32064)) > 65535 else np.uint16
        stride = bs * p1_seq
        for path in my_files:
            arr = np.memmap(path, dtype=shard_dtype, mode="r")
            n_batches = (len(arr) - 1) // stride
            if n_batches <= 0:
                continue
            for b in range(n_batches):
                off = b * stride
                raw = np.asarray(arr[off : off + stride + 1], dtype=np.int64)
                x = torch.from_numpy(raw[:-1].reshape(bs, p1_seq))
                y = torch.from_numpy(raw[1:].reshape(bs, p1_seq))
                yield x, y


def build_loader(cfg, tokenizer, start_tokens: int = 0, seed_offset: int = 0):
    shard_dir = os.environ.get("TOKEN_SHARD_DIR", "").strip()
    if shard_dir and os.path.isdir(shard_dir):
        dataset = ShardLoader(cfg, shard_dir, seed_offset=seed_offset)
        return _PrefetchLoader(dataset, prefetch=8, pin_memory=torch.cuda.is_available())
    dataset = PhaseLoader(cfg, tokenizer, start_tokens=start_tokens, seed_offset=seed_offset)
    prefetch = int(getattr(cfg, "prefetch_batches", 8))
    if prefetch > 0:
        return _PrefetchLoader(dataset, prefetch=prefetch, pin_memory=torch.cuda.is_available())
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)


class LongContextLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, tokenizer, start_tokens: int = 0, seed_offset: int = 0):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.start_tokens = max(0, int(start_tokens))
        self.seed_offset = int(seed_offset)

    def __iter__(self):
        remaining = max(0, int(self.cfg.total_tokens) - self.start_tokens)
        if remaining <= 0:
            return
        dropped_sources.clear()
        docs = _weighted(
            LONGCTX_MIX,
            seed=self.cfg.seed + 3 + self.seed_offset,
            data_dir=self.cfg.data_dir,
        )
        packed = _pack(docs, self.tokenizer, self.cfg.max_seq_len, remaining)
        bs = self.cfg.micro_batch_size
        while True:
            chunk = list(itertools.islice(packed, bs))
            if len(chunk) < bs:
                return
            yield (torch.stack([x for x, _ in chunk]), torch.stack([y for _, y in chunk]))


def build_longctx_loader(cfg, tokenizer, start_tokens: int = 0, seed_offset: int = 0):
    shard_dir = os.environ.get("LONGCTX_SHARD_DIR", "").strip()
    if shard_dir and os.path.isdir(shard_dir):
        dataset = ShardLoader(cfg, shard_dir, seed_offset=seed_offset)
        return _PrefetchLoader(dataset, prefetch=4, pin_memory=torch.cuda.is_available())
    dataset = LongContextLoader(cfg, tokenizer, start_tokens=start_tokens, seed_offset=seed_offset)
    prefetch = min(4, int(getattr(cfg, "prefetch_batches", 4)))
    if prefetch > 0:
        return _PrefetchLoader(dataset, prefetch=prefetch, pin_memory=torch.cuda.is_available())
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)


class EvalLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, tokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer

    def __iter__(self):
        eval_steps = max(1, getattr(self.cfg, "eval_steps", 4))
        eval_seq_len = min(int(self.cfg.max_seq_len), int(getattr(self.cfg, "rope_original_max_len", self.cfg.max_seq_len)))
        budget = eval_seq_len * self.cfg.micro_batch_size * eval_steps
        docs = _weighted(
            {EVAL_SOURCE.name: 1.0},
            seed=self.cfg.seed,
            stream_fn=lambda _: _stream(EVAL_SOURCE, seed=self.cfg.seed, data_dir=self.cfg.data_dir),
            data_dir=self.cfg.data_dir,
            max_retries=3,
        )
        packed = _pack(docs, self.tokenizer, eval_seq_len, budget)
        while True:
            chunk = list(itertools.islice(packed, self.cfg.micro_batch_size))
            if len(chunk) < self.cfg.micro_batch_size:
                return
            yield (torch.stack([x for x, _ in chunk]), torch.stack([y for _, y in chunk]))


def build_eval_loader(cfg, tokenizer) -> torch.utils.data.DataLoader:
    dataset = EvalLoader(cfg, tokenizer)
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)
