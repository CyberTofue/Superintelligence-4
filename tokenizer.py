import os
from transformers import AutoTokenizer


def load_tokenizer(name: str = "microsoft/Phi-3-mini-4k-instruct", max_vocab: int | None = None, data_dir: str = "data"):
    local_dir = os.path.join(data_dir, "tokenizer", name.replace("/", "__"))
    if os.path.exists(os.path.join(local_dir, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
    else:
        os.makedirs(local_dir, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=os.path.join(data_dir, "hub"))
        tokenizer.save_pretrained(local_dir)

    if max_vocab is not None and len(tokenizer) > max_vocab:
        raise ValueError(f"Tokenizer vocab size {len(tokenizer)} exceeds model max_vocab {max_vocab}")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer {name} must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = int(1e30)

    return tokenizer
