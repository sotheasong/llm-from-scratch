# 6.4 the config for classification fine-tuning
# -> same architecture as 5.5, with two differences: drop_rate is 0.0 here
#    (fine-tuning a small dataset, the book turns dropout off), and the sizes
#    live in one table so CHOOSE_MODEL is the only line to edit
CHOOSE_MODEL = "gpt2-small (124M)"
INPUT_PROMPT = "Every effort moves"

BASE_CONFIG = {
    "vocab_size": 50257,     # vocabulary size
    "context_length": 1024,  # context length, the full GPT-2 window
    "drop_rate": 0.0,        # dropout rate
    "qkv_bias": True,        # query-key-value bias, OpenAI's weights have it
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

MODEL_SIZE = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
# "gpt2-small (124M)" -> "124M", which is what the downloader wants
