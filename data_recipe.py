"""One default configuration for explicit pretraining data preparation.

The Dataset Library selects an artifact; it does not own tokenizer or budget
settings. UI, node contracts and the library preparation API use these defaults.
"""

PRETRAINING_DEFAULTS = {
    "tokenizer_type": "bpe",
    "vocab_size": 8192,
    "context_length": 128,
    "specialist_count": 0,
    "token_budget": 80_000_000,
    "token_budget_mode": "up_to",
    "validation_fraction": 0.05,
    "seed": 0,
}
