"""Editable, standalone Qwen3 pretraining example (no TNS training DSL).

Set CORPUS_PATH to a local UTF-8 corpus. The built-in fallback is a tiny
synthetic smoke test and must not be used to claim model quality.
"""
import math
import os
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast

try:
    from nodetorch import metric
except ImportError:
    def metric(**values):
        print(values)

CORPUS_PATH = None  # e.g. Path(os.environ["TNS_DATA_ROOT"]) / "my_corpus.txt"
STEPS = 20
CONTEXT = 32
BATCH = 2
VOCAB_TARGET = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT = Path(os.environ.get("TNS_OUTPUT_DIR", "output")) / "qwen3-demo"
# For Model Gallery import, explicitly select a NEW folder under
# Path(os.environ["TNS_MODEL_IMPORTS"]) instead.
torch.manual_seed(42)

if CORPUS_PATH is None:
    text = ("The sun rises. The birds sing. A small model learns to complete text. " * 400)
    print("Synthetic smoke data; not a model-quality benchmark.")
else:
    text = Path(CORPUS_PATH).read_text(encoding="utf-8")
cut = int(len(text) * .9)
train_text, val_text = text[:cut], text[cut:]
backend = Tokenizer(models.BPE())
backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
backend.decoder = decoders.ByteLevel()
backend.train_from_iterator([train_text], trainers.BpeTrainer(vocab_size=VOCAB_TARGET,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<|endoftext|>", "<|pad|>"]))
tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|pad|>")
train = torch.tensor(tokenizer.encode(train_text),dtype=torch.long)
val = torch.tensor(tokenizer.encode(val_text),dtype=torch.long)
if min(train.numel(),val.numel())<=CONTEXT:
    raise ValueError("Both splits need more tokens than CONTEXT. Supply a larger corpus or reduce context.")
cfg = Qwen3Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=CONTEXT,
    eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id,tie_word_embeddings=False,use_cache=False)
model=Qwen3ForCausalLM(cfg).to(DEVICE)
opt=torch.optim.AdamW(model.parameters(),lr=3e-4)

def batch(data):
    start=torch.randint(0,len(data)-CONTEXT,(BATCH,))
    return torch.stack([data[i:i+CONTEXT+1] for i in start]).to(DEVICE)

def next_token_loss(data):
    x=batch(data)
    labels=x[:,1:]
    logits=model(input_ids=x[:,:-1],use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1))

metric(parameters=sum(p.numel() for p in model.parameters()))
for step in range(STEPS):
    opt.zero_grad()
    loss=next_token_loss(train)
    loss.backward()
    opt.step()
    metric(step=step+1,loss=loss.item(),tokens_processed=(step+1)*CONTEXT*BATCH)
model.eval()
with torch.no_grad():
    validation=sum(next_token_loss(val).item() for _ in range(4))/4
metric(validation_loss=validation)
if validation<700:metric(validation_perplexity=math.exp(validation))
OUTPUT.mkdir(parents=True,exist_ok=False)
model.save_pretrained(OUTPUT,safe_serialization=True)
tokenizer.save_pretrained(OUTPUT)
print("Saved standard Transformers configuration, BPE tokenizer and Safetensors to",OUTPUT)
