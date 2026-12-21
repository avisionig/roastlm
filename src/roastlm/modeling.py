"""Model loading, tokenisation with answer-only labels, and batched greedy generation."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer



def load_tokenizer(model, revision=None):
    return AutoTokenizer.from_pretrained(model, revision=revision)


def load_model(model, revision=None, adapter=None, device="cuda", four_bit=False):
    """four_bit: NF4 weights for models that do not fit in bfloat16 (QLoRA); needs bitsandbytes."""
    extra = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        extra = {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)}
    m = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16, **extra)
    if adapter is not None:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    return m if four_bit else m.to(device)


def mask_labels(prompt_ids, full_ids):
    """Labels equal to full_ids on the answer part (everything after the prompt), -100 elsewhere."""
    n = len(prompt_ids)
    if list(full_ids[:n]) != list(prompt_ids):
        raise ValueError("prompt tokens are not a prefix of the full sequence")
    return [-100] * n + list(full_ids[n:])


def render(tok, messages, add_generation_prompt):
    """Chat template as text. Thinking is switched off for models that have it; others ignore the argument."""
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False,
                                   enable_thinking=False)


def encode_example(tok, messages, answer, max_len=1024):
    """Prompt + answer + the model's own end-of-turn token. BOS, if any, is in the template text. Returns (ids, labels)."""
    prompt = render(tok, messages, True)
    full = render(tok, [*messages, {"role": "assistant", "content": answer}], False).rstrip("\n")
    if not full.startswith(prompt + answer):
        # Gemma 4 12B: the generation prompt ends with an empty thinking block that the template drops from past turns.
        # Training must see what generation sees, so keep the prompt and take only the end-of-turn text from the template.
        if not prompt.endswith("<|channel>thought\n<channel|>") or full.count(answer) != 1:
            raise ValueError("the chat template does not keep the prompt as a prefix")
        full = prompt + answer + full.split(answer)[1]
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    if tok.bos_token_id is not None and (full_ids.count(tok.bos_token_id) != 1 or full_ids[0] != tok.bos_token_id):
        raise ValueError("expected exactly one BOS at the start")
    if len(full_ids) > max_len:
        raise ValueError(f"example has {len(full_ids)} tokens, limit {max_len}")
    return full_ids, mask_labels(prompt_ids, full_ids)


def lora_targets(model):
    """Full names of the attention and MLP projections of the text model (no vision or audio towers)."""
    names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"}
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in names
            and "vision" not in n and "audio" not in n]


def pad_right(batch, pad_id):
    """batch: list of (ids, labels). Returns input_ids, attention_mask, labels tensors."""
    n = max(len(ids) for ids, _ in batch)
    ids = torch.tensor([i + [pad_id] * (n - len(i)) for i, _ in batch])
    mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in batch])
    labels = torch.tensor([lab + [-100] * (n - len(lab)) for _, lab in batch])
    return ids, mask, labels


@torch.no_grad()
def generate(model, tok, messages_list, batch_size=32, max_new_tokens=160):
    """Greedy generation, left padding, outputs in input order."""
    tok.padding_side = "left"
    model.eval()
    eos = model.generation_config.eos_token_id  # some models ship no generation config
    eos = sorted({tok.eos_token_id, *(eos if isinstance(eos, list) else [eos] if eos is not None else [])})
    outs = []
    for i in range(0, len(messages_list), batch_size):
        texts = [render(tok, m, True) for m in messages_list[i:i + batch_size]]
        enc = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             eos_token_id=eos, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs
