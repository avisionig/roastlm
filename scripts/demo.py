"""One-command inference demo: classify a Kaspi review and generate a reply.

    python scripts/demo.py --text "Молоко прокисшее, привезли на день позже" --product "Молоко 1 л" \
        --adapter runs/lora/L0plus_r16_s0 --base google/gemma-3-1b-it

Without --text, three built-in reviews are run. --adapter is a local path or a Hugging Face repo id.
"""
import argparse
import json

import torch

from roastlm.config import MODEL_ID, MODEL_REVISION
from roastlm.modeling import generate, load_model, load_tokenizer
from roastlm.student import build_messages, parse_output

EXAMPLES = [
    ("Молоко 1 л", "Молоко прокисшее, привезли на день позже"),
    ("Наушники беспроводные", "Отличные наушники, звук чистый, быстрая доставка, всем рекомендую!"),
    ("Хлеб", "Нан қатып қалған, жеуге болмайды"),
]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--product", default="")
    ap.add_argument("--adapter", default="runs/lora/L0plus_r16_s0")
    ap.add_argument("--base", default=MODEL_ID)
    args = ap.parse_args()

    device = pick_device()
    revision = MODEL_REVISION if args.base == MODEL_ID else None
    tok = load_tokenizer(args.base, revision=revision)
    model = load_model(args.base, revision=revision, adapter=args.adapter, device=device)
    items = [(args.product, args.text)] if args.text else EXAMPLES
    for product, text in items:
        msgs = build_messages({"product_name": product, "text": text})
        raw = generate(model, tok, [msgs], batch_size=1, max_new_tokens=160)[0]
        parsed = parse_output(raw)
        print(f"\n=== {product} | {text}\nraw: {raw}")
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed is not None else "invalid JSON")


if __name__ == "__main__":
    main()
