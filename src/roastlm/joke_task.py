"""Optional pretraining stage: a remark -> a short funny reply (Russian joke dialogues)."""
INSTRUCTION = "Ответь на реплику одной короткой смешной фразой."


def build_messages(row) -> list[dict]:
    return [{"role": "user", "content": f"{INSTRUCTION}\n\nРеплика: {row['remark']}"}]


def target_json(row) -> str:
    return row["punchline"]
