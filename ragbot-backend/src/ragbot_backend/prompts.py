from pathlib import Path


_PROJECT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def load_prompt(name: str, **values: str) -> str:
    prompt_path = _PROJECT_PROMPTS_DIR / name
    prompt = prompt_path.read_text(encoding="utf-8").strip()

    for key, value in values.items():
        prompt = prompt.replace("{" + key + "}", value)

    return prompt
