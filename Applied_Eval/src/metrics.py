"""Token counting and cost helpers for the metrics dashboard."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """
    Approximate token count. Uses tiktoken cl100k_base (not the exact tokenizer
    of NVIDIA models) and falls back to ~4 chars/token if it is unavailable.
    """
    if not text:
        return 0
    enc = _encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_m: float,
    output_price_per_m: float,
) -> dict[str, float]:
    input_cost = prompt_tokens / 1_000_000 * input_price_per_m
    output_cost = completion_tokens / 1_000_000 * output_price_per_m
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }
