"""Minimal OpenAI & Anthropic SDK examples against the V3.2 Qwen4 endpoint."""

import os

BASE_URL = os.environ.get("QWEN4_BASE_URL", "https://YOUR_ENDPOINT_DOMAIN")
API_KEY = os.environ.get("QWEN4_API_KEY", "sk-qwen4-YOUR_API_KEY")
MODEL = os.environ.get("QWEN4_MODEL", "qwen4-35b-a3b-heretic")


def openai_stream_example():
    from openai import OpenAI

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY)
    stream = client.chat.completions.create(
        model=MODEL,
        stream=True,
        max_tokens=512,
        messages=[{"role": "user", "content": "Explain FlashInfer + DFlash2 in 3 bullet points."}],
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if getattr(delta, "reasoning_content", None):
            print(delta.reasoning_content, end="", flush=True)
        if delta.content:
            print(delta.content, end="", flush=True)
    print()


def anthropic_stream_example():
    import anthropic

    client = anthropic.Anthropic(base_url=BASE_URL, api_key=API_KEY)
    with client.messages.stream(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": "Write a 10-line Python binary search."}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    openai_stream_example()
