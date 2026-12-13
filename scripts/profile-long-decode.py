"""Capture early and late GPU profiles on the lab's running vLLM server."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(path, payload):
    request = Request(
        f"http://127.0.0.1:8000{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return response.read()
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SystemExit(f"{path} returned HTTP {error.code}: {detail}") from error


def main():
    from vllm.benchmarks.datasets.datasets import RandomDataset
    from vllm.tokenizers.registry import get_tokenizer

    tokenizer = get_tokenizer("/model")
    sample = RandomDataset(random_seed=0).sample(
        tokenizer, num_requests=1, input_len=256, output_len=512
    )[0]
    completion = {
        "model": "axion-2b",
        "prompt": sample.prompt,
        "max_tokens": 512,
        "ignore_eos": True,
        "seed": 0,
    }
    for label, delay in (("out512-early", 8), ("out512-late", 384)):
        post("/start_profile", {
            "profile_prefix": label, "delay_iterations": delay, "max_iterations": 24,
        })
        try:
            result = json.loads(post("/v1/completions", completion))
        finally:
            post("/stop_profile", {})

        usage = result["usage"]
        print(label, usage, flush=True)
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (256, 512):
            raise SystemExit(f"{label} returned unexpected token counts")


if __name__ == "__main__":
    main()
