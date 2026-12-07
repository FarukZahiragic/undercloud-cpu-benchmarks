"""Verify the published numbers or measure a local llama.cpp server."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener


MEASUREMENTS = Path(__file__).with_name("measurements.json")
INDEX = "model.safetensors.index.json"
TEMPLATE = {"enable_thinking": False}
OUTPUT_TOKENS = 128


def verify(data):
    print("Model                    Input    Trials      TTFT (s)    Decode (tok/s)")
    for group in data["fixed_streaming"]:
        rows = group["trials"]
        ttft = median(row["ttft_s"] for row in rows)
        decode = median(row["generation_tps"] for row in rows)
        print(f'{group["model"]:24} {group["input_tokens"]:5} {len(rows):9} {ttft:13.2f} {decode:17.2f}')
    for label, rows in data["qwen_4b_backend_requests"].items():
        decode = median(row["generation"]["tps"] for row in rows)
        print(f"Qwen 4B {label}: {len(rows)} backend requests, {decode:.2f} decode tok/s")


def stage_apertus(data, snapshot, target):
    pins = data["models"]["apertus-8b-nvfp4"]["source_sha256"]
    for name, expected in pins.items():
        with (snapshot / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")

    original = json.loads((snapshot / INDEX).read_text())["weight_map"]
    shards = {name for name in pins if name.endswith(".safetensors")}
    text = {name: shard for name, shard in original.items() if shard in shards}
    if (len(text) != 707 or set(text.values()) != shards
            or any(not name.startswith(("model.audio_tokenizer.", "model.vision_tokenizer."))
                   for name in original.keys() - text.keys())):
        raise ValueError("Unexpected text or modality tensors in the model index")
    target.mkdir()
    for name in pins.keys() - {INDEX}:
        (target / name).symlink_to((snapshot / name).resolve(strict=True))
    (target / INDEX).write_text(json.dumps({"weight_map": text}, sort_keys=True))


def post(port, path, data):
    request = Request(f"http://127.0.0.1:{port}{path}", json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
    return build_opener(ProxyHandler({})).open(request, timeout=900)


def post_json(port, path, data):
    with post(port, path, data) as response:
        return json.load(response)


def make_prompt(port, length):
    lead = "Beispiel 1. " + "Ein fiktives Gericht prüft eine Eingabe. " * (length // 24)
    tail = "\nSchreibe eine lange nummerierte Liste von 200 verschiedenen deutschen Hauptwörtern."
    padding = 0
    for _ in range(6):
        messages = [{"role": "user", "content": lead + " ja" * padding + tail}]
        template = post_json(port, "/apply-template", {"messages": messages, "chat_template_kwargs": TEMPLATE})
        result = post_json(port, "/tokenize", {"content": template["prompt"],
                                              "add_special": True, "parse_special": True})
        delta = length - len(result["tokens"])
        if delta == 0:
            return messages
        padding = max(0, padding + delta)
    raise ValueError(f"Could not form a prompt with exactly {length} tokens")


def measure(port, messages, length):
    payload = {"messages": messages, "temperature": 0, "seed": 71, "cache_prompt": False,
               "max_tokens": OUTPUT_TOKENS, "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": TEMPLATE}
    started = monotonic()
    first = None
    final = {}
    done = False
    with post(port, "/v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            event = json.loads(value)
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if first is None and content and content.strip():
                    first = monotonic() - started
            if event.get("timings"):
                final = event["timings"]
    if (not done or first is None or final.get("cache_n") != 0
            or final.get("prompt_n") != length or final.get("predicted_n") != OUTPUT_TOKENS):
        raise ValueError("Incomplete stream, reused prompt cache, or unexpected token counts")
    return {"input_tokens": length, "output_tokens": OUTPUT_TOKENS, "ttft_s": first,
            "latency_s": monotonic() - started, "prefill_tps": final["prompt_per_second"],
            "generation_tps": final["predicted_per_second"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    stage = commands.add_parser("stage-apertus")
    stage.add_argument("snapshot", type=Path)
    stage.add_argument("target", type=Path)
    stream = commands.add_parser("stream")
    stream.add_argument("--port", type=int, default=8081)
    stream.add_argument("--input-tokens", type=int, choices=(512, 2048, 8192), default=2048)
    stream.add_argument("--repeats", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.command == "stream":
        messages = make_prompt(args.port, args.input_tokens)
        for _ in range(args.repeats):
            print(json.dumps(measure(args.port, messages, args.input_tokens), allow_nan=False), flush=True)
        return
    data = json.loads(MEASUREMENTS.read_text())
    if args.command == "verify":
        verify(data)
    else:
        stage_apertus(data, args.snapshot, args.target)


if __name__ == "__main__":
    main()
