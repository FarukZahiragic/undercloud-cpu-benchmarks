# CPU-only language model benchmarks

These are Undercloud measurements from single-request inference on CPU. Time to first token (TTFT) is the wall-clock wait for the first visible text. Decode speed is the backend's output rate once generation starts. TTFT varies with the amount of input the model has to read.

## Streaming results

| Model and quantisation | Input tokens | Output tokens | Runs | First token | Decode |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q5_K_M | 512 | 128 | 5 | 11.49 s | 12.35 tokens/s |
| Qwen4-35B-A3B UD-Q5_K_M | 2,048 | 128 | 5 | 44.84 s | 11.55 tokens/s |
| Qwen4-35B-A3B UD-Q5_K_M | 8,192 | 128 | 5 | 184.65 s | 10.62 tokens/s |
| OnPrem.ai Apertus 1.5 8B NVFP4 | 2,048 | 128 | 1 | 268.62 s | 4.26 tokens/s |

Five-run rows report independent medians for each metric. The individual observations include total response time and input processing rate. The Qwen 35B first-token times at 2,048 input tokens ranged from 44.12 to 45.04 seconds. The Apertus row reflects one observation. [Individual streaming runs](measurements.json)

Qwen3.5-4B Q4_K_M was measured separately using short text-processing workloads. It decoded at **16.54 tokens/s** across 30 retrieval reranking requests and **17.3 tokens/s** across 30 anonymisation-inference requests, both medians. The applications requested complete replies. Time to first visible token was unmeasured for 4B. [Individual 4B backend timings](measurements.json)

## Test configuration

The runs used AWS SageMaker `ml.r5d.4xlarge` instances with an Intel Xeon Platinum 8259CL at 2.50 GHz, 16 vCPUs across eight visible cores, and nominally 128 GiB RAM. The runtime was stock llama.cpp build 13004 with 16 inference threads, one active slot, a 12,288-token context, zero GPU layers, and prompt-cache reuse, speculation, and deliberation disabled. The Qwen 35B reference used a RAM-resident n-gram table. The Apertus conversion kept the checkpoint's FP4 and FP8 weight codes and scales. llama.cpp used its CPU kernels for inference. [Pinned llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/a105b192467c08611c1a00aec4f322bb947275ee) · [Model revisions, files, and SHA-256 digests](measurements.json)

| Model | Weight files used at inference |
|---|---:|
| Qwen3.5-4B Q4_K_M | 2.74 GB |
| Qwen4-35B-A3B UD-Q5_K_M | 42.38 GB |
| Apertus 1.5 8B NVFP4 text GGUF | 7.79 GB |

The results describe these configurations and one active request. CPU generation, available memory bandwidth, prompt length, and concurrent requests can affect response times.

## Verify or rerun

Recompute the table entries from the included records with Python 3.11 or later.

```sh
python3 benchmark.py verify
```

To measure a machine locally, build the pinned llama.cpp revision for its CPU and stage the weights listed in the data file. The upstream links provide the source downloads. [Qwen 35B Q5 weights](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q5_K_M) · [Qwen 4B weights](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) · [OnPrem.ai Apertus checkpoint](https://huggingface.co/onprem-ai/Apertus-v1.5-8B-NVFP4/tree/ac39f47d3672b4e10be215dd47b7ace4f0c290db)

Launch the pinned `llama-server` on loopback with the appropriate model file.

```sh
./llama-server -m /path/to/model.gguf --device none -ngl 0 \
  -t 16 -tb 16 -np 1 -c 12288 --cache-ram 0 --no-cache-prompt \
  --spec-type none --jinja --no-warmup --no-webui --host 127.0.0.1 --port 8081
```

For Qwen 35B, supply the first shard to `-m` and add `--ple /path/to/ram-resident-second-shard.gguf`. The 15.36 GB table needs a sufficiently large RAM filesystem. For Apertus, pass `--chat-template-file /path/to/chat_template.jinja` using the publisher's template. To prepare that GGUF, download the files listed under `source_sha256` in the data file, then run the following from this repository with the pinned converter and its dependencies installed.

```sh
python3 benchmark.py stage-apertus /path/to/publisher-snapshot /path/to/text-stage
git -C /path/to/llama.cpp apply --unidiff-zero "$PWD/apertus-repack.patch"
python3 /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/text-stage \
  --outtype auto --use-temp-file --outfile /path/to/apertus-text.gguf
sha256sum /path/to/apertus-text.gguf
```

Compare the resulting hash with `text_gguf_sha256` in the data. With the server running, execute the streaming probe.

```sh
python3 benchmark.py stream --input-tokens 2048 --repeats 5
```

Use one repeat to match the published Apertus sample count. The script pads a synthetic German prompt to the requested length using the active model's tokenizer. It reads the answer stream, times the first visible text, and checks for exactly 128 output tokens and zero cached prompt tokens. It prints one JSON record per completed run.
