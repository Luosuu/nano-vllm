import argparse
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.profiler_cli import (
    add_profiler_args,
    create_profiler_from_args,
    print_profiler_status,
)
# from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description="nano-vllm benchmark")
    add_profiler_args(parser)
    args = parser.parse_args()

    profiler = create_profiler_from_args(args)

    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())

    # Start profiling before the timed inference run
    if profiler is not None:
        profiler.start()

    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)

    # Stop profiling after inference
    if profiler is not None:
        profiler.stop()
        profiler.shutdown()
        print_profiler_status(profiler)

    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
