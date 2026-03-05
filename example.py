import argparse
import os
from nanovllm import LLM, SamplingParams
from nanovllm.profiler_cli import (
    add_profiler_args,
    create_profiler_from_args,
    print_profiler_status,
)
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="nano-vllm example inference")
    add_profiler_args(parser)
    args = parser.parse_args()

    profiler = create_profiler_from_args(args)

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    # Start profiling before inference
    if profiler is not None:
        profiler.start()

    outputs = llm.generate(prompts, sampling_params)

    # Stop profiling after inference
    if profiler is not None:
        profiler.stop()
        profiler.shutdown()
        print_profiler_status(profiler)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
