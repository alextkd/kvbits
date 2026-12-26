"""Time a complete fixed batch, from serial prompt processing to generated tokens."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from kvbits import Codec


def prompt_windows(tokens: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    """Spread the starts across the corpus. Windows may overlap, but never pad."""
    import torch

    if batch < 1 or length < 1 or tokens.ndim != 1 or tokens.numel() < length + batch - 1:
        raise ValueError(f"Need at least {length + batch - 1} corpus tokens for {batch} windows of length {length}")
    starts = torch.linspace(0, tokens.numel() - length, batch, dtype=torch.float64).round().long()
    return tokens.unfold(0, length, 1).index_select(0, starts)


def verify_rows(model: torch.nn.Module, codec: Codec, prompts: torch.Tensor,
                generated: torch.Tensor, count: int) -> dict[int, bool]:
    """Compare selected rows with independent, ordinary single-prompt cache runs."""
    import torch
    import kvbits as kvb

    matches = {}
    length = prompts.shape[1] + generated.shape[1]
    for row in torch.linspace(0, len(prompts) - 1, count).round().long().tolist():
        cache = kvb.KVBitsCache(codec, max_len=length, dtype=model.dtype)
        ids = prompts[row : row + 1]
        tokens = []
        for _ in range(generated.shape[1]):
            logits = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            ids = logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(ids)
        matches[row] = torch.equal(torch.cat(tokens, dim=1), generated[row : row + 1])
    return matches


def bench_serial(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import kvbits as kvb

    os.environ["KVBITS_MODEL"] = args.model
    from kvbits.common import MODEL, gpu_lock, inference_device, memory_stats, synchronize, wiki_tokens

    if args.batch_size < 1 or args.ctx < 1 or args.new_tokens < 2:
        raise ValueError("Use positive --batch-size and --ctx, and --new-tokens >= 2 to measure decode")
    if not 0 <= args.verify_rows <= args.batch_size:
        raise ValueError("--verify-rows must be between zero and --batch-size")
    device = inference_device(args.device)
    cuda = device.type == "cuda"
    if not Path(args.codec).is_file():
        raise FileNotFoundError(args.codec)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
        tokens = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    else:
        tokens = wiki_tokens("validation", tok)
    prompts = prompt_windows(tokens, args.batch_size, args.ctx)

    def start_phase() -> float:
        synchronize(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def finish_phase(start: float) -> dict[str, float]:
        synchronize(device)
        stats = {"seconds": time.perf_counter() - start}
        stats.update(memory_stats(device))
        return stats

    kvb.register_attention()
    with gpu_lock(), torch.no_grad():
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        codec = kvb.Codec.load(args.codec, device=args.device)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="kvbits")
        model.to(args.device).eval()
        prompts = prompts.to(args.device)
        print(f"Prefilling {args.batch_size} × {args.ctx} tokens sequentially", file=sys.stderr, flush=True)
        start = start_phase()
        cache, first = kvb.serial_prefill(model, codec, prompts, args.new_tokens)
        prefill = finish_phase(start)
        print(f"All prompts ready in {prefill['seconds']:.2f} s. Decoding together", file=sys.stderr, flush=True)
        start = start_phase()
        generated = kvb.greedy_decode(model, cache, first, args.new_tokens)
        decode = finish_phase(start)
        final_length = cache.get_seq_length()
        cache_device = str(cache.Zp.device)
        compressed_tokens = cache.compressed_tokens
        code_bytes = cache.Zp.size(-1) * cache.Zp.element_size()
        del cache
        matches = verify_rows(model, codec, prompts, generated, args.verify_rows) if args.verify_rows else None

    # Prefill already produced one output token per row.
    steps = generated.shape[1] - 1
    if final_length != args.ctx + steps:
        raise RuntimeError("Cache length did not advance by the number of decode steps")
    decode["tok_s_per_request"] = steps / decode["seconds"]
    decode["tok_s"] = args.batch_size * decode["tok_s_per_request"]
    report = {
        "model": args.model, "codec": args.codec, "device": torch.cuda.get_device_name() if cuda else device.type,
        "model_device": str(model.device), "cache_device": cache_device, "output_device": str(generated.device),
        "dtype": str(model.dtype), "code_bytes_per_token": code_bytes,
        "compressed_tokens_per_row": compressed_tokens,
        "corpus": args.text_file or "WikiText-2 validation", "batch_size": args.batch_size,
        "prompt_tokens_per_row": args.ctx, "output_tokens_per_row": args.new_tokens,
        "prefill": prefill, "decode": decode, "decode_steps": steps,
        "final_cache_length": final_length,
        "matches_independent_decode": matches,
        "output_tok_s_including_prefill": generated.numel() / (prefill["seconds"] + decode["seconds"]),
    }
    data = json.dumps(report, indent=2)
    print(data)
    if args.output:
        Path(args.output).write_text(data + "\n", encoding="utf-8")
