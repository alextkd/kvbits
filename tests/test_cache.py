"""CPU unit test for kvbits.py: verifies drop-in Hugging Face model.generate() with KVBitsCache,
folded encoder/decoder equivalence, band-sharded codecs, and Checkpoint save/load roundtrip."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kvbits as kvb
from kvbits.decode_kernel import Layer


def _make_dummy_codec(cfg: Qwen3Config, r: int, r_layer: int, g: int) -> kvb.Codec:
    torch.manual_seed(0)
    L, H_kv, H_q, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim
    slices = kvb.band_slices(L, r, r_layer, g)
    lys, E_f, sE = [], [], []
    for l in range(L):
        WK = torch.randn(H_kv, d, r_layer).half() * 0.05
        WV = torch.randn(H_kv, r_layer, d).half() * 0.05
        g2, s2 = slices[l][0] // 2, slices[l][1] // 2
        lys.append(Layer(
            WK, WV, torch.ones(H_kv), torch.ones(H_kv),
            torch.randn(H_kv, d) * 0.01, torch.randn(H_kv, d) * 0.01,
            torch.zeros(H_kv * d), torch.zeros(H_kv * d), torch.randn(H_kv, d) * 0.05,
            g2=g2, s2=s2,
        ))
        E_f.append((torch.randn(2 * H_kv * d, r_layer) * 0.1).half())
        sE.append(0.5)
    return kvb.Codec(
        layers=lys, E_f=E_f, sE=sE, e_bias=torch.zeros(r),
        r=r, r_layer=r_layer, g=g, levels=16, theta=float(cfg.rope_theta),
        H_kv=H_kv, H_q=H_q, d=d, sinks=4, window=32, block=8, slices=slices,
    )


def test_hf_generate_dense_and_band() -> None:
    kvb.register_attention()
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    prompt = torch.randint(0, 128, (1, 96))

    for r, rl, g in [(256, 256, 256), (256, 128, 64)]:
        codec = _make_dummy_codec(cfg, r, rl, g)
        # Roundtrip save/load
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "codec.pt")
            codec.save(p)
            codec2 = kvb.Codec.load(p, device="cpu")
        cache = kvb.KVBitsCache(codec2, max_len=256, dtype=torch.float32)
        with torch.no_grad():
            out = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=cache, use_cache=True)
        assert out.shape == (1, 116)
        assert cache.get_seq_length() == 115  # generate runs forward on tokens 0..114 to predict token 115
        # Verify codes were actually written for prefill + flushed block
        assert cache.Zp[0, : 96 - 32 + 16].abs().sum() > 0
        print(f"ok hf_generate r={r} r_layer={rl} g={g} -> shape {tuple(out.shape)}, seq_len={cache.get_seq_length()}")
    # Batched generation (B=2) must match B=1 token-for-token
    codec_b = _make_dummy_codec(cfg, 256, 128, 64)
    p2 = torch.cat([prompt, prompt], 0)
    c1 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=1, dtype=torch.float32)
    c2 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=2, dtype=torch.float32)
    with torch.no_grad():
        o1 = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=c1, use_cache=True)
        o2 = model.generate(p2, max_new_tokens=20, do_sample=False, past_key_values=c2, use_cache=True)
    assert torch.equal(o2[0], o1[0]) and torch.equal(o2[1], o1[0])
    print("ok hf_generate batched B=2 matches B=1 exactly")


def _make_serial_prefill_model() -> tuple[Qwen3ForCausalLM, kvb.Codec]:
    kvb.register_attention()
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        attn_implementation="kvbits",
    )
    return Qwen3ForCausalLM(cfg).float().eval(), _make_dummy_codec(cfg, 256, 128, 64)


def test_short_prompt_crosses_exact_window() -> None:
    _, codec = _make_serial_prefill_model()
    boundary = codec.sinks + codec.window
    length = boundary + 2 * codec.block
    keys, values = torch.randn(2, codec.num_layers, 1, codec.H_kv, length, codec.d)
    full = kvb.KVBitsCache(codec, max_len=length, dtype=torch.float32)
    for layer in range(codec.num_layers):
        full.update(keys[layer], values[layer], layer)
    for prompt in (2, boundary):
        cache = kvb.KVBitsCache(codec, max_len=length, dtype=torch.float32)
        for layer in range(codec.num_layers):
            cache.update(keys[layer, :, :, :prompt], values[layer, :, :, :prompt], layer)
        assert cache.compressed_tokens == 0
        for pos in range(prompt, length):
            for layer in range(codec.num_layers):
                cache.update(keys[layer, :, :, pos:pos + 1], values[layer, :, :, pos:pos + 1], layer)
            end = pos + 1 - codec.window
            if end > codec.sinks:
                used = slice(codec.sinks, end)
                assert torch.equal(cache.Zp[:, used], full.Zp[:, used])
        assert cache.compressed_tokens == length - boundary
        assert torch.equal(cache.kx, full.kx)
        assert torch.equal(cache.vx, full.vx)


def test_batched_code_attention_matches_explicit_kv_with_wrapping_sector() -> None:
    from kvbits.codes import rope_offset
    from kvbits.decode_kernel import LOG2E

    model, _ = _make_serial_prefill_model()
    c = _make_dummy_codec(model.config, r=256, r_layer=192, g=64)
    layer = c.layers[0]
    layer.s2 = 96  # bytes 96..127, then wrap to 32..63 after the global band
    layer.sK.uniform_(0.1, 0.3)
    layer.sV.uniform_(0.2, 0.6)
    batch, n = 3, 17
    length = c.sinks + n + c.window
    cache = kvb.KVBitsCache(c, max_len=length, batch_size=batch, dtype=torch.float32)
    cache._cur_pos = length - 1
    cache.kx.normal_()
    cache.vx.normal_()
    codes = torch.randint(0, 16, (batch, n, c.r)).float() * 2 - 15
    cache.Zp[:, c.sinks:c.sinks + n] = kvb.pack(codes.flatten(0, 1)).reshape(batch, n, -1)
    band = torch.cat([codes[..., :64], codes[..., 192:], codes[..., 64:128]], -1)
    z = torch.cat([band[..., ::2], band[..., 1::2]], -1)
    k = torch.einsum("bnr,hdr->bhnd", z, layer.WK.float())
    k = (k * layer.sK[:, None, None] + layer.cK_f[:, None, :]) * (c.d**0.5 / LOG2E)
    k += rope_offset(layer.mu, torch.arange(c.sinks, c.sinks + n), c.theta, c.d)
    v = torch.einsum("bnr,hrd->bhnd", z, layer.WV.float())
    v = v * layer.sV[:, None, None] + layer.cV_f[:, None, :]
    q = torch.randn(batch, c.H_q, 1, c.d)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, torch.cat([k, cache.kx[0]], 2), torch.cat([v, cache.vx[0]], 2), enable_gqa=True,
    )
    torch.testing.assert_close(cache.attend(0, q), expected.transpose(1, 2), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def _greedy_reference(
    model: Qwen3ForCausalLM, codec: kvb.Codec, input_ids: torch.Tensor, output_tokens: int,
) -> tuple[kvb.KVBitsCache, torch.Tensor]:
    cache = kvb.KVBitsCache(
        codec, max_len=input_ids.size(1) + output_tokens,
        batch_size=input_ids.size(0), dtype=torch.float32,
    )
    tokens = []
    for _ in range(output_tokens):
        logits = model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits
        input_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(input_ids)
    return cache, torch.cat(tokens, dim=1)


def test_serial_prefill_matches_batched_and_independent_decoding() -> None:
    model, codec = _make_serial_prefill_model()
    prompt_length = codec.sinks + codec.window + 7
    output_tokens = codec.window + codec.block + 2
    prompts = torch.randint(model.config.vocab_size, (2, prompt_length))
    batch_cache, batch_tokens = _greedy_reference(model, codec, prompts, output_tokens)
    independent_tokens = torch.cat([
        _greedy_reference(model, codec, prompt, output_tokens)[1]
        for prompt in prompts.split(1)
    ])

    forwards = []

    def observe_forward(_module, args, kwargs):
        input_ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        cache = kwargs["past_key_values"]
        forwards.append((tuple(input_ids.shape), cache.get_seq_length(), torch.is_grad_enabled()))

    handle = model.register_forward_pre_hook(observe_forward, with_kwargs=True)
    try:
        cache, first = kvb.serial_prefill(
            model, codec, prompts, output_tokens, attention_mask=torch.ones_like(prompts),
        )
        assert cache.get_seq_length() == prompt_length
        assert first.shape == (2, 1)
        assert torch.equal(first, batch_tokens[:, :1])
        assert forwards == [((1, prompt_length), 0, False)] * len(prompts)
        forwards.clear()

        eos = first[0, 0].item()
        model.config.eos_token_id = eos
        model.generation_config.eos_token_id = eos
        tokens = kvb.greedy_decode(model, cache, first, output_tokens)
        assert forwards == [
            ((2, 1), pos, False) for pos in range(prompt_length, prompt_length + output_tokens - 1)
        ]
    finally:
        handle.remove()

    assert torch.equal(tokens, batch_tokens)
    assert torch.equal(tokens, independent_tokens)
    assert cache.get_seq_length() == prompt_length + output_tokens - 1
    torch.testing.assert_close(cache.kx, batch_cache.kx, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(cache.vx, batch_cache.vx, atol=1e-6, rtol=1e-5)
    end = cache.get_seq_length() - codec.window
    assert torch.equal(cache.Zp[:, codec.sinks:end], batch_cache.Zp[:, codec.sinks:end])


def test_serial_prefill_single_output_token_and_validation() -> None:
    model, codec = _make_serial_prefill_model()
    prompt_length = codec.sinks + codec.window + 1
    prompts = torch.randint(model.config.vocab_size, (2, prompt_length))
    padded_mask = torch.ones_like(prompts)
    padded_mask[-1, -1] = 0
    raises = TestCase().assertRaises
    with raises(ValueError):
        kvb.serial_prefill(model, codec, prompts[:0], 1)
    with raises(ValueError):
        kvb.serial_prefill(model, codec, prompts[:, :1], 1)
    with raises(ValueError):
        kvb.serial_prefill(model, codec, prompts, 0)
    with raises(ValueError):
        kvb.serial_prefill(model, codec, prompts, 1, attention_mask=padded_mask)

    cache, first = kvb.serial_prefill(model, codec, prompts, 1, dtype=torch.float32)
    _, expected = _greedy_reference(model, codec, prompts, 1)
    assert torch.equal(first, expected)
    assert torch.equal(kvb.greedy_decode(model, cache, first, 1), expected)
    with raises(ValueError):
        kvb.greedy_decode(model, cache, first, 0)
    with raises(ValueError):
        kvb.greedy_decode(model, cache, first[:1], 1)
    with raises(ValueError):
        kvb.greedy_decode(model, cache, first, cache.max_len - prompt_length + 2)
    assert cache.get_seq_length() == prompt_length


def test_serial_benchmark_cli() -> None:
    """Run the installed command's entry point against a local model and text corpus."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    model, codec = _make_serial_prefill_model()
    vocab = {f"word{i}": i for i in range(model.config.vocab_size)}
    tokenizer = Tokenizer(models.WordLevel(vocab))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        model.save_pretrained(root)
        PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(root)
        codec.save(str(root / "codec.pt"))
        (root / "text.txt").write_text(" ".join(vocab) + " " + " ".join(reversed(vocab)))
        run = subprocess.run([
            sys.executable, "-m", "kvbits.cli", "bench-serial", "--device", "cpu",
            "--model", td, "--codec", str(root / "codec.pt"), "--text-file", str(root / "text.txt"),
            "--batch-size", "2", "--ctx", "48", "--new-tokens", "18", "--verify-rows", "2",
            "--output", str(root / "report.json"),
        ], check=True, text=True, stdout=subprocess.PIPE)
        stats = json.loads(run.stdout)
        assert stats == json.loads((root / "report.json").read_text())
    assert stats["matches_independent_decode"] == {"0": True, "1": True}
    assert stats["decode_steps"] == 17 and stats["final_cache_length"] == 65
    assert stats["model_device"] == stats["cache_device"] == stats["output_device"] == "cpu"
    assert stats["code_bytes_per_token"] == codec.r // 2
    assert stats["compressed_tokens_per_row"] == 65 - codec.sinks - codec.window
    assert stats["decode"]["tok_s"] == 34 / stats["decode"]["seconds"]
    total = stats["prefill"]["seconds"] + stats["decode"]["seconds"]
    assert stats["output_tok_s_including_prefill"] == 36 / total


def test_folded_encoder_exactness() -> None:
    """Verify folding L * w into E_f and -c @ E into e_bias equals unfolded (layer_target - c) @ E."""
    from kvbits import codes as cd
    from kvbits.shared import Shared

    torch.manual_seed(7)
    L, H, d, r, rl, g = 4, 2, 16, 256, 128, 64
    D = H * d
    slices = kvb.band_slices(L, r, rl, g)
    idxs = kvb.band_indices(slices, torch.device("cpu"))
    L_mats = [(torch.randn(H, d, d) * 0.5, torch.randn(H, d, d) * 0.5) for _ in range(L)]
    Li_mats = [(torch.linalg.inv(a), torch.linalg.inv(b)) for a, b in L_mats]
    sh = Shared(
        Gk=torch.empty(0), W=torch.empty(0), c=torch.randn(2 * L * D) * 0.2,
        L=L_mats, Li=Li_mats, w=torch.rand(2 * L) + 0.5, mu=[torch.randn(H, d) * 0.3 for _ in range(L)],
        levels=16, search=0, theta=1e6, H=H, d=d,
    )
    E_raw = [torch.randn(2 * D, rl) * 0.1 for _ in range(L)]
    D_raw = [torch.randn(rl, 2 * D) * 0.1 for _ in range(L)]
    with tempfile.TemporaryDirectory() as td:
        sp, hp = os.path.join(td, "sh.pt"), os.path.join(td, "hp.pt")
        torch.save(sh.__dict__, sp)
        torch.save({"E": E_raw, "D": D_raw, "r": r, "r_layer": rl, "g": g}, hp)
        codec = kvb.Codec.from_heal(sp, hp, H_q=4, device="cpu")
    n = 32
    pos = torch.arange(100, 100 + n)
    h_ref = torch.zeros(n, r)
    h_got = codec.e_bias.unsqueeze(0).expand(n, -1).clone()
    for l in range(L):
        k, v = torch.randn(n, H, d), torch.randn(n, H, d)
        y = sh.layer_target(l, k, v, pos) - sh.c[sh.cols(l)]
        h_ref.index_add_(1, idxs[l], y @ E_raw[l])
        codec.encode_layer_into(h_got, l, k, v, pos)
    rel = float((h_got - h_ref).norm() / h_ref.norm())
    assert rel < 2e-3, f"folded encoder mismatch: {rel}"
    print(f"ok folded_encoder_exactness rel_err={rel:.2e}")


if __name__ == "__main__":
    test_hf_generate_dense_and_band()
    test_short_prompt_crosses_exact_window()
    test_batched_code_attention_matches_explicit_kv_with_wrapping_sector()
    test_serial_prefill_matches_batched_and_independent_decoding()
    test_serial_prefill_single_output_token_and_validation()
    test_serial_benchmark_cli()
    test_folded_encoder_exactness()
