import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kvbits as kvb
import kvbits.cache as cache_module
from test_cache import _make_dummy_codec


pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")


@pytest.mark.parametrize("dtype,heads,length,rows", [
    (torch.float16, 32, 144, 64),
    (torch.bfloat16, 32, 144, 64),
    (torch.bfloat16, 4, 1043, 256),
])
def test_mps_causal_prefill_matches_cpu(dtype, heads, length, rows, monkeypatch) -> None:
    # Force multiple query tiles, including a short last tile. The longest
    # case also spans a change in the rounded key/value prefix length.
    torch.manual_seed(42)
    q = torch.randn(1, heads, length, 128, dtype=dtype)
    k, v = torch.randn(2, 1, heads // 4, length, 128, dtype=dtype)
    monkeypatch.setattr(cache_module, "_MPS_MAX_SCORES", heads * length * rows)
    actual, _ = cache_module.kvbits_attention_forward(
        torch.nn.Identity(), q.to("mps"), k.to("mps"), v.to("mps"), None, 128**-0.5,
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True,
    ).transpose(1, 2)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.02, rtol=0.01)
    # The first query can only see the first value.
    torch.testing.assert_close(actual.cpu()[:, 0], v[:, :, 0].repeat_interleave(4, dim=1))


@torch.no_grad()
def test_qwen3_kvbits_mps(tmp_path, monkeypatch) -> None:
    kvb.register_attention()
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(config).eval().to(device="mps", dtype=torch.float16)
    cpu_codec = _make_dummy_codec(config, r=256, r_layer=128, g=64)
    cpu_codec.window = cpu_codec.block
    codec_path = tmp_path / "codec.pt"
    cpu_codec.save(str(codec_path))
    codec = kvb.Codec.load(str(codec_path), device="mps")
    prompt_length = codec.sinks + codec.window + 1
    prompts = torch.randint(config.vocab_size, (2, prompt_length)).to("mps")
    output_tokens = 2 * codec.block
    cache, first = kvb.serial_prefill(model, codec, prompts, output_tokens)

    flushed = []
    flush_block = cache._flush_block

    def record_flush(start: int) -> None:
        flush_block(start)
        flushed.append(start)

    monkeypatch.setattr(cache, "_flush_block", record_flush)
    tokens = kvb.greedy_decode(model, cache, first, output_tokens)
    assert tokens.shape == (2, output_tokens)
    assert cache.get_seq_length() == prompt_length + output_tokens - 1
    assert flushed == [codec.block, 2 * codec.block]
    assert flushed[-1] >= prompt_length
    for tensor in (tokens, first, cache.kx, cache.vx, cache.Zp, codec.e_bias):
        assert tensor.device.type == "mps"
    for start in flushed:
        block = cache.Zp[:, start : start + codec.block].cpu()
        assert block.ne(0).any(dim=-1).all()
        assert not torch.equal(block[0], block[1])

    # Evaluate identical packed codes, exact KV entries, and queries on CPU.
    # This isolates attention from cross-device rounding in the encoder.
    cpu_cache = kvb.KVBitsCache(
        cpu_codec, max_len=cache.max_len, batch_size=2, dtype=cache.dtype,
    )
    cpu_cache._cur_pos = cache.get_seq_length() - 1
    cpu_cache.Zp.copy_(cache.Zp.cpu())
    cpu_cache.kx.copy_(cache.kx.cpu())
    cpu_cache.vx.copy_(cache.vx.cpu())
    queries = torch.randn(2, config.num_attention_heads, 1, config.head_dim).half()
    for layer in range(config.num_hidden_layers):
        actual = cache.attend(layer, queries.to("mps"))
        expected = cpu_cache.attend(layer, queries)
        assert actual.device.type == "mps"
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=2e-3)
