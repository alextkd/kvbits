"""Drop-in Hugging Face `Cache` and attention backend for kvbits.

Usage:
    import kvbits
    from transformers import AutoModelForCausalLM

    codec = kvbits.Codec.load("kvbits_qwen3-4b_sector1536_r4096_folded.pt", device="cuda")
    kvbits.register_attention()
    model = AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, attn_implementation="kvbits").cuda()
    cache = kvbits.KVBitsCache(codec, max_len=32768)
    out = model.generate(input_ids, max_new_tokens=128, past_key_values=cache)
"""

from __future__ import annotations

import dataclasses
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from kvbits import codes as cd
from kvbits.decode_kernel import Decoder, Layer, layers as build_layers, pack


def band_slices(L: int, r: int, r_layer: int, g: int = 0, cyclic: bool = False) -> list[tuple[int, int, int]]:
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    span = local_len - b
    assert g >= 0 and b >= 0 and g % 64 == 0 and b % 64 == 0 and span >= 0
    if cyclic:
        return [(g, g + (round(l * local_len / max(1, L) / 64) * 64) % local_len, b) for l in range(L)]
    return [(g, g + round(l * span / max(1, L - 1) / 64) * 64, b) for l in range(L)]


def band_indices(slices: list[tuple[int, int, int]], device: torch.device, r: int = 0) -> list[torch.Tensor]:
    out = []
    for g, s, b in slices:
        parts = []
        if g:
            parts.append(torch.arange(0, g, device=device, dtype=torch.long))
        if b:
            if r > 0 and s + b > r:
                local_len = r - g
                parts.append(g + (torch.arange(s - g, s - g + b, device=device, dtype=torch.long) % local_len))
            else:
                parts.append(torch.arange(s, s + b, device=device, dtype=torch.long))
        out.append(torch.cat(parts))
    return out


@dataclass
class Codec:
    """Self-contained, folded runtime codec for zero-materialization int4 KV cache inference.

    All whitening matrices (L, Li) and per-block scales (w) are pre-folded into fp16 per-layer
    encoder matrices E_f [2 H_kv d, r_layer] and decoder Layer objects (WK, WV), plus one global
    encoder bias vector e_bias [r].
    """

    layers: list[Layer]
    E_f: list[torch.Tensor]       # [2 H_kv d, r_layer] fp16 (L * w folded in)
    sE: list[float]               # per-layer fp32 scale for E_f
    e_bias: torch.Tensor          # [r] fp32 = -sum_l scatter(c_l @ E_l)
    r: int
    r_layer: int
    g: int
    levels: int
    theta: float
    H_kv: int
    H_q: int
    d: int
    sinks: int = 4
    window: int = 128
    block: int = 16
    slices: list[tuple[int, int, int]] = dataclasses.field(default_factory=list)
    idx: list[torch.Tensor] = dataclasses.field(default_factory=list)
    inv_freq: torch.Tensor | None = None
    cyclic: bool = False

    def __post_init__(self) -> None:
        if not self.slices:
            self.slices = band_slices(len(self.layers), self.r, self.r_layer, self.g, cyclic=self.cyclic)
        if not self.idx:
            self.idx = band_indices(self.slices, self.e_bias.device, r=self.r)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        return self.e_bias.device

    @classmethod
    def from_heal(cls, shared_path: str | None, heal_path: str, H_q: int, device: torch.device | str = "cuda",
                  sinks: int = 4, window: int = 128, block: int = 16) -> "Codec":
        """Build a folded Codec directly from a shared.py/frame.pt base checkpoint + heal.py pair checkpoint."""
        import os
        from kvbits.shared import Shared

        dev = torch.device(device)
        if shared_path is None:
            shared_path = os.path.join(os.path.dirname(heal_path), "frame.pt")
        raw = torch.load(shared_path, map_location="cpu", weights_only=False)
        sh = Shared(**{f.name: raw[f.name] for f in dataclasses.fields(Shared) if f.name in raw})
        f = torch.load(heal_path, map_location="cpu", weights_only=False)
        D_list = [x.float() for x in f["D"]]
        E_raw = [x.float() for x in f["E"]]
        L_n = len(sh.L)
        r_layer = D_list[0].shape[0]
        r = int(f.get("r", r_layer))
        g = int(f.get("g", r)) if r_layer < r else r
        cyclic = bool(f.get("cyclic", False))
        slices = band_slices(L_n, r, r_layer, g, cyclic=cyclic)
        idxs = band_indices(slices, torch.device("cpu"), r=r)
        dec_layers = [
            Layer(**{fld.name: (getattr(ly, fld.name).to(dev) if isinstance(getattr(ly, fld.name), torch.Tensor) else getattr(ly, fld.name))
                     for fld in dataclasses.fields(Layer)})
            for ly in build_layers(sh, D_list, slices)
        ]
        # Fold L_K * w_K and L_V * w_V into E_raw, and fold -c_l @ E_l into one global e_bias [r]
        H, d = sh.H, sh.d
        D_blk = H * d
        E_f: list[torch.Tensor] = []
        sE: list[float] = []
        e_bias = torch.zeros(r, dtype=torch.float32)
        for l in range(L_n):
            El = E_raw[l]  # [2 H d, r_layer]
            cols = sh.cols(l)
            e_bias.index_add_(0, idxs[l], -(sh.c[cols].float() @ El))
            LK, LV = sh.L[l][0].float(), sh.L[l][1].float()  # [H, d, e]
            wK, wV = float(sh.w[2 * l]), float(sh.w[2 * l + 1])
            EK = torch.einsum("hde,her->hdr", LK, El[:D_blk].view(H, d, r_layer)).reshape(D_blk, r_layer) * wK
            EV = torch.einsum("hde,her->hdr", LV, El[D_blk:].view(H, d, r_layer)).reshape(D_blk, r_layer) * wV
            Ef = torch.cat([EK, EV], 0)
            sc = float(Ef.abs().max().clamp_min(1e-8))
            E_f.append((Ef / sc).half().contiguous().to(dev))
            sE.append(sc)
        return cls(
            layers=dec_layers, E_f=E_f, sE=sE, e_bias=e_bias.to(dev),
            r=r, r_layer=r_layer, g=g, levels=int(f.get("levels", sh.levels)), theta=float(sh.theta),
            H_kv=H, H_q=H_q, d=d, sinks=sinks, window=window, block=block,
            slices=slices, idx=[ix.to(dev) for ix in idxs],
            inv_freq=None if sh.inv_freq is None else sh.inv_freq.float().to(dev),
            cyclic=cyclic,
        )

    def save(self, path: str) -> None:
        torch.save({
            "layers": [{f.name: (getattr(ly, f.name).cpu() if isinstance(getattr(ly, f.name), torch.Tensor) else getattr(ly, f.name))
                        for f in dataclasses.fields(Layer)} for ly in self.layers],
            "E_f": [x.cpu() for x in self.E_f],
            "sE": self.sE,
            "e_bias": self.e_bias.cpu(),
            "r": self.r, "r_layer": self.r_layer, "g": self.g, "levels": self.levels,
            "theta": self.theta, "H_kv": self.H_kv, "H_q": self.H_q, "d": self.d,
            "sinks": self.sinks, "window": self.window, "block": self.block, "slices": self.slices,
            "inv_freq": None if self.inv_freq is None else self.inv_freq.cpu(),
            "cyclic": self.cyclic,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device | str = "cuda") -> "Codec":
        dev = torch.device(device)
        d = torch.load(path, map_location="cpu", weights_only=False)
        lys = [Layer(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in row.items()}) for row in d["layers"]]
        inv = d.get("inv_freq", None)
        return cls(
            layers=lys, E_f=[x.to(dev) for x in d["E_f"]], sE=d["sE"], e_bias=d["e_bias"].to(dev),
            r=d["r"], r_layer=d["r_layer"], g=d["g"], levels=d["levels"], theta=d["theta"],
            H_kv=d["H_kv"], H_q=d["H_q"], d=d["d"], sinks=d["sinks"], window=d["window"],
            block=d["block"], slices=d["slices"], inv_freq=None if inv is None else inv.to(dev),
            cyclic=bool(d.get("cyclic", False)),
        )

    def encode_layer_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        """Accumulate layer l's folded encoder projection for [n, H_kv, d] k, v at positions pos into h [n, r]."""
        ly = self.layers[l]
        k0 = k.float() - cd.rope_offset(ly.mu, pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1)
        x = torch.cat([k0.reshape(len(k), -1), v.float().reshape(len(v), -1)], 1)
        if x.device.type == "cuda":
            fl = torch.mm(x.half(), self.E_f[l], out_dtype=torch.float32) * self.sE[l]
        else:
            fl = (x @ self.E_f[l].float()) * self.sE[l]
        if self.r_layer < self.r:
            h.index_add_(1, self.idx[l], fl)
        else:
            h.add_(fl)

    def quantize_pack(self, h: torch.Tensor) -> torch.Tensor:
        return pack(cd.quantize(h, self.levels))


class _Sentinel:
    """Marker returned from KVBitsCache.update during compressed decode so attention invokes zero-materialization decode."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        self.cache = cache
        self.layer_idx = layer_idx


class _KVBitsLayerProxy(CacheLayerMixin):
    """Minimal CacheLayerMixin adapter so Hugging Face Cache helpers (len, seq_length, crop) work cleanly."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        super().__init__()
        # The cache owns its proxies. A strong back-reference would retain every
        # batch's GPU buffers until Python next runs cyclic garbage collection.
        self.cache = weakref.proxy(cache)
        self.layer_idx = layer_idx
        self.is_initialized = True

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        pass

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any] | None = None):
        return self.cache._update_layer(key_states, value_states, self.layer_idx, cache_kwargs)

    def get_seq_length(self, cache_position: torch.Tensor | None = None) -> int:
        return self.cache._seen

    def get_max_cache_shape(self) -> int:
        return self.cache.max_len

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_length = self.cache._seen + cache_position.shape[0]
        return kv_length, 0


class KVBitsCache(Cache):
    """Drop-in Hugging Face Cache storing all layers' past KV cache as one int4 code per token + exact sinks/window."""

    def __init__(self, codec: Codec, max_len: int = 32_768, batch_size: int = 1,
                 dtype: torch.dtype = torch.bfloat16, skip_eps: float = 0.0) -> None:
        self.codec = codec
        self.max_len = max_len
        self.batch_size = batch_size
        self.dtype = dtype
        self.sinks = codec.sinks
        self.window = codec.window
        self.block = codec.block
        dev = codec.device
        L, H, d = codec.num_layers, codec.H_kv, codec.d
        self.kx = torch.zeros(L, batch_size, H, self.sinks + self.window, d, device=dev, dtype=dtype)
        self.vx = torch.zeros_like(self.kx)
        self.Zp = torch.zeros(batch_size, max_len, codec.r // 2, device=dev, dtype=torch.uint8)
        self.dec = Decoder(codec.r_layer, codec.H_q, H, d, codec.theta, max_len, dev, skip_eps=skip_eps, B=batch_size, inv_freq=codec.inv_freq) if dev.type == "cuda" else None
        self._seen = 0
        self._prefill_h: torch.Tensor | None = None
        self._prefill_n = 0
        self._prefill_row: int | None = None
        self._rope_table: torch.Tensor | None = None
        self._cur_pos = 0
        super().__init__(layers=[_KVBitsLayerProxy(self, l) for l in range(L)])

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    @property
    def compressed_tokens(self) -> int:
        """Positions per row outside the exact sinks and recent window."""
        return max(0, self._seen - self.sinks - self.window)

    def _flush_block(self, t: int) -> None:
        a = self.sinks + t % self.window
        # A short prompt can reach the ring with its first non-sink position
        # partway through a block. Only flush up to the next block boundary.
        B, blk = self.batch_size, self.block - t % self.block
        pos = torch.arange(t, t + blk, device=self.Zp.device).repeat(B)
        h = self.codec.e_bias.unsqueeze(0).expand(B * blk, -1).clone()
        for l in range(self.codec.num_layers):
            k_blk = self.kx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
            v_blk = self.vx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
            self.codec.encode_layer_into(h, l, k_blk, v_blk, pos)
        self.Zp[:, t : t + blk] = self.codec.quantize_pack(h).view(B, blk, -1)

    def _update_layer(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
                      cache_kwargs: dict[str, Any] | None = None) -> tuple[Any, Any]:
        # Expects [B, H_kv, q_len, d]
        b, _, q_len, _ = key_states.shape
        row = self._prefill_row
        expected = 1 if row is not None else self.batch_size
        assert b == expected, f"Expected batch_size={expected}, got {b}"
        p0 = self._seen
        if q_len > 1:
            assert p0 == 0, "Chunked/multi-turn prefill after decode is not yet enabled; pass q_len=1 after initial prefill"
            assert q_len <= self.max_len, f"Prompt length {q_len} exceeds max_len={self.max_len}"
            if layer_idx == 0:
                self._prefill_n = q_len
                self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(b, q_len, -1).clone()
            # Serial prefill writes directly into one row of the final cache.
            # Only the accumulator and the model activations scale with the input batch.
            start = 0 if row is None else row
            kx = self.kx[layer_idx, start : start + b]
            vx = self.vx[layer_idx, start : start + b]
            if q_len <= self.sinks + self.window:
                kx[:, :, :q_len] = key_states
                vx[:, :, :q_len] = value_states
            else:
                kx[:, :, : self.sinks] = key_states[:, :, : self.sinks]
                vx[:, :, : self.sinks] = value_states[:, :, : self.sinks]
                t = torch.arange(q_len - self.window, q_len, device=key_states.device)
                slots = self.sinks + t % self.window
                kx[:, :, slots] = key_states[:, :, q_len - self.window : q_len]
                vx[:, :, slots] = value_states[:, :, q_len - self.window : q_len]
            assert self._prefill_h is not None
            for bi in range(b):
                for i in range(0, q_len, 4096):
                    e = min(q_len, i + 4096)
                    pos = torch.arange(i, e, device=key_states.device)
                    self.codec.encode_layer_into(
                        self._prefill_h[bi, i:e], layer_idx,
                        key_states[bi, :, i:e].transpose(0, 1), value_states[bi, :, i:e].transpose(0, 1), pos,
                    )
            if layer_idx == self.codec.num_layers - 1:
                for bi in range(b):
                    for i in range(0, q_len, 4096):
                        e = min(q_len, i + 4096)
                        self.Zp[start + bi, i:e] = self.codec.quantize_pack(self._prefill_h[bi, i:e])
                self._prefill_h = None
                self._seen = q_len
            return key_states, value_states

        # Decode step (q_len == 1) at position p = p0
        p = p0
        if layer_idx == 0:
            self._cur_pos = p
            if p == self.sinks + self.window:
                # Short prompts use contiguous exact attention until the ring
                # fills. Align those slots to sinks + (position % window)
                # and encode the oldest entries before overwriting any.
                for buf in (self.kx, self.vx):
                    recent = buf[:, :, :, self.sinks:]
                    recent.copy_(recent.roll(self.sinks, dims=3))
                self._flush_block(self.sinks)
            elif p > self.sinks + self.window and p % self.block == 0:
                self._flush_block(p - self.window)
        if p < self.sinks + self.window:
            self.kx[layer_idx, :, :, p] = key_states[:, :, 0]
            self.vx[layer_idx, :, :, p] = value_states[:, :, 0]
            if layer_idx == self.codec.num_layers - 1:
                self._seen = p + 1
            return self.kx[layer_idx, :, :, : p + 1], self.vx[layer_idx, :, :, : p + 1]
        slot = self.sinks + p % self.window
        self.kx[layer_idx, :, :, slot] = key_states[:, :, 0]
        self.vx[layer_idx, :, :, slot] = value_states[:, :, 0]
        if layer_idx == self.codec.num_layers - 1:
            self._seen = p + 1
        return _Sentinel(self, layer_idx), None

    def attend(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        """Zero-materialization decode attention for q [B, H_q, 1, d] -> [B, 1, H_q, d]."""
        p = self._cur_pos
        t_hi = p - self.window + 1
        ly = self.codec.layers[layer_idx]
        B = q.shape[0]
        if self.dec is not None:
            if B == 1:
                o = self.dec(q[0, :, 0], ly, self.Zp[0], self.sinks, t_hi, self.kx[layer_idx, 0], self.vx[layer_idx, 0])
                return o.to(q.dtype).view(1, 1, self.codec.H_q, self.codec.d)
            o = self.dec(q[:, :, 0], ly, self.Zp, self.sinks, t_hi, self.kx[layer_idx], self.vx[layer_idx])
            return o.to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)
        # Batch portable code-space attention on MPS/CPU, bounding the
        # temporary unpacked slice to 64 MiB (or one row for long contexts).
        elements = (t_hi - self.sinks) * self.codec.r_layer
        rows = max(1, (16 * 1024**2) // elements)
        outs = []
        for start in range(0, B, rows):
            batch = slice(start, min(start + rows, B))
            outs.append(self._attend_torch(layer_idx, batch, q[batch, :, 0], t_hi))
        return torch.cat(outs, 0).to(q.dtype).unsqueeze(1)

    def _attend_torch(self, layer_idx: int, batch: slice, q: torch.Tensor, t_hi: int) -> torch.Tensor:
        c = self.codec
        ly = c.layers[layer_idx]
        g = c.H_q // c.H_kv
        B, n = q.size(0), t_hi - self.sinks

        def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            # One matrix per KV head, shared by every row and query group.
            x = x.reshape(B, c.H_kv, g, -1).transpose(0, 1).reshape(c.H_kv, B * g, -1)
            y = torch.bmm(x, weight.float())
            return y.view(c.H_kv, B, g, -1).transpose(0, 1).reshape(B, c.H_q, -1)

        qf = q.float()
        q_hkv = qf.reshape(B, c.H_kv, g, c.d)
        qh = project(q_hkv * ly.sK[:, None, None], ly.WK)
        # Unpack only this layer's cyclic slice in [even | odd] order.
        g2 = c.r_layer // 2 if ly.g2 < 0 else ly.g2
        b2 = c.r_layer // 2 - g2
        zp_all = self.Zp[batch, self.sinks : t_hi]
        parts = []
        if g2:
            parts.append(zp_all[..., :g2])
        if b2:
            first = min(b2, zp_all.shape[-1] - ly.s2)
            parts.append(zp_all[..., ly.s2 : ly.s2 + first])
            if first < b2:
                parts.append(zp_all[..., g2 : g2 + b2 - first])
        zp = torch.cat(parts, -1)
        z_ord = torch.cat([(zp & 15).float() * 2 - 15, (zp >> 4).float() * 2 - 15], -1)
        kvh = torch.arange(c.H_q, device=q.device) // g
        scale = 1.4426950408889634 / c.d ** 0.5
        s_code = torch.bmm(qh, z_ord.transpose(1, 2)) + (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(B, c.H_q, 1)
        # Factor q dot RoPE(mu) into per-head coefficients and position tables.
        # Avoid expanding a rotated mean for every query head at every position.
        if self._rope_table is None:
            inv = c.inv_freq
            if inv is None:
                inv = 1.0 / (c.theta ** (torch.arange(0, c.d, 2, device=q.device, dtype=torch.float32) / c.d))
            pos = torch.arange(self.sinks, self.max_len, device=q.device, dtype=torch.float32)
            angles = pos[:, None] * inv.float()
            self._rope_table = torch.cat([angles.cos(), angles.sin()], 1)
        qa, qb = (qf * scale).chunk(2, dim=-1)
        ma, mb = ly.mu.float()[kvh].chunk(2, dim=-1)
        coeff = torch.cat([qa * ma + qb * mb, qb * ma - qa * mb], -1)
        s_code = s_code + coeff @ self._rope_table[:n].T
        s_ex = (q_hkv * scale) @ self.kx[layer_idx, batch].float().transpose(-1, -2)
        s_all = torch.cat([s_code, s_ex.view(B, c.H_q, -1)], -1)
        p_all = torch.exp2(s_all - s_all.max(-1, keepdim=True).values)
        p_all = p_all / p_all.sum(-1, keepdim=True)
        p_c, p_e = p_all[..., :n], p_all[..., n:]
        oc = project(torch.bmm(p_c, z_ord), ly.WV) * ly.sV[kvh, None]
        oc = oc + p_c.sum(-1, keepdim=True) * ly.cV_f[kvh]
        oe = p_e.view(B, c.H_kv, g, -1) @ self.vx[layer_idx, batch].float()
        return oc + oe.view(B, c.H_q, c.d)


@torch.no_grad()
def serial_prefill(
    model: torch.nn.Module,
    codec: Codec,
    input_ids: torch.Tensor,
    output_tokens: int,
    dtype: torch.dtype | None = None,
    *,
    attention_mask: torch.Tensor | None = None,
) -> tuple[KVBitsCache, torch.Tensor]:
    """Prefill equal-length, unpadded prompts individually into a single decode batch.

    Returns the cache at the end of the prompts and the first greedy tokens [B, 1].
    The cache has one shared position. Pass the tokenizer's mask to detect padding.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] == 0:
        raise ValueError("Expected a nonempty [batch, length] input_ids tensor")
    batch, length = input_ids.shape
    if length <= codec.sinks + codec.window:
        raise ValueError(f"Serial prefill requires prompts longer than {codec.sinks + codec.window} tokens")
    if output_tokens < 1:
        raise ValueError("output_tokens must be positive")
    if attention_mask is not None and (attention_mask.shape != input_ids.shape or not torch.all(attention_mask == 1)):
        raise ValueError("Serial prefill requires equal-length prompts without padding")
    if model.training or input_ids.device != codec.device:
        raise ValueError("Use model.eval() and place input_ids on the codec device")
    if getattr(model.config, "_attn_implementation", None) != "kvbits":
        raise ValueError('Load the model with attn_implementation="kvbits" for compressed decode')
    if dtype is None:
        dtype = next(model.parameters()).dtype

    cache = KVBitsCache(codec, max_len=length + output_tokens, batch_size=batch, dtype=dtype)
    first = input_ids.new_empty((batch, 1))
    for row in range(batch):
        # Each independent prompt starts at position zero, including RoPE.
        cache._seen = 0
        cache._prefill_row = row
        out = model(input_ids[row : row + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        if cache.get_seq_length() != length or cache._prefill_h is not None:
            raise RuntimeError("Model did not finish populating the KVBits cache")
        first[row] = out.logits[0, -1].argmax()
        del out
    cache._prefill_row = None
    return cache, first


@torch.no_grad()
def greedy_decode(
    model: torch.nn.Module, cache: KVBitsCache, first: torch.Tensor, output_tokens: int,
) -> torch.Tensor:
    """Generate a fixed number of tokens per row, including the first token from prefill.

    All rows advance together. This benchmark loop deliberately continues past EOS.
    """
    if first.shape != (cache.batch_size, 1) or first.device != cache.codec.device:
        raise ValueError("Expected first tokens of shape [batch, 1] on the cache device")
    if output_tokens < 1 or cache.get_seq_length() + output_tokens - 1 > cache.max_len:
        raise ValueError("output_tokens must be positive and fit in the cache")
    tokens = [first]
    for _ in range(output_tokens - 1):
        out = model(tokens[-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens.append(out.logits[:, -1].argmax(dim=-1, keepdim=True))
        del out
    return torch.cat(tokens, dim=1)


_MPS_MAX_SCORES = 64 * 1024**2  # 128 MiB of bf16 scores per tile, plus softmax workspace.


def _mps_causal_prefill(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float, dropout: float,
) -> torch.Tensor:
    """Use explicit causal masks for MPS, with bounded score tiles at long lengths."""
    # On PyTorch 2.8 MPS, half-precision is_causal=True can leak future tokens.
    # Explicit masks fix that, but SDPA can still allocate quadratic workspace
    # even with a short query tile. Group the query heads and tile both products.
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    positions = torch.arange(length, device=query.device)
    block = max(1, _MPS_MAX_SCORES // (batch * heads * length))
    if length > block:
        # Release pending encoder/MLP temporaries before the first score tile.
        torch.mps.synchronize()
    out = torch.empty_like(query)
    for tile, start in enumerate(range(0, length, block)):
        end = min(start + block, length)
        rows = end - start
        # Reuse graph shapes for nearby tiles. The explicit mask still
        # excludes every position after each individual query.
        prefix = min(length, ((end + 1023) // 1024) * 1024)
        q = query[:, :, start:end].reshape(batch, kv_heads, -1, dim)
        scores = (q @ key[:, :, :prefix].transpose(-1, -2)).view(batch, heads, rows, prefix)
        scores = (scores * scaling).masked_fill(positions[:prefix] > positions[start:end, None], -torch.inf)
        probs = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
        if dropout:
            probs = F.dropout(probs, p=dropout)
        values = probs.view(batch, kv_heads, -1, prefix) @ value[:, :, :prefix]
        out[:, :, start:end] = values.view(batch, heads, rows, dim)
        del scores, probs
        if tile % 2 == 1:
            # Limit temporary buffers retained by queued Metal operations.
            torch.mps.synchronize()
    return out


def kvbits_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: Any,
    value: Any,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    if isinstance(key, _Sentinel):
        return key.cache.attend(key.layer_idx, query), None
    is_causal = query.shape[2] > 1 and attention_mask is None
    if query.device.type == "mps" and is_causal:
        o = _mps_causal_prefill(query, key, value, scaling, dropout)
        return o.transpose(1, 2).contiguous(), None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


def register_attention(name: str = "kvbits") -> None:
    ALL_ATTENTION_FUNCTIONS[name] = kvbits_attention_forward
