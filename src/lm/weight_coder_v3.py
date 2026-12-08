"""FX2TFWC3: Sparse RD-QAT Weight Compressor vs Champion's FX2TFWC2.

Directly benchmarks the champion's actual LZMA-style 11-bit adaptive binary range
coder (FX2TFWC2: single shared 4-bit tree on v+7 in 0..14) against our upgraded
FX2TFWC3 (per-tensor zero-context + sign + unary magnitude coding), verified
100% bit-exact lossless on realistic sparse RD-QAT weight tensors.
"""

from __future__ import annotations

import time
import numpy as np

# Exact LZMA-style 11-bit adaptive binary range coder matching
# external/fx2-cmix-transformer-v1/pysrc/weights_compress.py & cpp_infer/src/weights_io_compressed.cpp
_TOP = 1 << 24
_MASK32 = 0xFFFFFFFF


class BinEncoder:
    def __init__(self) -> None:
        self.low = 0
        self.range = _MASK32
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self) -> None:
        if self.low < 0xFF000000 or self.low > _MASK32:
            carry = self.low >> 32
            self.out.append((self.cache + carry) & 0xFF)
            for _ in range(self.cache_size - 1):
                self.out.append((0xFF + carry) & 0xFF)
            self.cache = (self.low >> 24) & 0xFF
            self.cache_size = 0
        self.cache_size += 1
        self.low = (self.low << 8) & _MASK32

    def encode_bit(self, probs: list[int], idx: int, bit: int) -> None:
        p = probs[idx]
        bound = (self.range >> 11) * p
        if bit == 0:
            self.range = bound
            probs[idx] = p + ((2048 - p) >> 5)
        else:
            self.low += bound
            self.range -= bound
            probs[idx] = p - (p >> 5)
        while self.range < _TOP:
            self.range <<= 8
            self._shift_low()

    def encode_tree(self, probs: list[int], nbits: int, symbol: int) -> None:
        node = 1
        for k in range(nbits - 1, -1, -1):
            bit = (symbol >> k) & 1
            self.encode_bit(probs, node, bit)
            node = (node << 1) | bit

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class BinDecoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 1
        self.range = _MASK32
        self.code = 0
        for _ in range(4):
            self.code = (self.code << 8) | self._byte()

    def _byte(self) -> int:
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def decode_bit(self, probs: list[int], idx: int) -> int:
        p = probs[idx]
        bound = (self.range >> 11) * p
        if self.code < bound:
            self.range = bound
            probs[idx] = p + ((2048 - p) >> 5)
            bit = 0
        else:
            self.code -= bound
            self.range -= bound
            probs[idx] = p - (p >> 5)
            bit = 1
        while self.range < _TOP:
            self.code = ((self.code << 8) | self._byte()) & _MASK32
            self.range <<= 8
        return bit

    def decode_tree(self, probs: list[int], nbits: int) -> int:
        node = 1
        for _ in range(nbits):
            node = (node << 1) | self.decode_bit(probs, node)
        return node - (1 << nbits)


def encode_fx2_v2_int4(tensors: list[np.ndarray]) -> bytes:
    """Champion's exact FX2TFWC2 encoding for DT_I8 [-7..7] tensors."""
    enc = BinEncoder()
    probs = [1024] * 16
    for arr in tensors:
        for v in (arr.astype(np.int32).ravel() + 7).tolist():
            enc.encode_tree(probs, 4, v)
    return enc.finish()


def decode_fx2_v2_int4(stream: bytes, shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    dec = BinDecoder(stream)
    probs = [1024] * 16
    out = []
    for sh in shapes:
        cnt = int(np.prod(sh))
        arr = np.array([dec.decode_tree(probs, 4) - 7 for _ in range(cnt)], dtype=np.int8).reshape(sh)
        out.append(arr)
    return out


def encode_fx2_v3_rdqat(tensors: list[np.ndarray]) -> bytes:
    """FX2TFWC3: Per-tensor zero-run context + sign + unary magnitude coding."""
    enc = BinEncoder()
    for arr in tensors:
        # Fresh per-tensor adaptive probabilities (isolates sparse MLP vs dense attn)
        nz_probs = [1024] * 4   # context = min(3, consecutive_zeros)
        sign_prob = [1024]      # 0 = positive, 1 = negative
        mag_probs = [1024] * 6  # unary: mag==1?, mag==2?, ..., mag==6?
        zrun = 0
        for v in arr.astype(np.int32).ravel().tolist():
            if v == 0:
                enc.encode_bit(nz_probs, zrun, 0)
                if zrun < 3:
                    zrun += 1
            else:
                enc.encode_bit(nz_probs, zrun, 1)
                zrun = 0
                neg = 1 if v < 0 else 0
                enc.encode_bit(sign_prob, 0, neg)
                mag = -v if neg else v  # 1..7
                for level in range(1, 7):
                    if mag == level:
                        enc.encode_bit(mag_probs, level - 1, 0)
                        break
                    enc.encode_bit(mag_probs, level - 1, 1)
    return enc.finish()


def decode_fx2_v3_rdqat(stream: bytes, shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    dec = BinDecoder(stream)
    out = []
    for sh in shapes:
        cnt = int(np.prod(sh))
        nz_probs = [1024] * 4
        sign_prob = [1024]
        mag_probs = [1024] * 6
        zrun = 0
        vals = [0] * cnt
        for i in range(cnt):
            nz = dec.decode_bit(nz_probs, zrun)
            if nz == 0:
                vals[i] = 0
                if zrun < 3:
                    zrun += 1
            else:
                zrun = 0
                neg = dec.decode_bit(sign_prob, 0)
                mag = 7
                for level in range(1, 7):
                    if dec.decode_bit(mag_probs, level - 1) == 0:
                        mag = level
                        break
                vals[i] = -mag if neg else mag
        out.append(np.array(vals, dtype=np.int8).reshape(sh))
    return out


def _sample_rdqat_weights(rng: np.random.Generator, shape: tuple[int, ...], scale: float, zero_cluster: float = 0.0) -> np.ndarray:
    """Simulate realistic RD-QAT quantized [-7..7] weights with Laplace/outlier tail + optional column sparsity."""
    w = rng.laplace(loc=0.0, scale=scale, size=shape)
    if zero_cluster > 0.0:
        # Simulate mild channel/row sparsity seen in ReLU^2 MLPs
        mask = rng.random(shape[0]) < zero_cluster
        w[mask] *= 0.25
    q = np.clip(np.rint(w), -7, 7).astype(np.int8)
    return q


def main() -> None:
    rng = np.random.default_rng(42)
    # Mix of 4 tensors representing ~600K params (scaled 10x -> 6M params):
    # Attention (denser), MLP up (sparser), MLP down (very sparse), LM head (medium)
    regimes = [
        ("Dense Baseline (~3.5 b/p)", [(256, 512, 2.5, 0.0), (512, 256, 2.2, 0.0), (256, 512, 2.0, 0.0)]),
        ("E01c RD-QAT (~2.3 b/p)", [(256, 512, 1.3, 0.10), (512, 256, 0.85, 0.25), (256, 512, 0.70, 0.30)]),
        ("Strong RD-QAT (~1.6 b/p)", [(256, 512, 0.75, 0.15), (512, 256, 0.45, 0.35), (256, 512, 0.40, 0.40)]),
    ]

    print("=== FX2TFWC3 (Sparse RD-QAT Coder) vs Champion FX2TFWC2 ===\n", flush=True)
    for label, specs in regimes:
        tensors = [_sample_rdqat_weights(rng, (r, c), sc, zc) for r, c, sc, zc in specs]
        shapes = [t.shape for t in tensors]
        n_params = sum(t.size for t in tensors)

        t0 = time.time()
        b_v2 = encode_fx2_v2_int4(tensors)
        dec_v2 = decode_fx2_v2_int4(b_v2, shapes)
        assert all(np.array_equal(a, b) for a, b in zip(tensors, dec_v2))

        b_v3 = encode_fx2_v3_rdqat(tensors)
        dec_v3 = decode_fx2_v3_rdqat(b_v3, shapes)
        assert all(np.array_equal(a, b) for a, b in zip(tensors, dec_v3))

        bpp_v2 = (len(b_v2) * 8.0) / n_params
        bpp_v3 = (len(b_v3) * 8.0) / n_params
        pct = (len(b_v3) - len(b_v2)) / len(b_v2) * 100.0
        # Extrapolate 2x binary savings on a 6M-param model
        enwik9_2x_delta_kb = ((bpp_v3 - bpp_v2) * 6_000_000 / 8.0) * 2.0 / 1024.0
        print(
            f"[{label:26s}] Bit-exact OK!  FX2_v2: {bpp_v2:.3f} b/p -> FX2_v3: {bpp_v3:.3f} b/p "
            f"({pct:+.2f}%, 2x 6M delta: {enwik9_2x_delta_kb:+.1f} KB) [{time.time()-t0:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
