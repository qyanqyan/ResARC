from __future__ import annotations

import math
import struct
from typing import Sequence, Tuple

import numpy as np
import torch

RANS_PRECISION = 16
RANS_TOTAL = 1 << RANS_PRECISION
RANS_L = 1 << 23


def _zigzag_encode(value: int) -> int:
    return (value << 1) ^ (value >> 63)


def _zigzag_decode(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _write_varint(value: int, out: bytearray) -> None:
    if value < 0:
        raise ValueError("varint value must be non-negative")
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _read_varint(data: bytes, pos: int) -> Tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint stream")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint is too long")


def probabilities_to_quantized_cdf(
    probabilities: np.ndarray, precision: int = RANS_PRECISION
) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size < 2:
        raise ValueError("at least two symbols are required")
    if not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("invalid probabilities")
    total_prob = float(probs.sum())
    if total_prob <= 0:
        probs = np.ones_like(probs) / float(probs.size)
    else:
        probs = probs / total_prob

    target = 1 << int(precision)
    if probs.size > target:
        raise ValueError("too many symbols for selected precision")

    scaled = probs * float(target)
    freqs = np.floor(scaled).astype(np.int64)
    freqs = np.maximum(freqs, 1)
    diff = int(target - int(freqs.sum()))
    fractions = scaled - np.floor(scaled)

    if diff > 0:
        order = np.argsort(-fractions)
        for idx in order[:diff]:
            freqs[idx] += 1
    elif diff < 0:
        need = -diff
        order = np.argsort(fractions)
        cursor = 0
        while need > 0:
            if cursor >= order.size:
                order = np.argsort(-freqs)
                cursor = 0
            idx = int(order[cursor])
            cursor += 1
            removable = int(freqs[idx] - 1)
            if removable <= 0:
                continue
            amount = min(removable, need)
            freqs[idx] -= amount
            need -= amount

    if int(freqs.sum()) != target or np.any(freqs <= 0):
        raise RuntimeError("failed to build a valid quantized PMF")
    cdf = np.zeros(freqs.size + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(freqs)
    if int(cdf[-1]) != target or np.any(np.diff(cdf) <= 0):
        raise RuntimeError("invalid quantized CDF")
    return cdf.astype(np.int32)


class IndexedRansCodec:
    _HEADER = struct.Struct("<II")

    @staticmethod
    def _encode_codes(codes: np.ndarray, indexes: np.ndarray, cdfs: np.ndarray) -> bytes:
        state = int(RANS_L)
        renorm = bytearray()
        for pos in range(int(codes.size) - 1, -1, -1):
            code = int(codes[pos])
            row = cdfs[int(indexes[pos])]
            start = int(row[code])
            freq = int(row[code + 1] - row[code])
            if freq <= 0:
                raise ValueError(f"zero rANS frequency for code={code}")
            x_max = ((RANS_L >> RANS_PRECISION) << 8) * freq
            while state >= x_max:
                renorm.append(state & 0xFF)
                state >>= 8
            state = ((state // freq) << RANS_PRECISION) + (state % freq) + start
        if state >= (1 << 32):
            raise OverflowError(f"final rANS state does not fit uint32: {state}")
        return struct.pack("<I", state) + bytes(reversed(renorm))

    @staticmethod
    def _decode_codes(stream: bytes, indexes: np.ndarray, cdfs: np.ndarray) -> np.ndarray:
        if len(stream) < 4:
            raise ValueError("truncated rANS stream")
        state = int(struct.unpack("<I", stream[:4])[0])
        cursor = 4
        mask = RANS_TOTAL - 1
        output = np.empty(indexes.size, dtype=np.int32)
        for pos in range(int(indexes.size)):
            row = cdfs[int(indexes[pos])]
            cumulative = state & mask
            code = int(np.searchsorted(row, cumulative, side="right") - 1)
            if code < 0 or code >= row.size - 1:
                raise ValueError(f"rANS CDF lookup failed: cumulative={cumulative}, code={code}")
            start = int(row[code])
            freq = int(row[code + 1] - row[code])
            state = freq * (state >> RANS_PRECISION) + cumulative - start
            while state < RANS_L:
                if cursor >= len(stream):
                    raise ValueError("truncated rANS renormalization bytes")
                state = (state << 8) | int(stream[cursor])
                cursor += 1
            output[pos] = code
        if cursor != len(stream):
            raise ValueError(f"unused rANS bytes: consumed={cursor}, total={len(stream)}")
        return output

    @classmethod
    def encode(
        cls,
        symbols: torch.Tensor,
        indexes: torch.Tensor,
        cdfs: np.ndarray,
        support: int,
    ) -> bytes:
        symbols_np = symbols.detach().to(torch.int64).contiguous().view(-1).cpu().numpy()
        indexes_np = indexes.detach().to(torch.int64).contiguous().view(-1).cpu().numpy()
        if symbols_np.size != indexes_np.size:
            raise ValueError("symbols/indexes size mismatch")
        if indexes_np.size and (indexes_np.min() < 0 or indexes_np.max() >= cdfs.shape[0]):
            raise ValueError("CDF index outside table")

        escape_code = 2 * int(support) + 1
        codes = np.empty(symbols_np.size, dtype=np.int32)
        overflow = bytearray()
        for i, value_np in enumerate(symbols_np):
            value = int(value_np)
            if -support <= value <= support:
                codes[i] = value + support
            else:
                codes[i] = escape_code
                _write_varint(_zigzag_encode(value), overflow)
        rans = cls._encode_codes(codes, indexes_np, cdfs)
        return cls._HEADER.pack(len(rans), len(overflow)) + rans + bytes(overflow)

    @classmethod
    def decode(
        cls,
        stream: bytes,
        indexes: torch.Tensor,
        cdfs: np.ndarray,
        support: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if len(stream) < cls._HEADER.size:
            raise ValueError("truncated indexed-rANS stream header")
        rans_len, overflow_len = cls._HEADER.unpack(stream[: cls._HEADER.size])
        expected = cls._HEADER.size + int(rans_len) + int(overflow_len)
        if expected != len(stream):
            raise ValueError(
                f"indexed-rANS stream length mismatch: expected={expected}, got={len(stream)}"
            )
        rans = stream[cls._HEADER.size : cls._HEADER.size + rans_len]
        overflow = stream[cls._HEADER.size + rans_len :]
        indexes_np = indexes.detach().to(torch.int64).contiguous().view(-1).cpu().numpy()
        codes = cls._decode_codes(rans, indexes_np, cdfs)
        escape_code = 2 * int(support) + 1
        values = np.empty(codes.size, dtype=np.int32)
        cursor = 0
        for i, code_np in enumerate(codes):
            code = int(code_np)
            if code == escape_code:
                raw, cursor = _read_varint(overflow, cursor)
                values[i] = _zigzag_decode(raw)
            else:
                values[i] = code - support
        if cursor != len(overflow):
            raise ValueError(f"unused overflow bytes: consumed={cursor}, total={len(overflow)}")
        return torch.from_numpy(values).reshape(indexes.shape).to(device=device, dtype=dtype)

    @classmethod
    def begin_decode(
        cls,
        stream: bytes,
        cdfs: np.ndarray,
        support: int,
    ) -> "IndexedRansStreamDecoder":
        return IndexedRansStreamDecoder(
            stream=stream,
            cdfs=cdfs,
            support=int(support),
        )


class IndexedRansStreamDecoder:
    def __init__(self, *, stream: bytes, cdfs: np.ndarray, support: int) -> None:
        if len(stream) < IndexedRansCodec._HEADER.size:
            raise ValueError("truncated indexed-rANS stream header")
        rans_len, overflow_len = IndexedRansCodec._HEADER.unpack(
            stream[: IndexedRansCodec._HEADER.size]
        )
        expected = IndexedRansCodec._HEADER.size + int(rans_len) + int(overflow_len)
        if expected != len(stream):
            raise ValueError(
                f"indexed-rANS stream length mismatch: expected={expected}, got={len(stream)}"
            )
        rans = stream[IndexedRansCodec._HEADER.size : IndexedRansCodec._HEADER.size + int(rans_len)]
        if len(rans) < 4:
            raise ValueError("truncated rANS stream")
        self._state = int(struct.unpack("<I", rans[:4])[0])
        self._rans = rans
        self._rans_cursor = 4
        self._overflow = stream[IndexedRansCodec._HEADER.size + int(rans_len) :]
        self._overflow_cursor = 0
        self._cdfs = cdfs
        self._support = int(support)
        self._finished = False

    def decode(
        self,
        indexes: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self._finished:
            raise RuntimeError("cannot decode after indexed-rANS stream finish")
        indexes_np = indexes.detach().to(torch.int64).contiguous().view(-1).cpu().numpy()
        if indexes_np.size and (indexes_np.min() < 0 or indexes_np.max() >= self._cdfs.shape[0]):
            raise ValueError("CDF index outside table")
        values = np.empty(indexes_np.size, dtype=np.int32)
        mask = RANS_TOTAL - 1
        escape_code = 2 * self._support + 1
        for position in range(int(indexes_np.size)):
            row = self._cdfs[int(indexes_np[position])]
            cumulative = self._state & mask
            code = int(np.searchsorted(row, cumulative, side="right") - 1)
            if code < 0 or code >= row.size - 1:
                raise ValueError(f"rANS CDF lookup failed: cumulative={cumulative}, code={code}")
            start = int(row[code])
            frequency = int(row[code + 1] - row[code])
            self._state = frequency * (self._state >> RANS_PRECISION) + cumulative - start
            while self._state < RANS_L:
                if self._rans_cursor >= len(self._rans):
                    raise ValueError("truncated rANS renormalization bytes")
                self._state = (self._state << 8) | int(self._rans[self._rans_cursor])
                self._rans_cursor += 1
            if code == escape_code:
                raw, self._overflow_cursor = _read_varint(self._overflow, self._overflow_cursor)
                values[position] = _zigzag_decode(raw)
            else:
                values[position] = code - self._support
        return (
            torch.from_numpy(values)
            .reshape(indexes.shape)
            .to(
                device=indexes.device,
                dtype=dtype,
            )
        )

    def finish(self) -> None:
        if self._finished:
            raise RuntimeError("indexed-rANS stream already finished")
        if self._rans_cursor != len(self._rans):
            raise ValueError(
                f"unused rANS bytes: consumed={self._rans_cursor}, total={len(self._rans)}"
            )
        if self._overflow_cursor != len(self._overflow):
            raise ValueError(
                "unused overflow bytes: "
                f"consumed={self._overflow_cursor}, total={len(self._overflow)}"
            )
        self._finished = True


class LaplaceEntropyModel:
    def __init__(
        self,
        support: int = 127,
        scale_min: float = 0.01,
        scale_max: float = 64.0,
        scale_levels: int = 256,
    ) -> None:
        self.support = int(support)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.scale_levels = int(scale_levels)
        self.log_scale_min = math.log(self.scale_min)
        self.log_scale_max = math.log(self.scale_max)
        self.log_scale_step = (self.log_scale_max - self.log_scale_min) / float(
            self.scale_levels - 1
        )
        self.scale_table = torch.exp(
            torch.linspace(self.log_scale_min, self.log_scale_max, self.scale_levels)
        )
        self._cdf: np.ndarray | None = None

    @staticmethod
    def likelihood(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        values_f = values.float()
        scales_f = scales.float().clamp(1e-5, 1e5)
        distribution = torch.distributions.laplace.Laplace(torch.zeros_like(scales_f), scales_f)
        return (distribution.cdf(values_f + 0.5) - distribution.cdf(values_f - 0.5)).clamp_min(1e-9)

    def build_indexes(self, scales: torch.Tensor) -> torch.Tensor:
        scales_f = scales.float().clamp_min(1e-5)
        indexes = (torch.log(scales_f) - self.log_scale_min) / self.log_scale_step
        return indexes.clamp(0, self.scale_levels - 1).round().to(torch.int64)

    @torch.no_grad()
    def update(self) -> None:
        values = torch.arange(-self.support, self.support + 1, dtype=torch.float32)
        tables = []
        for scale in self.scale_table:
            distribution = torch.distributions.laplace.Laplace(torch.tensor(0.0), scale)
            regular = distribution.cdf(values + 0.5) - distribution.cdf(values - 0.5)
            escape = distribution.cdf(torch.tensor(-self.support - 0.5)) + (
                1.0 - distribution.cdf(torch.tensor(self.support + 0.5))
            )
            probs = torch.cat((regular, escape.view(1)), dim=0).numpy()
            tables.append(probabilities_to_quantized_cdf(probs))
        self._cdf = np.stack(tables, axis=0)

    def _require_cdf(self) -> np.ndarray:
        if self._cdf is None:
            raise RuntimeError("LaplaceEntropyModel.update() must be called before actual coding")
        return self._cdf

    def encode(self, values: torch.Tensor, scales: torch.Tensor) -> bytes:
        indexes = self.build_indexes(scales)
        return IndexedRansCodec.encode(values, indexes, self._require_cdf(), self.support)

    def decode(self, stream: bytes, scales: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        indexes = self.build_indexes(scales)
        return IndexedRansCodec.decode(
            stream,
            indexes,
            self._require_cdf(),
            self.support,
            device=scales.device,
            dtype=dtype,
        )

    def encode_many(
        self,
        symbols: Sequence[torch.Tensor],
        scales: Sequence[torch.Tensor],
    ) -> bytes:
        if len(symbols) != len(scales) or not symbols:
            raise ValueError("encode_many requires matching non-empty pass lists")
        flat_symbols = []
        flat_indexes = []
        for pass_symbols, pass_scales in zip(symbols, scales):
            if pass_symbols.shape != pass_scales.shape:
                raise ValueError("symbols/scales pass shape mismatch")
            flat_symbols.append(pass_symbols.contiguous().view(-1))
            flat_indexes.append(self.build_indexes(pass_scales).contiguous().view(-1))
        return IndexedRansCodec.encode(
            torch.cat(flat_symbols),
            torch.cat(flat_indexes),
            self._require_cdf(),
            self.support,
        )

    def begin_decode(self, stream: bytes) -> IndexedRansStreamDecoder:
        return IndexedRansCodec.begin_decode(
            stream,
            self._require_cdf(),
            self.support,
        )


def bits_from_likelihood(likelihood: torch.Tensor) -> torch.Tensor:
    return -torch.log2(likelihood.float().clamp_min(1e-9))
