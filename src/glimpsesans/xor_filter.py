from __future__ import annotations

import math
import random
import string
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from glimpsesans.spec import LATIN_EXT_A_EXCLUDED_NON_GEIST

NER_PRIMES: Tuple[int, ...] = (199, 211, 193, 223, 191, 227)
NER_MULTS: Tuple[int, ...] = (31, 37, 41, 43, 47, 53)
NER_PARTITION_SIZES: Tuple[int, int, int] = (
    NER_PRIMES[0] * NER_PRIMES[1],
    NER_PRIMES[2] * NER_PRIMES[3],
    NER_PRIMES[4] * NER_PRIMES[5],
)

UNIGRAM_HI_BITS: int = 6
UNIGRAM_LO_BITS: int = 5
UNIGRAM_XLC_BITS: int = 4
UNIGRAM_NUM_CLASSES: int = 16

BIGRAM_HI_BITS: int = 6
BIGRAM_LO_BITS: int = 5
BIGRAM_XLC_BITS: int = 4
BIGRAM_PAYLOAD_BITS: int = BIGRAM_HI_BITS + BIGRAM_LO_BITS + BIGRAM_XLC_BITS
BIGRAM_NUM_CLASSES: int = 16
BIGRAM_MAX_HUB_DEGREE: int = 300

FP_BITS_HI: int = 2
FP_MASK_HI: int = (1 << FP_BITS_HI) - 1
FP_BITS_XLC: int = 2
FP_MASK_XLC: int = (1 << FP_BITS_XLC) - 1

_PREFERRED_MULTS: Tuple[int, ...] = (31, 37, 41, 43, 29, 23, 19, 17, 13, 11, 7, 5, 3)

_LATIN1_FOLD_MAP: Dict[int, str] = {
    0x00C0: "a", 0x00C1: "a", 0x00C2: "a", 0x00C3: "a", 0x00C4: "a", 0x00C5: "a",
    0x00C6: "a", 0x00C7: "c",
    0x00C8: "e", 0x00C9: "e", 0x00CA: "e", 0x00CB: "e",
    0x00CC: "i", 0x00CD: "i", 0x00CE: "i", 0x00CF: "i",
    0x00D0: "d", 0x00D1: "n",
    0x00D2: "o", 0x00D3: "o", 0x00D4: "o", 0x00D5: "o", 0x00D6: "o",
    0x00D8: "o",
    0x00D9: "u", 0x00DA: "u", 0x00DB: "u", 0x00DC: "u",
    0x00DD: "y", 0x00DE: "t",
    0x00DF: "s",
    0x00E0: "a", 0x00E1: "a", 0x00E2: "a", 0x00E3: "a", 0x00E4: "a", 0x00E5: "a",
    0x00E6: "a", 0x00E7: "c",
    0x00E8: "e", 0x00E9: "e", 0x00EA: "e", 0x00EB: "e",
    0x00EC: "i", 0x00ED: "i", 0x00EE: "i", 0x00EF: "i",
    0x00F0: "d", 0x00F1: "n",
    0x00F2: "o", 0x00F3: "o", 0x00F4: "o", 0x00F5: "o", 0x00F6: "o",
    0x00F8: "o",
    0x00F9: "u", 0x00FA: "u", 0x00FB: "u", 0x00FC: "u",
    0x00FD: "y", 0x00FE: "t", 0x00FF: "y",
}

_LATIN_EXT_A_EXPLICIT: Dict[int, str] = {
    0x0110: "d", 0x0111: "d",
    0x0126: "h", 0x0127: "h",
    0x0131: "i",
    0x0132: "i", 0x0133: "i",
    0x0141: "l", 0x0142: "l",
    0x014A: "n", 0x014B: "n",
    0x0152: "o", 0x0153: "o",
    0x0166: "t", 0x0167: "t",
}

_LATIN_EXT_A_EXCLUDED_SET = frozenset(LATIN_EXT_A_EXCLUDED_NON_GEIST)


def _build_latin_ext_a_fold_map() -> Dict[int, str]:
    table: Dict[int, str] = {}
    for codepoint in range(0x0100, 0x0180):
        if codepoint in _LATIN_EXT_A_EXCLUDED_SET:
            continue
        if codepoint in _LATIN_EXT_A_EXPLICIT:
            table[codepoint] = _LATIN_EXT_A_EXPLICIT[codepoint]
            continue
        decomposed = unicodedata.normalize("NFKD", chr(codepoint))
        ascii_letters = [ch for ch in decomposed if ch.isascii() and ch.isalpha()]
        if len(ascii_letters) != 1:
            raise RuntimeError(f"Expected 1:1 NFKD fold for U+{codepoint:04X}, got {ascii_letters!r}")
        table[codepoint] = ascii_letters[0].lower()
    return table


LATIN_ALL_FOLD_MAP: Dict[int, str] = {**_LATIN1_FOLD_MAP, **_build_latin_ext_a_fold_map()}
LATIN_ALL_CASE_MAP: Dict[int, str] = {
    codepoint: (folded.upper() if chr(codepoint).isupper() else folded)
    for codepoint, folded in LATIN_ALL_FOLD_MAP.items()
}

_LATIN_ALL_LOWER_TRANS = str.maketrans(LATIN_ALL_FOLD_MAP)
_LATIN_ALL_CASE_TRANS = str.maketrans(LATIN_ALL_CASE_MAP)


def fold_latin_alpha(text: str) -> str:
    if text.isascii():
        return text.lower()
    return text.translate(_LATIN_ALL_LOWER_TRANS).lower()


def fold_latin_keep_case(text: str) -> str:
    if text.isascii():
        return text
    return text.translate(_LATIN_ALL_CASE_TRANS)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


_CANDIDATE_PRIMES: Tuple[int, ...] = tuple(n for n in range(5, 251) if _is_prime(n))


def select_xor_primes(num_keys: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    target = max(int(math.ceil(num_keys * 1.28)), 256)
    part_target = max(int(math.ceil(target / 3.0)), 91)
    pairs: List[Tuple[int, int, int, int]] = []
    n_p = len(_CANDIDATE_PRIMES)
    for i in range(n_p):
        a = _CANDIDATE_PRIMES[i]
        for j in range(i + 1, n_p):
            b = _CANDIDATE_PRIMES[j]
            prod = a * b
            if prod >= part_target:
                pairs.append((prod, b - a, a, b))
    pairs.sort(key=lambda t: (t[0] - part_target) + t[1] * max(1, part_target // 64))

    chosen_pairs: Optional[List[Tuple[int, int]]] = None
    best_score: Optional[Tuple[int, int, int]] = None
    top_pairs = pairs[:28]
    for i0 in range(len(top_pairs)):
        p0_prod, p0_diff, a0, b0 = top_pairs[i0]
        s0 = {a0, b0}
        for i1 in range(i0 + 1, len(top_pairs)):
            p1_prod, p1_diff, a1, b1 = top_pairs[i1]
            if a1 in s0 or b1 in s0:
                continue
            s1 = s0 | {a1, b1}
            for i2 in range(i1 + 1, len(top_pairs)):
                p2_prod, p2_diff, a2, b2 = top_pairs[i2]
                if a2 in s1 or b2 in s1:
                    continue
                max_prod = max(p0_prod, p1_prod, p2_prod)
                tot_prod = p0_prod + p1_prod + p2_prod
                tot_diff = p0_diff + p1_diff + p2_diff
                score = (tot_prod + tot_diff * max(1, part_target // 64), max_prod, tot_diff)
                if best_score is None or score < best_score:
                    best_score = score
                    chosen_pairs = [(a0, b0), (a1, b1), (a2, b2)]

    if chosen_pairs is None:
        used_p: set[int] = set()
        chosen_pairs = []
        for _, _, a, b in pairs:
            if a in used_p or b in used_p:
                continue
            chosen_pairs.append((a, b))
            used_p.add(a)
            used_p.add(b)
            if len(chosen_pairs) == 3:
                break
    if len(chosen_pairs) != 3:
        raise RuntimeError(f"Unable to select 6 distinct primes < 251 for num_keys={num_keys}")

    primes = tuple(p for pair in chosen_pairs for p in pair)
    mults_list: List[int] = []
    used_m: set[int] = set()
    for p in primes:
        chosen_m: Optional[int] = None
        for cand in _PREFERRED_MULTS:
            if 1 < cand < p and cand % p != 0 and cand not in used_m:
                chosen_m = cand
                break
        if chosen_m is None:
            for cand in _PREFERRED_MULTS:
                if 1 < cand < p and cand % p != 0:
                    chosen_m = cand
                    break
        if chosen_m is None:
            for cand in range(3, p, 2):
                if cand % p != 0:
                    chosen_m = cand
                    break
        if chosen_m is None:
            chosen_m = 2
        mults_list.append(chosen_m)
        used_m.add(chosen_m)
    return primes, tuple(mults_list)


def partition_sizes_from_primes(primes: Sequence[int]) -> List[int]:
    if len(primes) != 6:
        raise ValueError(f"Expected 6 primes, got {len(primes)}")
    return [
        int(primes[0]) * int(primes[1]),
        int(primes[2]) * int(primes[3]),
        int(primes[4]) * int(primes[5]),
    ]


def compute_hashes(
    word: str,
    seeds: Sequence[int],
    primes: Sequence[int] = NER_PRIMES,
    mults: Sequence[int] = NER_MULTS,
) -> List[int]:
    folded = fold_latin_alpha(word)
    p0, p1, p2, p3, p4, p5 = primes
    h0 = seeds[0] % p0
    h1 = seeds[1] % p1
    h2 = seeds[2] % p2
    h3 = seeds[3] % p3
    h4 = seeds[4] % p4
    h5 = seeds[5] % p5
    m0, m1, m2, m3, m4, m5 = mults
    for ch in folded:
        val = ord(ch) - 96
        if val < 1 or val > 26:
            raise ValueError(f"Non-ASCII letter {ch!r} in word {word!r}")
        h0 = (m0 * h0 + val) % p0
        h1 = (m1 * h1 + val) % p1
        h2 = (m2 * h2 + val) % p2
        h3 = (m3 * h3 + val) % p3
        h4 = (m4 * h4 + val) % p4
        h5 = (m5 * h5 + val) % p5
    return [h0, h1, h2, h3, h4, h5]


def _peel_three_hypergraph(
    edge_count: int,
    node_count: int,
    edge_node0: List[int],
    edge_node1: List[int],
    edge_node2: List[int],
    allow_cycle_drop: bool = False,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    degree = [0] * node_count
    xor_edges = [0] * node_count
    for edge_id in range(edge_count):
        n0 = edge_node0[edge_id]
        n1 = edge_node1[edge_id]
        n2 = edge_node2[edge_id]
        degree[n0] += 1
        degree[n1] += 1
        degree[n2] += 1
        xor_edges[n0] ^= edge_id
        xor_edges[n1] ^= edge_id
        xor_edges[n2] ^= edge_id

    queue = deque(node for node in range(node_count) if degree[node] == 1)
    stack: List[Tuple[int, int]] = []
    removed = [False] * edge_count
    dropped: List[int] = []
    drop_cursor = edge_count - 1

    while True:
        while queue:
            node = queue.popleft()
            if degree[node] != 1:
                continue
            edge_id = xor_edges[node]
            if removed[edge_id]:
                continue
            removed[edge_id] = True
            stack.append((edge_id, node))
            for neighbor in (edge_node0[edge_id], edge_node1[edge_id], edge_node2[edge_id]):
                degree[neighbor] -= 1
                xor_edges[neighbor] ^= edge_id
                if degree[neighbor] == 1:
                    queue.append(neighbor)

        if not allow_cycle_drop or len(stack) + len(dropped) == edge_count:
            break

        while drop_cursor >= 0 and removed[drop_cursor]:
            drop_cursor -= 1
        if drop_cursor < 0:
            break
        edge_id = drop_cursor
        drop_cursor -= 1
        removed[edge_id] = True
        dropped.append(edge_id)
        for neighbor in (edge_node0[edge_id], edge_node1[edge_id], edge_node2[edge_id]):
            degree[neighbor] -= 1
            xor_edges[neighbor] ^= edge_id
            if degree[neighbor] == 1:
                queue.append(neighbor)

    return stack, dropped


@dataclass
class XorBloomierFilter:
    primes: List[int]
    mults: List[int]
    seeds: List[int]
    partition_sizes: List[int]
    partition_size: int
    lut1: List[int]
    lut2: List[int]
    lut3: List[int]
    class_names: List[str]
    num_keys: int = 0
    attempt_used: int = 1
    payload_bits: int = UNIGRAM_HI_BITS + UNIGRAM_LO_BITS
    hi_bits: int = UNIGRAM_HI_BITS
    lo_bits: int = UNIGRAM_LO_BITS
    xlc_bits: int = 0
    num_classes: int = UNIGRAM_NUM_CLASSES

    def _raw_decode(self, word: str) -> Tuple[int, int, int, List[int]] | None:
        folded = fold_latin_alpha(word)
        if not folded or not folded.isascii() or not folded.isalpha():
            return None
        hashes = compute_hashes(folded, self.seeds, primes=self.primes, mults=self.mults)
        idx1 = hashes[0] * self.primes[1] + hashes[1]
        idx2 = hashes[2] * self.primes[3] + hashes[3]
        idx3 = hashes[4] * self.primes[5] + hashes[5]
        value = self.lut1[idx1] ^ self.lut2[idx2] ^ self.lut3[idx3]
        hi_mask = (1 << self.hi_bits) - 1
        lo_mask = (1 << self.lo_bits) - 1
        xlc_mask = (1 << self.xlc_bits) - 1
        hi = (value >> (self.lo_bits + self.xlc_bits)) & hi_mask
        lo = (value >> self.xlc_bits) & lo_mask
        xlc = value & xlc_mask
        return hi, lo, xlc, hashes

    def query(self, word: str) -> int:
        decoded = self._raw_decode(word)
        if decoded is None:
            return 0
        hi, lo, xlc, hashes = decoded
        lo_mask = (1 << self.lo_bits) - 1
        if (hi & FP_MASK_HI) != (hashes[0] & FP_MASK_HI) or lo != (hashes[1] & lo_mask):
            return 0
        if self.xlc_bits > 0 and (xlc & FP_MASK_XLC) != (hashes[2] & FP_MASK_XLC):
            return 0
        return hi >> FP_BITS_HI

    def query_with_purity(self, word: str) -> Tuple[int, int]:
        decoded = self._raw_decode(word)
        if decoded is None:
            return 0, 0
        hi, lo, xlc, hashes = decoded
        lo_mask = (1 << self.lo_bits) - 1
        if (hi & FP_MASK_HI) != (hashes[0] & FP_MASK_HI) or lo != (hashes[1] & lo_mask):
            return 0, 0
        if self.xlc_bits > 0:
            if (xlc & FP_MASK_XLC) != (hashes[2] & FP_MASK_XLC):
                return 0, 0
            return hi >> FP_BITS_HI, xlc >> FP_BITS_XLC
        return hi >> FP_BITS_HI, 0

    def to_dict(self) -> Dict[str, object]:
        psizes = list(self.partition_sizes)
        return {
            "payload_bits": self.payload_bits,
            "hi_bits": self.hi_bits,
            "lo_bits": self.lo_bits,
            "xlc_bits": self.xlc_bits,
            "num_classes": self.num_classes,
            "primes": self.primes,
            "mults": self.mults,
            "seeds": self.seeds,
            "partition_sizes": psizes,
            "partition_size": max(psizes),
            "lut1": self.lut1,
            "lut2": self.lut2,
            "lut3": self.lut3,
            "class_names": self.class_names,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "XorBloomierFilter":
        hi_bits = int(data["hi_bits"])
        lo_bits = int(data["lo_bits"])
        xlc_bits = int(data.get("xlc_bits", 0))
        payload_bits = int(data["payload_bits"])
        if payload_bits != hi_bits + lo_bits + xlc_bits:
            raise ValueError(
                f"Inconsistent payload_bits={payload_bits} vs hi_bits={hi_bits} + lo_bits={lo_bits} + xlc_bits={xlc_bits}"
            )
        lut1 = [int(x) for x in data["lut1"]]
        lut2 = [int(x) for x in data["lut2"]]
        lut3 = [int(x) for x in data["lut3"]]
        psizes = [int(x) for x in data["partition_sizes"]]
        return cls(
            primes=[int(x) for x in data["primes"]],
            mults=[int(x) for x in data["mults"]],
            seeds=[int(x) for x in data["seeds"]],
            partition_sizes=psizes,
            partition_size=int(data["partition_size"]),
            lut1=lut1,
            lut2=lut2,
            lut3=lut3,
            class_names=[str(c) for c in data["class_names"]],
            payload_bits=payload_bits,
            hi_bits=hi_bits,
            lo_bits=lo_bits,
            xlc_bits=xlc_bits,
            num_classes=int(data["num_classes"]),
        )

    def verify_exact(self, lexicon: Mapping[str, int]) -> Tuple[int, int]:
        matched = 0
        for word, expected_cls in lexicon.items():
            got = self.query(word)
            if got != expected_cls:
                raise AssertionError(f"Unigram XOR mismatch on {word!r}: expected {expected_cls}, got {got}")
            matched += 1
        return matched, len(lexicon)

    def verify_exact_with_purity(self, word_to_gz_lcp: Mapping[str, Tuple[int, int]]) -> Tuple[int, int]:
        matched = 0
        for word, expected in word_to_gz_lcp.items():
            got = self.query_with_purity(word)
            if got != expected:
                raise AssertionError(f"Unigram XOR purity mismatch on {word!r}: expected {expected}, got {got}")
            matched += 1
        return matched, len(word_to_gz_lcp)

    def measure_oov_fp_rate(
        self,
        lexicon: Mapping[str, Any],
        num_samples: int = 10_000,
        rng_seed: int = 20261229,
    ) -> float:
        rng = random.Random(rng_seed)
        letters = string.ascii_lowercase
        lex_keys = {fold_latin_alpha(key) for key in lexicon}
        false_hits = 0
        tested = 0
        while tested < num_samples:
            candidate = "".join(rng.choice(letters) for _ in range(rng.randint(4, 12)))
            if candidate in lex_keys:
                continue
            if self.query(candidate) != 0:
                false_hits += 1
            tested += 1
        return false_hits / tested

    @classmethod
    def _build_impl(
        cls,
        items: List[Tuple[str, int, int]],
        class_names: Sequence[str],
        max_attempts: int,
        base_rng_seed: int,
        primes: Sequence[int],
        mults: Sequence[int],
        hi_bits: int,
        lo_bits: int,
        xlc_bits: int,
        seeds: Optional[Sequence[int]],
    ) -> "XorBloomierFilter":
        primes_list = [int(x) for x in primes]
        mults_list = [int(x) for x in mults]
        if len(primes_list) != 6 or len(mults_list) != 6:
            raise ValueError("primes and mults must each have length 6")
        psizes = partition_sizes_from_primes(primes_list)
        p0_size, p1_size, p2_size = psizes
        off1 = p0_size
        off2 = p0_size + p1_size
        node_count = off2 + p2_size
        p0, p1, p2, p3, p4, p5 = primes_list
        m0, m1, m2, m3, m4, m5 = mults_list

        payload_bits = hi_bits + lo_bits + xlc_bits
        payload_mask = (1 << payload_bits) - 1
        num_classes = 1 << (hi_bits - FP_BITS_HI)
        max_class = num_classes - 1
        lo_mask = (1 << lo_bits) - 1
        shift_hi = lo_bits + xlc_bits

        edge_count = len(items)
        encoded_ords = [tuple(ord(ch) - 96 for ch in word) for word, _, _ in items]
        labels = [class_id for _, class_id, _ in items]
        lcps = [lcp_id for _, _, lcp_id in items]

        rng = random.Random(base_rng_seed)
        fixed_seeds = [int(x) for x in seeds] if seeds is not None else None
        attempts = 1 if fixed_seeds is not None else max_attempts

        for attempt in range(attempts):
            if fixed_seeds is not None:
                current_seeds = list(fixed_seeds)
            elif attempt == 0:
                current_seeds = [0, 0, 0, 0, 0, 0]
            else:
                current_seeds = [rng.randrange(primes_list[j]) for j in range(6)]

            s0, s1, s2, s3, s4, s5 = (current_seeds[j] % primes_list[j] for j in range(6))
            edge_node0 = [0] * edge_count
            edge_node1 = [0] * edge_count
            edge_node2 = [0] * edge_count
            edge_target = [0] * edge_count

            for edge_id in range(edge_count):
                h0, h1, h2, h3, h4, h5 = s0, s1, s2, s3, s4, s5
                for val in encoded_ords[edge_id]:
                    h0 = (m0 * h0 + val) % p0
                    h1 = (m1 * h1 + val) % p1
                    h2 = (m2 * h2 + val) % p2
                    h3 = (m3 * h3 + val) % p3
                    h4 = (m4 * h4 + val) % p4
                    h5 = (m5 * h5 + val) % p5
                edge_node0[edge_id] = h0 * p1 + h1
                edge_node1[edge_id] = off1 + h2 * p3 + h3
                edge_node2[edge_id] = off2 + h4 * p5 + h5
                hi = ((labels[edge_id] & max_class) << FP_BITS_HI) | (h0 & FP_MASK_HI)
                lo = h1 & lo_mask
                if xlc_bits > 0:
                    xlc = (lcps[edge_id] << FP_BITS_XLC) | (h2 & FP_MASK_XLC)
                    edge_target[edge_id] = (hi << shift_hi) | (lo << xlc_bits) | xlc
                else:
                    edge_target[edge_id] = (hi << lo_bits) | lo

            stack, _ = _peel_three_hypergraph(
                edge_count, node_count, edge_node0, edge_node1, edge_node2, allow_cycle_drop=False
            )
            if len(stack) == edge_count:
                fill_rng = random.Random(base_rng_seed + 9973 * (attempt + 1))
                table = [fill_rng.randrange(0, payload_mask + 1) for _ in range(node_count)]
                for edge_id, pivot in reversed(stack):
                    n0, n1, n2 = edge_node0[edge_id], edge_node1[edge_id], edge_node2[edge_id]
                    table[pivot] = 0
                    table[pivot] = (table[n0] ^ table[n1] ^ table[n2] ^ edge_target[edge_id]) & payload_mask

                return cls(
                    primes=primes_list,
                    mults=mults_list,
                    seeds=current_seeds,
                    partition_sizes=psizes,
                    partition_size=max(psizes),
                    lut1=table[:off1],
                    lut2=table[off1:off2],
                    lut3=table[off2:node_count],
                    class_names=list(class_names),
                    num_keys=edge_count,
                    attempt_used=attempt + 1,
                    payload_bits=payload_bits,
                    hi_bits=hi_bits,
                    lo_bits=lo_bits,
                    xlc_bits=xlc_bits,
                    num_classes=num_classes,
                )

        raise RuntimeError(f"Failed to peel XOR-Bloomier filter for {edge_count} keys within {attempts} seeds")

    @classmethod
    def build(
        cls,
        lexicon: Mapping[str, int],
        class_names: Sequence[str],
        max_attempts: int = 60,
        base_rng_seed: int = 1337,
        *,
        primes: Sequence[int] = NER_PRIMES,
        mults: Sequence[int] = NER_MULTS,
        hi_bits: int = UNIGRAM_HI_BITS,
        lo_bits: int = UNIGRAM_LO_BITS,
        xlc_bits: int = 0,
        seeds: Optional[Sequence[int]] = None,
    ) -> "XorBloomierFilter":
        max_class = (1 << (hi_bits - FP_BITS_HI)) - 1
        items: List[Tuple[str, int, int]] = []
        seen = set()
        for raw_word, class_id in sorted(lexicon.items()):
            folded = fold_latin_alpha(raw_word)
            if not folded or not folded.isascii() or not folded.isalpha():
                raise ValueError(f"Invalid non-alpha key {raw_word!r}")
            if not (1 <= class_id <= max_class):
                raise ValueError(f"Lexicon class must be in 1..{max_class}, got {class_id} for {raw_word!r}")
            if folded in seen:
                raise ValueError(f"Duplicate key after folding: {folded!r}")
            seen.add(folded)
            items.append((folded, int(class_id), 0))
        built = cls._build_impl(
            items, class_names, max_attempts, base_rng_seed, primes, mults, hi_bits, lo_bits, xlc_bits, seeds
        )
        built.verify_exact(lexicon)
        return built

    @classmethod
    def build_with_purity(
        cls,
        word_to_gz_lcp: Mapping[str, Tuple[int, int]],
        class_names: Sequence[str],
        max_attempts: int = 60,
        base_rng_seed: int = 1337,
        *,
        primes: Sequence[int] = NER_PRIMES,
        mults: Sequence[int] = NER_MULTS,
        hi_bits: int = UNIGRAM_HI_BITS,
        lo_bits: int = UNIGRAM_LO_BITS,
        xlc_bits: int = UNIGRAM_XLC_BITS,
        seeds: Optional[Sequence[int]] = None,
    ) -> "XorBloomierFilter":
        if xlc_bits < 3:
            raise ValueError(f"xlc_bits must be >= 3 for purity packing, got {xlc_bits}")
        max_class = (1 << (hi_bits - FP_BITS_HI)) - 1
        max_lcp = (1 << (xlc_bits - FP_BITS_XLC)) - 1
        items: List[Tuple[str, int, int]] = []
        seen = set()
        for raw_word, pair in sorted(word_to_gz_lcp.items()):
            gz_id, lcp_id = int(pair[0]), int(pair[1])
            folded = fold_latin_alpha(raw_word)
            if not folded or not folded.isascii() or not folded.isalpha():
                raise ValueError(f"Invalid non-alpha key {raw_word!r}")
            if not (1 <= gz_id <= max_class):
                raise ValueError(f"Lexicon class must be in 1..{max_class}, got {gz_id} for {raw_word!r}")
            if not (0 <= lcp_id <= max_lcp):
                raise ValueError(f"Purity bucket must be in 0..{max_lcp}, got {lcp_id} for {raw_word!r}")
            if folded in seen:
                raise ValueError(f"Duplicate key after folding: {folded!r}")
            seen.add(folded)
            items.append((folded, gz_id, lcp_id))
        built = cls._build_impl(
            items, class_names, max_attempts, base_rng_seed, primes, mults, hi_bits, lo_bits, xlc_bits, seeds
        )
        built.verify_exact_with_purity(word_to_gz_lcp)
        return built


@dataclass
class BigramXorBloomierFilter:
    primes: List[int]
    mults: List[int]
    seeds: List[int]
    partition_sizes: List[int]
    partition_size: int
    lut1: List[int]
    lut2: List[int]
    lut3: List[int]
    class_names: List[str]
    num_keys: int = 0
    dropped_hub: int = 0
    dropped_cycle: int = 0
    max_hub_degree: int = BIGRAM_MAX_HUB_DEGREE
    payload_bits: int = BIGRAM_PAYLOAD_BITS
    hi_bits: int = BIGRAM_HI_BITS
    lo_bits: int = BIGRAM_LO_BITS
    xlc_bits: int = BIGRAM_XLC_BITS
    num_classes: int = BIGRAM_NUM_CLASSES
    dropped_pairs: List[Tuple[str, str]] = field(default_factory=list, repr=False)

    def query(self, left_word: str, right_word: str) -> int:
        wl = fold_latin_alpha(left_word)
        wr = fold_latin_alpha(right_word)
        if not wl or not wr or not wl.isascii() or not wr.isascii() or not wl.isalpha() or not wr.isalpha():
            return 0
        hl = compute_hashes(wl, self.seeds, primes=self.primes, mults=self.mults)
        hr = compute_hashes(wr, self.seeds, primes=self.primes, mults=self.mults)
        idx0 = hl[0] * self.primes[1] + hr[1]
        idx1 = hl[2] * self.primes[3] + hr[3]
        idx2 = hl[4] * self.primes[5] + hr[5]
        value = self.lut1[idx0] ^ self.lut2[idx1] ^ self.lut3[idx2]
        hi_mask = (1 << self.hi_bits) - 1
        lo_mask = (1 << self.lo_bits) - 1
        xlc_mask = (1 << self.xlc_bits) - 1
        hi = (value >> (self.lo_bits + self.xlc_bits)) & hi_mask
        lo = (value >> self.xlc_bits) & lo_mask
        xlc = value & xlc_mask
        if (
            (hi & FP_MASK_HI) == (hl[0] & FP_MASK_HI)
            and lo == (hr[1] & lo_mask)
            and xlc == (hr[3] & xlc_mask)
        ):
            return hi >> FP_BITS_HI
        return 0

    def to_dict(self) -> Dict[str, object]:
        psizes = list(self.partition_sizes)
        return {
            "filter_type": "bigram",
            "payload_bits": self.payload_bits,
            "hi_bits": self.hi_bits,
            "lo_bits": self.lo_bits,
            "xlc_bits": self.xlc_bits,
            "num_classes": self.num_classes,
            "primes": self.primes,
            "mults": self.mults,
            "seeds": self.seeds,
            "partition_sizes": psizes,
            "partition_size": max(psizes),
            "lut1": self.lut1,
            "lut2": self.lut2,
            "lut3": self.lut3,
            "class_names": self.class_names,
            "num_keys": self.num_keys,
            "dropped_hub": self.dropped_hub,
            "dropped_cycle": self.dropped_cycle,
            "max_hub_degree": self.max_hub_degree,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BigramXorBloomierFilter":
        hi_bits = int(data["hi_bits"])
        lo_bits = int(data["lo_bits"])
        xlc_bits = int(data["xlc_bits"])
        payload_bits = int(data["payload_bits"])
        if payload_bits != hi_bits + lo_bits + xlc_bits:
            raise ValueError(
                f"Inconsistent payload_bits={payload_bits} vs hi_bits={hi_bits} + lo_bits={lo_bits} + xlc_bits={xlc_bits}"
            )
        lut1 = [int(x) for x in data["lut1"]]
        lut2 = [int(x) for x in data["lut2"]]
        lut3 = [int(x) for x in data["lut3"]]
        psizes = [int(x) for x in data["partition_sizes"]]
        return cls(
            primes=[int(x) for x in data["primes"]],
            mults=[int(x) for x in data["mults"]],
            seeds=[int(x) for x in data["seeds"]],
            partition_sizes=psizes,
            partition_size=int(data["partition_size"]),
            lut1=lut1,
            lut2=lut2,
            lut3=lut3,
            class_names=[str(c) for c in data["class_names"]],
            num_keys=int(data["num_keys"]),
            dropped_hub=int(data["dropped_hub"]),
            dropped_cycle=int(data["dropped_cycle"]),
            max_hub_degree=int(data["max_hub_degree"]),
            payload_bits=payload_bits,
            hi_bits=hi_bits,
            lo_bits=lo_bits,
            xlc_bits=xlc_bits,
            num_classes=int(data["num_classes"]),
        )

    def verify_exact(self, pairs: Mapping[Tuple[str, str], int]) -> Tuple[int, int]:
        matched = 0
        for (wl, wr), expected_cls in pairs.items():
            got = self.query(wl, wr)
            if got != expected_cls:
                raise AssertionError(
                    f"Bigram XOR mismatch on {(wl, wr)!r}: expected {expected_cls}, got {got}"
                )
            matched += 1
        return matched, len(pairs)

    def measure_oov_fp_rate(
        self,
        pairs: Mapping[Tuple[str, str], int],
        num_samples: int = 50_000,
        rng_seed: int = 20261229,
    ) -> float:
        rng = random.Random(rng_seed)
        letters = string.ascii_lowercase
        pair_keys = {(fold_latin_alpha(a), fold_latin_alpha(b)) for a, b in pairs}
        false_hits = 0
        tested = 0
        while tested < num_samples:
            wl = "".join(rng.choice(letters) for _ in range(rng.randint(3, 10)))
            wr = "".join(rng.choice(letters) for _ in range(rng.randint(3, 10)))
            if (wl, wr) in pair_keys:
                continue
            if self.query(wl, wr) != 0:
                false_hits += 1
            tested += 1
        return false_hits / tested

    @classmethod
    def build(
        cls,
        pair_to_class: Mapping[Tuple[str, str], int],
        class_names: Sequence[str],
        pair_counts: Optional[Mapping[Tuple[str, str], float]] = None,
        *,
        max_hub_degree: int = BIGRAM_MAX_HUB_DEGREE,
        primes: Sequence[int] = NER_PRIMES,
        mults: Sequence[int] = NER_MULTS,
        seeds: Sequence[int] = (0, 0, 0, 0, 0, 0),
        hi_bits: int = BIGRAM_HI_BITS,
        lo_bits: int = BIGRAM_LO_BITS,
        xlc_bits: int = BIGRAM_XLC_BITS,
        base_rng_seed: int = 271828,
        allow_cycle_drop: bool = True,
    ) -> "BigramXorBloomierFilter":
        primes_list = [int(x) for x in primes]
        mults_list = [int(x) for x in mults]
        seeds_list = [int(x) for x in seeds]
        if len(primes_list) != 6 or len(mults_list) != 6 or len(seeds_list) != 6:
            raise ValueError("primes, mults, and seeds must each have length 6")

        psizes = partition_sizes_from_primes(primes_list)
        p0_size, p1_size, p2_size = psizes
        off1 = p0_size
        off2 = p0_size + p1_size
        node_count = off2 + p2_size
        p0, p1, p2, p3, p4, p5 = primes_list
        m0, m1, m2, m3, m4, m5 = mults_list
        s0, s1, s2, s3, s4, s5 = (seeds_list[j] % primes_list[j] for j in range(6))

        payload_bits = hi_bits + lo_bits + xlc_bits
        payload_mask = (1 << payload_bits) - 1
        num_classes = 1 << (hi_bits - FP_BITS_HI)
        max_class = num_classes - 1
        lo_mask = (1 << lo_bits) - 1
        xlc_mask = (1 << xlc_bits) - 1
        shift_hi = lo_bits + xlc_bits

        validated: List[Tuple[float, str, str, int]] = []
        seen = set()
        for raw_pair, class_id in pair_to_class.items():
            raw_left, raw_right = raw_pair
            wl = fold_latin_alpha(raw_left)
            wr = fold_latin_alpha(raw_right)
            if not wl or not wr or not wl.isascii() or not wr.isascii() or not wl.isalpha() or not wr.isalpha():
                raise ValueError(f"Invalid non-alpha bigram {raw_pair!r}")
            if not (1 <= class_id <= max_class):
                raise ValueError(f"Bigram class must be in 1..{max_class}, got {class_id} for {raw_pair!r}")
            key = (wl, wr)
            if key in seen:
                raise ValueError(f"Duplicate bigram after folding: {key!r}")
            seen.add(key)
            count = float(pair_counts.get(raw_pair, pair_counts.get(key, 0.0))) if pair_counts else 0.0
            validated.append((-count, wl, wr, int(class_id)))

        validated.sort()

        left_degree: Dict[str, int] = {}
        right_degree: Dict[str, int] = {}
        kept: List[Tuple[str, str, int]] = []
        dropped_hub_pairs: List[Tuple[str, str]] = []
        for _, wl, wr, class_id in validated:
            ld = left_degree.get(wl, 0)
            rd = right_degree.get(wr, 0)
            if max_hub_degree > 0 and (ld >= max_hub_degree or rd >= max_hub_degree):
                dropped_hub_pairs.append((wl, wr))
                continue
            left_degree[wl] = ld + 1
            right_degree[wr] = rd + 1
            kept.append((wl, wr, class_id))

        edge_count = len(kept)
        word_hash_cache: Dict[str, Tuple[int, int, int, int, int, int]] = {}

        def hash_word(word: str) -> Tuple[int, int, int, int, int, int]:
            cached = word_hash_cache.get(word)
            if cached is not None:
                return cached
            h0, h1, h2, h3, h4, h5 = s0, s1, s2, s3, s4, s5
            for ch in word:
                val = ord(ch) - 96
                h0 = (m0 * h0 + val) % p0
                h1 = (m1 * h1 + val) % p1
                h2 = (m2 * h2 + val) % p2
                h3 = (m3 * h3 + val) % p3
                h4 = (m4 * h4 + val) % p4
                h5 = (m5 * h5 + val) % p5
            result = (h0, h1, h2, h3, h4, h5)
            word_hash_cache[word] = result
            return result

        edge_node0 = [0] * edge_count
        edge_node1 = [0] * edge_count
        edge_node2 = [0] * edge_count
        edge_target = [0] * edge_count

        for edge_id, (wl, wr, class_id) in enumerate(kept):
            hl = hash_word(wl)
            hr = hash_word(wr)
            edge_node0[edge_id] = hl[0] * p1 + hr[1]
            edge_node1[edge_id] = off1 + hl[2] * p3 + hr[3]
            edge_node2[edge_id] = off2 + hl[4] * p5 + hr[5]
            hi = ((class_id & max_class) << FP_BITS_HI) | (hl[0] & FP_MASK_HI)
            lo = hr[1] & lo_mask
            xlc = hr[3] & xlc_mask
            edge_target[edge_id] = (hi << shift_hi) | (lo << xlc_bits) | xlc

        stack, dropped_cycle_ids = _peel_three_hypergraph(
            edge_count, node_count, edge_node0, edge_node1, edge_node2, allow_cycle_drop=allow_cycle_drop
        )
        if not allow_cycle_drop and len(stack) != edge_count:
            raise RuntimeError(
                f"Bigram XOR-Bloomier 2-core detected ({edge_count - len(stack)} unpeeled edges) "
                f"with fixed seeds={seeds_list}"
            )

        fill_rng = random.Random(base_rng_seed)
        table = [fill_rng.randrange(0, payload_mask + 1) for _ in range(node_count)]
        for edge_id, pivot in reversed(stack):
            n0, n1, n2 = edge_node0[edge_id], edge_node1[edge_id], edge_node2[edge_id]
            table[pivot] = 0
            table[pivot] = (table[n0] ^ table[n1] ^ table[n2] ^ edge_target[edge_id]) & payload_mask

        dropped_cycle_set = set(dropped_cycle_ids)
        kept_map = {
            (wl, wr): class_id
            for edge_id, (wl, wr, class_id) in enumerate(kept)
            if edge_id not in dropped_cycle_set
        }
        dropped_all = list(dropped_hub_pairs) + [(kept[eid][0], kept[eid][1]) for eid in dropped_cycle_ids]

        built = cls(
            primes=primes_list,
            mults=mults_list,
            seeds=seeds_list,
            partition_sizes=psizes,
            partition_size=max(psizes),
            lut1=table[:off1],
            lut2=table[off1:off2],
            lut3=table[off2:node_count],
            class_names=list(class_names),
            num_keys=len(kept_map),
            dropped_hub=len(dropped_hub_pairs),
            dropped_cycle=len(dropped_cycle_ids),
            max_hub_degree=max_hub_degree,
            payload_bits=payload_bits,
            hi_bits=hi_bits,
            lo_bits=lo_bits,
            xlc_bits=xlc_bits,
            num_classes=num_classes,
            dropped_pairs=dropped_all,
        )
        built.verify_exact(kept_map)
        return built
