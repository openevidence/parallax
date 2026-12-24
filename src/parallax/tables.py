"""Genetic code tables, self-derived MIT 3Di structural log-odds matrix, BLOSUM62, and 2-strand codon bijection."""

from __future__ import annotations
import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
STOP_IDX = 20
UNK_IDX = 21

_BASE_MAP = np.full(256, 4, dtype=np.uint8)
for ch, val in [("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3), ("U", 3), ("u", 3)]:
    _BASE_MAP[ord(ch)] = val

_COMP_BASE = np.array([3, 2, 1, 0, 4], dtype=np.uint8)

_GENETIC_CODE_STR = "KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLLEDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF"
CODON64_TO_AA = np.full(65, UNK_IDX, dtype=np.uint8)
for idx, aa in enumerate(_GENETIC_CODE_STR):
    CODON64_TO_AA[idx] = STOP_IDX if aa == "*" else AA_TO_IDX[aa]

# Canonical calibrated scoring constants (single source of truth matching alp_dual.json)
CALIBRATED_W_3DI_MAX = 0.58
CALIBRATED_GO = 3.8
CALIBRATED_GE = 0.55
CALIBRATED_FS = 3.8
# Joint soft-3Di channel penalties scaled by Karlin-Altschul dynamic-range ratio (~0.63 of evo)
CALIBRATED_GO_J = 2.4
CALIBRATED_GE_J = 0.35
CALIBRATED_FS_J = 2.4
CALIBRATED_STOP_PEN = -1.8
PROF_3DI_SCALE = 16.0  # Exact power-of-2 int8 quantization scale (1/16 nat, [-7.94, +7.94] nats; zero clipping)

# Standard NCBI genetic code AA strings in Base1/Base2/Base3 (TCAG) order
_NCBI_TCAG_TABLES: dict[int, str] = {
    1:  "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    2:  "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG",
    3:  "FFLLSSSSYY**CCWWTTTTPPPPHHQQRRRRIIMMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    4:  "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    5:  "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG",
    6:  "FFLLSSSSYYQQCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    9:  "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
    10: "FFLLSSSSYY**CCCWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    11: "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    12: "FFLLSSSSYY**CC*WLLLSPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    13: "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSGGVVVVAAAADDEEGGGG",
    14: "FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
    16: "FFLLSSSSYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    21: "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
    22: "FFLLSS*SYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    23: "FF*LSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    24: "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG",
    25: "FFLLSSSSYY**CCGWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
}
_TCAG_TO_ACGT = [3, 1, 0, 2]
_CODON_TABLE_CACHE: dict[int, np.ndarray] = {1: CODON64_TO_AA}


def get_codon_table(genetic_code: int = 1) -> np.ndarray:
    """Return 65-entry uint8 codon table in A=0,C=1,G=2,T=3 order (0..19 AA, 20 stop, 21 unknown)."""
    gc = int(genetic_code)
    tbl = _CODON_TABLE_CACHE.get(gc)
    if tbl is not None:
        return tbl
    aa_str = _NCBI_TCAG_TABLES.get(gc)
    if aa_str is None:
        raise ValueError(f"Unsupported NCBI genetic code {gc}. Supported: {sorted(_NCBI_TCAG_TABLES)}")
    out = np.full(65, UNK_IDX, dtype=np.uint8)
    for i1, b1 in enumerate(_TCAG_TO_ACGT):
        for i2, b2 in enumerate(_TCAG_TO_ACGT):
            for i3, b3 in enumerate(_TCAG_TO_ACGT):
                ch = aa_str[i1 * 16 + i2 * 4 + i3]
                out[(b1 << 4) | (b2 << 2) | b3] = STOP_IDX if ch == "*" else AA_TO_IDX[ch]
    _CODON_TABLE_CACHE[gc] = out
    return out


AA_BG_PROBS = np.array([
    0.0825, 0.0138, 0.0546, 0.0672, 0.0386,
    0.0707, 0.0227, 0.0591, 0.0580, 0.0965,
    0.0241, 0.0406, 0.0474, 0.0393, 0.0553,
    0.0665, 0.0536, 0.0686, 0.0110, 0.0292,
], dtype=np.float32)
AA_BG_PROBS /= AA_BG_PROBS.sum()

# Pure-MIT 20x20 symmetric structural-alphabet log-odds substitution matrix (in nats),
# estimated directly from 76,923 clean twilight-zone homologous training alignments (17.14M columns).
MAT3DI_NATS = np.array([
    [ 3.5107, -1.4436,  0.0471,  1.4409,  1.1469,  0.0064,  0.2351, -0.0309,  0.1735, -1.1741, -1.1166, -1.1384, -0.3735,  0.6821, -0.2853, -1.6937, -0.1537, -2.0456,  0.4790,  0.6869],
    [-1.4436,  3.1014, -1.2910, -2.0628, -1.9198, -1.4525, -0.9323, -3.0199, -3.2232, -0.3163, -2.5465, -0.0551, -0.5719, -0.3792, -0.2425, -0.0745, -2.4202, -0.0490, -3.2420, -1.2795],
    [ 0.0471, -1.2910,  1.7118, -0.8442, -0.0341,  0.3061,  0.0060,  0.3093, -0.1543, -1.5837,  0.1021, -0.9166,  0.5562, -0.5222, -0.2732, -1.2256,  0.2462, -1.2274,  0.2512, -0.3401],
    [ 1.4409, -2.0628, -0.8442,  4.5000, -0.3944, -0.7733,  0.3523, -0.6628, -0.4779, -2.0862, -2.0175, -1.5862, -1.1089,  0.0669, -0.7928, -2.3318, -0.7618, -2.6577, -0.7786,  2.2217],
    [ 1.1469, -1.9198, -0.0341, -0.3944,  4.1722,  0.2315, -0.4514,  0.5277,  1.4367, -1.3960,  0.0245, -1.6230, -0.5927,  0.6213, -0.4015, -2.1279,  0.4796, -2.3755,  1.6948, -0.4893],
    [ 0.0064, -1.4525,  0.3061, -0.7733,  0.2315,  3.6944,  1.0674,  1.5838,  0.3534, -2.0704,  1.8021, -0.6046, -0.2180, -0.3680,  0.9992, -0.9134,  2.0392, -1.7703,  0.7643, -0.7006],
    [ 0.2351, -0.9323,  0.0060,  0.3523, -0.4514,  1.0674,  3.4439, -0.2755, -1.0070, -1.6122,  0.0943,  0.2857, -0.3257, -0.2660,  0.8630, -0.5430,  0.2749, -1.3108, -0.5850,  1.7782],
    [-0.0309, -3.0199,  0.3093, -0.6628,  0.5277,  1.5838, -0.2755,  4.2554,  1.7933, -3.3276,  2.9335, -1.4628, -0.5762, -0.8977,  0.3411, -2.6161,  2.4691, -2.8272,  1.4731, -0.7403],
    [ 0.1735, -3.2232, -0.1543, -0.4779,  1.4367,  0.3534, -1.0070,  1.7933,  4.5000, -3.2735,  1.9787, -2.1932, -1.0116, -0.0544, -1.0651, -3.1018,  0.8131, -2.9885,  2.2460,  0.0589],
    [-1.1741, -0.3163, -1.5837, -2.0862, -1.3960, -2.0704, -1.6122, -3.3276, -3.2735,  2.0957, -3.7368, -0.6374, -1.2955, -0.0658, -1.2650, -0.3620, -2.7268, -0.6177, -3.1875, -2.0216],
    [-1.1166, -2.5465,  0.1021, -2.0175,  0.0245,  1.8021,  0.0943,  2.9335,  1.9787, -3.7368,  4.5000, -1.4804, -0.7839, -1.1950,  0.6209, -2.2509,  2.2389, -2.5480,  1.4127, -1.9015],
    [-1.1384, -0.0551, -0.9166, -1.5862, -1.6230, -0.6046,  0.2857, -1.4628, -2.1932, -0.6374, -1.4804,  3.1259, -0.4768, -0.7376,  0.3729,  0.7815, -1.2343, -0.3650, -1.9358, -0.3077],
    [-0.3735, -0.5719,  0.5562, -1.1089, -0.5927, -0.2180, -0.3257, -0.5762, -1.0116, -1.2955, -0.7839, -0.4768,  2.1737, -0.4414, -0.1960, -0.9882, -0.3345, -0.6235, -0.7483, -0.8905],
    [ 0.6821, -0.3792, -0.5222,  0.0669,  0.6213, -0.3680, -0.2660, -0.8977, -0.0544, -0.0658, -1.1950, -0.7376, -0.4414,  3.0024, -0.3684, -1.0493, -0.6372, -0.9820, -0.0197, -0.3112],
    [-0.2853, -0.2425, -0.2732, -0.7928, -0.4015,  0.9992,  0.8630,  0.3411, -1.0651, -1.2650,  0.6209,  0.3729, -0.1960, -0.3684,  3.1400,  0.1379,  0.6275, -0.8557, -0.6946,  0.3977],
    [-1.6937, -0.0745, -1.2256, -2.3318, -2.1279, -0.9134, -0.5430, -2.6161, -3.1018, -0.3620, -2.2509,  0.7815, -0.9882, -1.0493,  0.1379,  1.8833, -1.8472, -0.2013, -2.9660, -1.3657],
    [-0.1537, -2.4202,  0.2462, -0.7618,  0.4796,  2.0392,  0.2749,  2.4691,  0.8131, -2.7268,  2.2389, -1.2343, -0.3345, -0.6372,  0.6275, -1.8472,  4.4316, -2.4332,  1.3023, -0.2445],
    [-2.0456, -0.0490, -1.2274, -2.6577, -2.3755, -1.7703, -1.3108, -2.8272, -2.9885, -0.6177, -2.5480, -0.3650, -0.6235, -0.9820, -0.8557, -0.2013, -2.4332,  1.1273, -2.7855, -2.0177],
    [ 0.4790, -3.2420,  0.2512, -0.7786,  1.6948,  0.7643, -0.5850,  1.4731,  2.2460, -3.1875,  1.4127, -1.9358, -0.7483, -0.0197, -0.6946, -2.9660,  1.3023, -2.7855,  4.4557, -0.1450],
    [ 0.6869, -1.2795, -0.3401,  2.2217, -0.4893, -0.7006,  1.7782, -0.7403,  0.0589, -2.0216, -1.9015, -0.3077, -0.8905, -0.3112,  0.3977, -1.3657, -0.2445, -2.0177, -0.1450,  4.1556],
], dtype=np.float32)

# Precomputed exp(MAT3DI_NATS) for exact Bayesian query-side posterior marginalization:
# s_3(i, b) = log(sum_a p_3(i, a) * exp(MAT3DI_NATS[a, b]))
EXP_MAT3DI_NATS = np.ascontiguousarray(np.exp(MAT3DI_NATS.astype(np.float64)), dtype=np.float32)

BLOSUM62_HALFBITS = np.array([
    [ 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2],
    [ 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2],
    [-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3],
    [-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2],
    [-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3],
    [ 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3],
    [-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2],
    [-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1],
    [-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2],
    [-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1],
    [-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1],
    [-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2],
    [-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3],
    [-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1],
    [-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2],
    [ 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2],
    [ 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2],
    [ 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1],
    [-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2],
    [-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7],
], dtype=np.float32)
BLOSUM62_NATS = (BLOSUM62_HALFBITS * (np.log(2.0) / 2.0)).astype(np.float32)


_DNA_2STRAND_NB = None

def _get_dna_2strand_nb():
    global _DNA_2STRAND_NB
    if _DNA_2STRAND_NB is None:
        from numba import njit
        _DNA_2STRAND_NB = njit(cache=True)(_dna_bytes_to_2strand_codons_py)
    return _DNA_2STRAND_NB

def _dna_bytes_to_2strand_codons_py(dna_u8: np.ndarray, base_map: np.ndarray, comp_base: np.ndarray, c2aa: np.ndarray):
    n = dna_u8.shape[0]
    if n < 3:
        empty = np.empty(0, dtype=np.uint8)
        return empty, empty, empty, empty
    m = n - 2
    fwd_cod = np.empty(m, dtype=np.uint8)
    fwd_aa = np.empty(m, dtype=np.uint8)
    rev_cod = np.empty(m, dtype=np.uint8)
    rev_aa = np.empty(m, dtype=np.uint8)
    for i in range(m):
        b0 = base_map[dna_u8[i]]; b1 = base_map[dna_u8[i + 1]]; b2 = base_map[dna_u8[i + 2]]
        if b0 < 4 and b1 < 4 and b2 < 4:
            c = (b0 << 4) | (b1 << 2) | b2
            fwd_cod[i] = c; fwd_aa[i] = c2aa[c]
        else:
            fwd_cod[i] = 64; fwd_aa[i] = UNK_IDX

        r0 = comp_base[base_map[dna_u8[n - 1 - i]]]
        r1 = comp_base[base_map[dna_u8[n - 2 - i]]]
        r2 = comp_base[base_map[dna_u8[n - 3 - i]]]
        if r0 < 4 and r1 < 4 and r2 < 4:
            rc = (r0 << 4) | (r1 << 2) | r2
            rev_cod[i] = rc; rev_aa[i] = c2aa[rc]
        else:
            rev_cod[i] = 64; rev_aa[i] = UNK_IDX
    return fwd_cod, fwd_aa, rev_cod, rev_aa


def dna_to_2strand_codons(dna_seq: str, genetic_code: int = 1):
    """Encode DNA/RNA sequence into 2-strand codon-stride-1 arrays for any NCBI genetic code."""
    arr = np.frombuffer(dna_seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    return _get_dna_2strand_nb()(arr, _BASE_MAP, _COMP_BASE, get_codon_table(genetic_code))


_AA_ASCII_LUT = np.full(256, UNK_IDX, dtype=np.uint8)
for _aa_ch, _aa_i in AA_TO_IDX.items():
    _AA_ASCII_LUT[ord(_aa_ch)] = _aa_i
    _AA_ASCII_LUT[ord(_aa_ch.lower())] = _aa_i
_AA_ASCII_LUT[ord("*")] = STOP_IDX


def protein_to_aa_idx(seq: str) -> np.ndarray:
    """Encode protein string to uint8 array (0..19 standard AA, 20 stop '*', 21 unknown)."""
    if not seq:
        return np.empty(0, dtype=np.uint8)
    if seq.isascii():
        return _AA_ASCII_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)].copy()
    out = np.full(len(seq), UNK_IDX, dtype=np.uint8)
    for i, ch in enumerate(seq.upper()):
        if ch == "*":
            out[i] = STOP_IDX
        else:
            idx = AA_TO_IDX.get(ch)
            if idx is not None:
                out[i] = idx
    return out

# Exact Henikoff & Henikoff (1992) ungapped BLOSUM62 relative entropy (0.6979 bits in nats)
BLOSUM62_KL_NATS = 0.48374


# Target 3Di confidence levels encoded in the upper 3 bits of t_3di (0 = unpacked legacy -> 1.0).
TCONF_QUANT_LEVELS = (1.0, 0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0)


def rvq_conf_scale_lut(c_cal: float | None, t_conf_packed: bool = True) -> np.ndarray:
    """8-entry lookup table g(t_conf) = min(1.0, t_conf / c_cal) for target RVQ shrinkage.

    Code 0 (unpacked legacy indexes) always maps to 1.0 so unpacked targets keep full RVQ weight.
    """
    if (not t_conf_packed) or c_cal is None or float(c_cal) <= 0.0:
        return np.ones(8, dtype=np.float32)
    cc = float(c_cal)
    return np.array(
        [1.0 if i == 0 else min(1.0, v / cc) for i, v in enumerate(TCONF_QUANT_LEVELS)],
        dtype=np.float32,
    )


def _solve_joint_lam_ref(b62: np.ndarray, m3di: np.ndarray, aa_bg: np.ndarray, alpha: float) -> float:
    """Karlin-Altschul MGF root lambda_ref for the joint AA+3Di scoring channel under AA_BG_PROBS and a uniform equal-frequency 20-state 3Di reference background."""
    b64 = b62[:20, :20].astype(np.float64)
    m64 = m3di[:20, :20].astype(np.float64)
    p64 = aa_bg[:20].astype(np.float64)
    p64 = p64 / max(1e-12, float(p64.sum()))
    lo, hi = 1e-4, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        m_aa = float(p64 @ np.exp((1.0 - alpha) * mid * b64) @ p64)
        m_3d = float(np.mean(np.exp(alpha * mid * m64)))
        if m_aa * m_3d < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


LAM_REF_JOINT: float = _solve_joint_lam_ref(BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, float(CALIBRATED_W_3DI_MAX))
# Uniform-20-state reference 3Di exponential scale inside S_joint = (1 - alpha)*S_evo + alpha*S_3Di: beta = alpha * lam_ref (~0.4127).
LAM_3DI_JOINT: float = float(CALIBRATED_W_3DI_MAX) * LAM_REF_JOINT
EXP_LAM_REF_MAT3DI_NATS: np.ndarray = np.ascontiguousarray(np.exp(LAM_3DI_JOINT * MAT3DI_NATS.astype(np.float64)), dtype=np.float64)
