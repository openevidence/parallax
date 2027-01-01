"""Zero-GPU pure-Python Karlin-Altschul / Erlang cross-tile and spliced HSP chaining helpers."""
from __future__ import annotations
import heapq
import math
import numpy as np


_LN2 = math.log(2.0)


def erlang_chain_evalue_bits(
    ev_list: list[float],
    bits_list: list[float],
    gap_areas: list[float],
    non_ov_fracs: list[float],
) -> tuple[float, float, bool]:
    """Exact Karlin-Altschul Poisson-clumping / Erlang sum-statistic for an ordered r-exon chain.

    Each transition k -> k+1 pays exact dyadic placement entropy log2(gap_areas[k]) bits,
    credits strictly the non-overlapping fraction non_ov_fracs[k+1] of bits_list[k+1], and
    applies the full exact Gamma/Erlang tail ln(sum_{j=0}^{r-1} T^j / j!) / ln(2) >= 0 (Altschul & Gish 1996).
    Returns (evalue_chain, bitscore_chain, improved) where improved is True iff the chain strictly
    improves (evalue, -bitscore) over every individual component HSP.
    """
    r = len(bits_list)
    if r == 0:
        return 1e300, 0.0, False
    best_e = min(float(e) for e in ev_list)
    best_b = max(float(b) for b in bits_list)
    if r == 1:
        return float(ev_list[0]), float(bits_list[0]), False

    log2_a_vals = [math.log2(float(e)) + float(b) for e, b in zip(ev_list, bits_list) if float(e) > 0.0]
    log2_a = (sum(log2_a_vals) / len(log2_a_vals)) if log2_a_vals else None

    f0 = max(0.0, min(1.0, float(non_ov_fracs[0]))) if non_ov_fracs else 1.0
    b_raw = f0 * float(bits_list[0])
    t0 = (-math.log(float(ev_list[0])) if float(ev_list[0]) > 0.0 else float(bits_list[0]) * _LN2)
    t_sum = max(0.0, f0 * t0)
    for k in range(1, r):
        area_k = max(1.0, float(gap_areas[k - 1]))
        gain_k = float(non_ov_fracs[k]) * float(bits_list[k]) - math.log2(area_k)
        b_raw += gain_k
        if gain_k > 0.0:
            t_sum += gain_k * _LN2

    if t_sum <= 0.0:
        erlang_bits = 0.0
    else:
        log_t = math.log(t_sum)
        log_terms = [j * log_t - math.lgamma(j + 1) for j in range(r)]
        m_lt = max(log_terms)
        erlang_bits = (m_lt + math.log(sum(math.exp(lt - m_lt) for lt in log_terms))) / _LN2
    b_chain = max(0.0, b_raw - erlang_bits)

    if log2_a is None:
        e_chain = 0.0
    else:
        log2_e = log2_a - b_chain
        e_chain = 0.0 if log2_e < -1020.0 else (1e300 if log2_e > 996.0 else math.ldexp(1.0, int(math.floor(log2_e))) * (2.0 ** (log2_e - math.floor(log2_e))))

    improved = (e_chain < best_e) or (e_chain == best_e and b_chain > best_b)
    return float(e_chain), float(b_chain), bool(improved)


def log2_rank(bits, q_lo, q_hi, t_lo, t_hi) -> np.ndarray:
    """log2 of how many distinct hits of a pair score at least as high as each hit.

    A score says that a hit is real, not that it continues its neighbour. Two hits belong to one gene
    only if hits this good are too rare to lie this close by chance: with ranks ``r_u`` and ``r_v`` and
    ``G`` gaps at least as close, ``r_u * r_v * G / space`` such pairs are expected, and a link needs
    fewer than one, ``log2(G) < log2(space) - log2(r_u) - log2(r_v)`` (`log2_closer_gaps`). So a strong
    hit cannot pay for an arbitrarily long gap, and weak hits join only when they are close.

    Overlapping windows report one alignment twice: a hit that shares half of its length on both
    sequences with a stronger one is not counted again.
    """
    bits, q_lo, q_hi, t_lo, t_hi = (np.asarray(x, dtype=np.float64) for x in (bits, q_lo, q_hi, t_lo, t_hi))
    order = np.argsort(-bits, kind="stable")
    q_lo, q_hi, t_lo, t_hi = q_lo[order], q_hi[order], t_lo[order], t_hi[order]
    lq, lt = q_hi - q_lo + 1, t_hi - t_lo + 1
    distinct = np.ones(len(bits), dtype=bool)
    for k in range(1, len(bits)):
        ov_q = np.minimum(q_hi[:k], q_hi[k]) - np.maximum(q_lo[:k], q_lo[k]) + 1
        ov_t = np.minimum(t_hi[:k], t_hi[k]) - np.maximum(t_lo[:k], t_lo[k]) + 1
        distinct[k] = not np.any((ov_q >= 0.5 * np.minimum(lq[:k], lq[k])) & (ov_t >= 0.5 * np.minimum(lt[:k], lt[k])))
    strong = np.sort(bits[order][distinct])
    return np.log2(len(strong) - np.searchsorted(strong, bits, side="left"))


def background_excess(bits, rank, log2_space: float) -> np.ndarray:
    """Bits that each hit must give up in a chain because hits like it are commoner than its score says.

    ``2**log2_space * 2**-bits`` hits at least this strong are expected by chance and ``2**rank`` are
    there. Where more are there than expected, by chance or as copies of a gene, a chain had that many
    more to choose from. A strong exon of a single gene gives up at most the log2 of its rank.
    """
    return np.maximum(0.0, np.asarray(rank) - np.maximum(0.0, log2_space - np.asarray(bits, dtype=np.float64)))


def _harmonic(n):
    return np.log(n) + np.euler_gamma + 0.5 / n - 1.0 / (12.0 * n * n)


def gap_choices(q_len: float, t_len: float) -> float:
    """How many ways there are to choose the gap of a link, as a factor on its area.

    A gap ``(dq, dt)`` has the chance weight ``1 / ((1 + dq) * (1 + dt))``. Over all gaps that fit, these
    weights sum to the product of two harmonic numbers, so the area times that product is a proper code.
    """
    return float(_harmonic(max(1.0, q_len)) * _harmonic(max(1.0, t_len)))


def log2_closer_gaps(area, q_len: float, t_len: float):
    """log2 of the number of gaps that fit and are at most this wide: ``(1 + dq) * (1 + dt) <= area``.

    The sum of ``min(t_len, area / (1 + dq))`` over ``dq``, with harmonic numbers for its tail.
    """
    q_len, t_len = max(1.0, q_len), max(1.0, t_len)
    area = np.clip(area, 1.0, q_len * t_len)
    return np.log2(area * (1.0 + _harmonic(np.minimum(q_len, area)) - _harmonic(np.maximum(1.0, area / t_len))))


def crowded_areas(gap_areas, excess) -> list[float]:
    """Gap areas of a chain times the number of ways to choose its members (`background_excess`)."""
    paid = [float(x) for x in excess]
    return [area * 2.0 ** (x + (paid[0] if k == 0 else 0.0)) for k, (area, x) in enumerate(zip(gap_areas, paid[1:]))]


def hit_segments(h: dict) -> list[tuple[int, int, int, int]]:
    """Aligned blocks ``(q_lo, q_hi, s_lo, s_hi)`` of a hit: one per exon of a chained hit."""
    segs = h.get("_segments")
    if segs:
        return segs
    qs, qe, ss, se = int(h["qstart"]), int(h["qend"]), int(h["sstart"]), int(h["send"])
    return [(min(qs, qe), max(qs, qe), min(ss, se), max(ss, se))]


class ReportedSegments:
    """Aligned blocks of the hits kept so far. Only blocks count: a chain does not cover its introns."""

    def __init__(self):
        self.box = np.empty((64, 4), dtype=np.int64)
        self.owner = np.empty(64, dtype=np.int64)
        self.n = 0
        self.size: list[tuple[int, int]] = []

    def add(self, segs) -> int:
        need = self.n + len(segs)
        if need > len(self.owner):
            self.box = np.resize(self.box, (2 * need, 4))
            self.owner = np.resize(self.owner, 2 * need)
        self.box[self.n : need] = segs
        self.owner[self.n : need] = len(self.size)
        self.n = need
        self.size.append(_segment_lengths(segs))
        return len(self.size) - 1

    def remove(self, k: int) -> None:
        keep = np.flatnonzero(self.owner[: self.n] != k)
        self.box[: len(keep)], self.owner[: len(keep)] = self.box[keep], self.owner[keep]
        self.n = len(keep)

    def same_as(self, segs, subject_only: bool = False) -> list[int]:
        """Kept hits that share at least half of the shorter aligned length with ``segs``, on both
        sequences (or on the subject alone)."""
        box, owner = self.box[: self.n], self.owner[: self.n]
        shared: dict[int, list[int]] = {}
        for q0, q1, s0, s1 in segs:
            ov_s = np.minimum(box[:, 3], s1) - np.maximum(box[:, 2], s0) + 1
            hit = ov_s > 0
            if not subject_only:
                ov_q = np.minimum(box[:, 1], q1) - np.maximum(box[:, 0], q0) + 1
                hit &= ov_q > 0
            for j in np.flatnonzero(hit).tolist():
                sums = shared.setdefault(int(owner[j]), [0, 0])
                sums[0] += 0 if subject_only else int(ov_q[j])
                sums[1] += int(ov_s[j])
        nq, ns = _segment_lengths(segs)
        return [
            k for k, (oq, os_) in sorted(shared.items())
            if os_ >= 0.5 * min(ns, self.size[k][1]) and (subject_only or oq >= 0.5 * min(nq, self.size[k][0]))
        ]


def _segment_lengths(segs) -> tuple[int, int]:
    return max(1, sum(x[1] - x[0] + 1 for x in segs)), max(1, sum(x[3] - x[2] + 1 for x in segs))


def keep_distinct(hits: list[dict], *, subject_only: bool = False) -> list[dict]:
    """Drop hits that repeat a better one, given best first: see `ReportedSegments.same_as`.

    A longer copy from inside a tile replaces a better-scoring one that the tile edge cut short. A chain
    that is dropped gives its members back, each to be judged by its own E-value: one that no other hit
    reports must not vanish because its neighbours are repeats.
    """
    reported, kept = ReportedSegments(), []
    queue = [(float(h["evalue"]), -float(h["bitscore"]), k, h) for k, h in enumerate(hits)]
    heapq.heapify(queue)
    count = len(queue)
    while queue:
        *_, h = heapq.heappop(queue)
        segs = hit_segments(h)
        size = _segment_lengths(segs)
        twins = reported.same_as(segs, subject_only)
        sides = (1,) if subject_only else (0, 1)
        bits = float(h["bitscore"])

        def replaces(k: int) -> bool:
            other, old = kept[k], reported.size[k]
            return (
                not h.get("_tile_cut", False) and bool(other.get("_tile_cut", False))
                and any(size[a] > old[a] for a in sides)
                and all(bits * size[a] >= float(other["bitscore"]) * old[a] for a in sides)
            )

        dropped = [h]
        if all(replaces(k) for k in twins):
            dropped = [kept[k] for k in twins]
            for k in twins:
                reported.remove(k)
                kept[k] = None
            reported.add(segs)
            kept.append(h)
        for m in (m for d in dropped for m in d.get("_members", ())):
            heapq.heappush(queue, (float(m["evalue"]), -float(m["bitscore"]), count, m))
            count += 1
    kept = [h for h in kept if h is not None]
    for h in kept:
        h.pop("_members", None)
    return kept


def _collinear_links(items, q_len: float, s_len: float, q_is_nuc: bool):
    """For every hit, the earlier hits it may continue: ``(indices, gains, kept fractions, gap areas)``.

    Also returns the excess bits of every hit (`background_excess`)."""
    qa, qb, sa, sb, bits = (np.asarray([it[k] for it in items], dtype=np.float64) for k in (0, 1, 2, 3, 5))
    lq, ls = np.maximum(1.0, qb - qa + 1), np.maximum(1.0, sb - sa + 1)
    rank = log2_rank(bits, qa, qb, sa, sb)
    log2_space = math.log2(max(1.0, q_len * s_len))
    choices = gap_choices(q_len, s_len)
    excess = background_excess(bits, rank, log2_space)
    links = []
    for v in range(len(items)):
        # Strict collinear extension on BOTH query and subject (leaves containment intact for dedup!)
        u = np.flatnonzero((qa[:v] < qa[v]) & (qb[:v] < qb[v]) & (sa[:v] < sa[v]) & (sb[:v] < sb[v]))
        ov_q, ov_s = np.maximum(0.0, qb[u] - qa[v] + 1), np.maximum(0.0, sb[u] - sa[v] + 1)
        kept = np.minimum(np.maximum(0.0, lq[v] - ov_q) / lq[v], np.maximum(0.0, ls[v] - ov_s) / ls[v])
        half_q, half_s = ov_q >= 0.5 * np.minimum(lq[u], lq[v]), ov_s >= 0.5 * np.minimum(ls[u], ls[v])
        if q_is_nuc:
            repeat = ((ov_q == 0) | (ov_s == 0)) & (half_q | half_s)
        else:
            repeat = ((ov_s == 0) & half_q) | ((ov_q == 0) & half_s)
        gap = (1.0 + np.maximum(0.0, sa[v] - sb[u] - 1)) * (1.0 + np.maximum(0.0, qa[v] - qb[u] - 1))
        area = choices * gap
        gain = kept * bits[v] - excess[v] - np.log2(area)
        ok = (kept > 0) & ~repeat & (gain > 0) & (log2_space - rank[u] - rank[v] > log2_closer_gaps(gap, q_len, s_len))
        links.append((u[ok], gain[ok], kept[ok], area[ok]))
    return links, excess


def _components(links) -> list[list[int]]:
    """Groups of hits connected by links, in order of their first hit."""
    root = list(range(len(links)))

    def find(k: int) -> int:
        while root[k] != k:
            root[k] = root[root[k]]
            k = root[k]
        return k

    for v, (u, *_) in enumerate(links):
        for w in {find(int(k)) for k in u}:
            a, b = sorted((find(v), w))
            root[b] = a
    groups: dict[int, list[int]] = {}
    for v in range(len(links)):
        groups.setdefault(find(v), []).append(v)
    return list(groups.values())


def chain_cross_tile_hsps(hits: list[dict], *, q_is_nuc: bool = False) -> list[dict]:
    """Global collinear cross-tile & spliced-exon DP chaining on exact full-chromosome coordinates.

    Stitches overlapping tile-cut fragments (giant proteins > 2,000 AA, 24 kb+ loci) AND bridges
    cross-tile introns via the exact same Karlin-Altschul logarithmic gap penalty & Erlang
    sum-statistics as blastx spliced chaining. Containment overlaps (same start on query/subject)
    are left untouched for downstream uncut-over-cut deduplication, and distinct multi-copy
    paralogous loci remain separate. A chained hit keeps its aligned blocks in ``_segments``, and
    only hits that lie on those blocks are absorbed, never hits inside its introns.
    """
    if len(hits) <= 1:
        return hits

    by_orient: dict[tuple[bool, bool], list[dict]] = {}
    for h in hits:
        qf = (int(h["qstart"]) <= int(h["qend"])) if q_is_nuc else True
        sf = int(h["sstart"]) <= int(h["send"])
        by_orient.setdefault((qf, sf), []).append(h)

    out: list[dict] = []
    for (qf, sf), grp in by_orient.items():
        if len(grp) <= 1:
            out.extend(grp)
            continue

        items = []
        for h in grp:
            ql = max(1, int(h["qlen"]))
            sl = max(1, int(h["slen"]))
            qs, qe = int(h["qstart"]), int(h["qend"])
            ss, se = int(h["sstart"]), int(h["send"])
            qa, qb = (qs, qe) if qf else (ql + 1 - qs, ql + 1 - qe)
            sa, sb = (ss, se) if sf else (sl + 1 - ss, sl + 1 - se)
            if qa > qb:
                qa, qb = qb, qa
            if sa > sb:
                sa, sb = sb, sa
            items.append((qa, qb, sa, sb, float(h["evalue"]), float(h["bitscore"]), h))
        items.sort(key=lambda x: (x[0], x[2], x[1], x[3], x[4], -x[5]))

        ql, sl = (max(int(it[6][k]) for it in items) for k in ("qlen", "slen"))
        links, excess = _collinear_links(items, float(ql), float(sl), q_is_nuc)
        bits = np.asarray([it[5] for it in items], dtype=np.float64) - excess
        score = np.full(len(items), -np.inf)  # best chain ending in each live hit
        prev = np.full(len(items), -1, dtype=np.int64)
        via = np.zeros(len(items), dtype=np.int64)  # position of that step in ``links``
        for members in _components(links):
            live = np.asarray(members, dtype=np.int64)
            stale = set(members)
            while len(live):
                # Removing hits only lowers the chains that ran through them.
                for v in live.tolist() if stale else ():
                    if v not in stale and int(prev[v]) not in stale:
                        continue
                    old = (score[v], prev[v])
                    u, gain = links[v][:2]
                    score[v], prev[v] = bits[v], -1
                    if len(u):
                        cand = score[u] + gain
                        k = int(np.argmax(cand))
                        if cand[k] > score[v]:
                            score[v], prev[v], via[v] = cand[k], u[k], k
                    if (score[v], prev[v]) != old:
                        stale.add(v)
                    else:
                        stale.discard(v)
                stale = set()
                best_end = int(live[np.argmax(score[live])])
                chain_loc = [best_end]
                while prev[chain_loc[-1]] >= 0:
                    chain_loc.append(int(prev[chain_loc[-1]]))
                chain_loc.reverse()

                accepted = False
                ev_c = bt_c = 0.0
                if len(chain_loc) >= 2:
                    ev_l = [items[u][4] for u in chain_loc]
                    bt_l = [items[u][5] for u in chain_loc]
                    fr_l = [1.0] + [float(links[v][2][via[v]]) for v in chain_loc[1:]]
                    ga_l = [float(links[v][3][via[v]]) for v in chain_loc[1:]]
                    ev_c, bt_c, accepted = erlang_chain_evalue_bits(ev_l, bt_l, crowded_areas(ga_l, excess[chain_loc]), fr_l)

                if accepted:
                    ch_items = [items[u] for u in chain_loc]
                    h0 = ch_items[0][6]
                    ql = max(1, int(h0["qlen"]))
                    sl = max(1, int(h0["slen"]))
                    qa_all, qb_all = ch_items[0][0], ch_items[-1][1]
                    sa_all, sb_all = ch_items[0][2], ch_items[-1][3]
                    qstart = qa_all if qf else (ql + 1 - qa_all)
                    qend = qb_all if qf else (ql + 1 - qb_all)
                    sstart = sa_all if sf else (sl + 1 - sa_all)
                    send = sb_all if sf else (sl + 1 - sb_all)

                    alen_sum = 0.0
                    nid_sum = 0.0
                    mm_sum = 0.0
                    go_sum = 0
                    for k_i, (it_k, fk) in enumerate(zip(ch_items, fr_l)):
                        hk = it_k[6]
                        lk = float(hk["length"])
                        alen_sum += fk * lk
                        nid_sum += fk * lk * (float(hk["pident"]) / 100.0)
                        mm_sum += fk * float(hk["mismatch"])
                        go_sum += int(round(fk * float(hk["gapopen"])))
                        if k_i > 0:
                            # Count cross-tile intron/gap transitions (not continuous tile-overlap seams)
                            prev_it = ch_items[k_i - 1]
                            if it_k[2] > prev_it[3] + 1:
                                go_sum += 1
                    alen_i = max(1, int(round(alen_sum)))
                    nid_i = min(alen_i, max(0, int(round(nid_sum))))
                    mm_i = min(alen_i - nid_i, max(0, int(round(mm_sum))))
                    pid_f = 100.0 * float(nid_i) / float(alen_i)

                    from ._outfmt import (
                        dna_frame as _dna_frame,
                        format_tblastn_frames as _fmt_tn_frames,
                        format_tblastx_frames as _fmt_tx_frames,
                        attach_alignment_fields as _attach_aln,
                    )
                    sfr_m = _dna_frame(sstart, send, sl)
                    qfr_m = _dna_frame(qstart, qend, ql) if q_is_nuc else 0
                    fr_m = _fmt_tx_frames(qstart, qend, ql, sstart, send, sl) if q_is_nuc else _fmt_tn_frames(sstart, send, sl)
                    merged = dict(h0)
                    merged.pop("_bs_fmt", None)
                    merged.update({
                        "pident": pid_f,
                        "length": alen_i,
                        "mismatch": mm_i,
                        "gapopen": go_sum,
                        "qstart": qstart,
                        "qend": qend,
                        "sstart": sstart,
                        "send": send,
                        "evalue": ev_c,
                        "bitscore": bt_c,
                        "qcovhsp": min(100.0, 100.0 * (abs(qend - qstart) + 1) / float(ql)),
                        "scovhsp": min(100.0, 100.0 * (abs(send - sstart) + 1) / float(sl)),
                        "frames": fr_m,
                        "qframe": qfr_m,
                        "sframe": sfr_m,
                        "_tile_cut": False,
                        "_segments": [seg for it_k in ch_items for seg in hit_segments(it_k[6])],
                        "_members": [it_k[6] for it_k in ch_items],
                    })
                    if any("n_fs" in it_k[6] for it_k in ch_items):
                        tot_fs = int(round(sum(int(it_k[6].get("n_fs", 0)) * fk for it_k, fk in zip(ch_items, fr_l))))
                        merged["n_fs"] = tot_fs
                        merged["frameshifts"] = tot_fs
                    if any("score" in it_k[6] for it_k in ch_items):
                        merged["score"] = int(round(sum(int(it_k[6].get("score", 0)) * fk for it_k, fk in zip(ch_items, fr_l))))
                    if "qaln" in h0 and "taln" in h0 and all("qaln" in it_k[6] and "taln" in it_k[6] for it_k in ch_items):
                        q_parts: list[str] = []
                        t_parts: list[str] = []
                        op_parts: list[np.ndarray] = []
                        exon_alns: list[tuple[int, int, str, str, np.ndarray | None]] = []
                        prot_frags: list[tuple[int, str, str]] = []
                        all_ops = all("_aln_ops" in it_k[6] for it_k in ch_items)
                        s_unit = 3
                        end_q = -1
                        end_s = -1
                        for k_i, it_k in enumerate(ch_items):
                            qa_k, qb_k, sa_k, sb_k, _, _, hk = it_k
                            qa_s, ta_s = str(hk["qaln"]), str(hk["taln"])
                            ops_k = np.asarray(hk["_aln_ops"], dtype=np.uint8) if all_ops else None
                            n_cols = len(qa_s)
                            q_cur = qa_k
                            s_cur = sa_k
                            ci_start = 0
                            dq_gap = 0
                            if k_i > 0:
                                # Skip the columns that repeat what is written already, up to (end_q, end_s). A
                                # spliced hit is written without its introns, so the subject position jumps at
                                # the start of each of its blocks.
                                blocks = sorted(
                                    (q0 if qf else ql + 1 - q1, s0 if sf else sl + 1 - s1) for q0, q1, s0, s1 in hit_segments(hk)
                                )
                                while ci_start < n_cols and (q_cur <= end_q or s_cur <= end_s):
                                    while len(blocks) > 1 and q_cur >= blocks[1][0]:
                                        blocks.pop(0)
                                        s_cur = max(s_cur, blocks[0][1] + (q_cur - blocks[0][0]) * (1 if q_is_nuc else s_unit))
                                    qc = qa_s[ci_start]
                                    tc = ta_s[ci_start]
                                    if qc != "-":
                                        op_c = int(ops_k[ci_start]) if (ops_k is not None and ci_start < len(ops_k)) else 1
                                        q_cur += (2 if op_c == 2 else (4 if op_c == 3 else 3)) if q_is_nuc else 1
                                    if tc != "-":
                                        s_cur += s_unit
                                    ci_start += 1
                                if ci_start >= n_cols:
                                    continue
                                dq_gap = max(0, q_cur - end_q - 1)
                            seg_q0_1b = q_cur
                            for ci in range(ci_start, n_cols):
                                qc = qa_s[ci]
                                tc = ta_s[ci]
                                if qc != "-":
                                    op_c = int(ops_k[ci]) if (ops_k is not None and ci < len(ops_k)) else 1
                                    q_cur += (2 if op_c == 2 else (4 if op_c == 3 else 3)) if q_is_nuc else 1
                                if tc != "-":
                                    s_cur += s_unit
                            qa_seg = qa_s[ci_start:]
                            ta_seg = ta_s[ci_start:]
                            ops_seg = ops_k[ci_start:].copy() if (all_ops and ops_k is not None) else None
                            seg_q1_1b = max(seg_q0_1b, q_cur - 1)
                            if q_is_nuc:
                                exon_alns.append((seg_q0_1b - 1, seg_q1_1b, qa_seg, ta_seg, ops_seg))
                                # For 1-nt or 2-nt inter-fragment seams, keep cumulative _aln_ops advance exact
                                # (+dq_gap nt) without injecting any synthetic 'X' residue into qseq!
                                if dq_gap in (1, 2) and all_ops:
                                    rem_nt = int(dq_gap)
                                    if ops_seg is not None:
                                        for _oi in range(len(ops_seg)):
                                            if rem_nt <= 0:
                                                break
                                            if qa_seg[_oi] != "-":
                                                if int(ops_seg[_oi]) == 1:
                                                    ops_seg[_oi] = 3  # +4 nt = +3 + 1 nt
                                                    rem_nt -= 1
                                                elif int(ops_seg[_oi]) == 2:
                                                    ops_seg[_oi] = 1  # +3 nt = +2 + 1 nt
                                                    rem_nt -= 1
                                    if rem_nt > 0 and op_parts:
                                        prev_ops = op_parts[-1]
                                        prev_qa = q_parts[-1]
                                        for _oi in range(len(prev_ops) - 1, -1, -1):
                                            if rem_nt <= 0:
                                                break
                                            if prev_qa[_oi] != "-":
                                                if int(prev_ops[_oi]) == 1:
                                                    prev_ops[_oi] = 3
                                                    rem_nt -= 1
                                                elif int(prev_ops[_oi]) == 2:
                                                    prev_ops[_oi] = 1
                                                    rem_nt -= 1
                            else:
                                prot_frags.append((seg_q0_1b - 1, qa_seg, ta_seg))
                            q_parts.append(qa_seg)
                            t_parts.append(ta_seg)
                            if all_ops and ops_seg is not None:
                                op_parts.append(ops_seg)
                            end_q = max(end_q, q_cur - 1, qb_k)
                            end_s = max(end_s, s_cur - 1, sb_k)
                        q_full = "".join(q_parts)
                        t_full = "".join(t_parts)
                        # Attach real aligned exon strings/CIGAR/BTOP WITHOUT overwriting the 12-column
                        # summary fields (strict 12-col projection invariance; zero synthetic 'X' residues!).
                        _attach_aln(merged, q_full, t_full)
                        if all_ops and op_parts:
                            merged["_aln_ops"] = np.concatenate(op_parts)
                        if q_is_nuc and exon_alns:
                            merged["_exon_alns"] = exon_alns
                        elif (not q_is_nuc) and prot_frags:
                            merged["_prot_frags"] = prot_frags
                    out.append(merged)
                    # Tile-overlap copies that lie on the merged chain's own blocks are the same alignment.
                    covered = ReportedSegments()
                    covered.add(merged["_segments"])
                    gone = set(chain_loc)
                    for u in live.tolist():
                        qa_u, qb_u, sa_u, sb_u = items[u][:4]
                        if u not in gone and qa_u >= qa_all and qb_u <= qb_all and sa_u >= sa_all and sb_u <= sb_all:
                            if covered.same_as(hit_segments(items[u][6])):
                                gone.add(u)
                else:
                    out.append(items[best_end][6])
                    gone = {best_end}
                dead = np.fromiter(gone, np.int64, len(gone))
                score[dead] = -np.inf
                live = live[~np.isin(live, dead)]
                stale = gone

    return out
