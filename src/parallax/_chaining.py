"""Zero-GPU pure-Python Karlin-Altschul / Erlang cross-tile and spliced HSP chaining helpers."""
from __future__ import annotations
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


def chain_cross_tile_hsps(hits: list[dict], *, q_is_nuc: bool = False) -> list[dict]:
    """Global collinear cross-tile & spliced-exon DP chaining on exact full-chromosome coordinates.

    Stitches overlapping tile-cut fragments (giant proteins > 2,000 AA, 24 kb+ loci) AND bridges
    cross-tile introns via the exact same Karlin-Altschul logarithmic gap penalty & Erlang
    sum-statistics as blastx spliced chaining. Containment overlaps (same start on query/subject)
    are left untouched for downstream uncut-over-cut deduplication, and distinct multi-copy
    paralogous loci remain separate.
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

        remaining = list(range(len(items)))
        while remaining:
            m = len(remaining)
            dp_sc = [items[remaining[u]][5] for u in range(m)]
            dp_prev = [-1] * m
            dp_frac = [1.0] * m
            dp_area = [1.0] * m

            for v in range(1, m):
                qa_v, qb_v, sa_v, sb_v, _, b_v, _ = items[remaining[v]]
                lq_v = max(1, qb_v - qa_v + 1)
                ls_v = max(1, sb_v - sa_v + 1)
                for u in range(v):
                    qa_u, qb_u, sa_u, sb_u, _, _, _ = items[remaining[u]]
                    # Strict collinear extension on BOTH query and subject (leaves containment intact for dedup!)
                    if not (qa_v > qa_u and qb_v > qb_u and sa_v > sa_u and sb_v > sb_u):
                        continue
                    lq_u = max(1, qb_u - qa_u + 1)
                    ls_u = max(1, sb_u - sa_u + 1)
                    ov_q = max(0, qb_u - qa_v + 1)
                    ov_s = max(0, sb_u - sa_v + 1)
                    dq = max(0, qa_v - qb_u - 1)
                    ds = max(0, sa_v - sb_u - 1)
                    fq = max(0.0, float(lq_v - ov_q)) / float(lq_v)
                    fs = max(0.0, float(ls_v - ov_s)) / float(ls_v)
                    if fq <= 0.0 or fs <= 0.0:
                        continue
                    if not q_is_nuc:
                        if ov_s == 0 and ov_q >= 0.5 * min(lq_u, lq_v):
                            continue
                        if ov_q == 0 and ov_s >= 0.5 * min(ls_u, ls_v):
                            continue
                    else:
                        if (ov_q == 0 or ov_s == 0) and (
                            ov_q >= 0.5 * min(lq_u, lq_v) or ov_s >= 0.5 * min(ls_u, ls_v)
                        ):
                            continue
                    f_v = min(fq, fs)
                    area_uv = 4.0 * float(1 + ds) * float(1 + dq)
                    gain = f_v * b_v - math.log2(area_uv)
                    if gain <= 0.0:
                        continue
                    cand = dp_sc[u] + gain
                    if cand > dp_sc[v]:
                        dp_sc[v] = cand
                        dp_prev[v] = u
                        dp_frac[v] = f_v
                        dp_area[v] = area_uv

            best_end = max(range(m), key=lambda u: dp_sc[u])
            chain_loc = []
            cur = best_end
            while cur >= 0:
                chain_loc.append(cur)
                cur = dp_prev[cur]
            chain_loc.reverse()

            accepted = False
            ev_c = bt_c = 0.0
            if len(chain_loc) >= 2:
                ev_l = [items[remaining[u]][4] for u in chain_loc]
                bt_l = [items[remaining[u]][5] for u in chain_loc]
                fr_l = [1.0] + [dp_frac[chain_loc[k]] for k in range(1, len(chain_loc))]
                ga_l = [dp_area[chain_loc[k]] for k in range(1, len(chain_loc))]
                ev_c, bt_c, accepted = erlang_chain_evalue_bits(ev_l, bt_l, ga_l, fr_l)

            if accepted:
                ch_items = [items[remaining[u]] for u in chain_loc]
                fr_l = [1.0] + [dp_frac[chain_loc[k]] for k in range(1, len(chain_loc))]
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
                            # Exact coordinate walk: skip columns overlapping previously emitted (end_q, end_s)
                            while ci_start < n_cols and (q_cur <= end_q or s_cur <= end_s):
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
                used = set(chain_loc)
                # Also drop any intermediate tile-overlap copies wholly contained in the merged chain
                next_rem = []
                for u in range(m):
                    if u in used:
                        continue
                    qa_u, qb_u, sa_u, sb_u = items[remaining[u]][:4]
                    if qa_u >= qa_all and qb_u <= qb_all and sa_u >= sa_all and sb_u <= sb_all:
                        continue
                    next_rem.append(remaining[u])
                remaining = next_rem
            else:
                out.append(items[remaining[best_end]][6])
                remaining.pop(best_end)

    return out
