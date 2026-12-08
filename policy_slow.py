import numpy as np
from numba import njit

import policy as C


@njit(cache=True, inline='always')
def holes_rel(b, w, drow, state, reach, donors):
    o5 = w * 5
    q0 = C.WINDOWS_FLAT[o5]
    q1 = C.WINDOWS_FLAT[o5 + 1]
    q2 = C.WINDOWS_FLAT[o5 + 2]
    q3 = C.WINDOWS_FLAT[o5 + 3]
    q4 = C.WINDOWS_FLAT[o5 + 4]
    r0 = reach[q0]
    r1 = reach[q1]
    r2 = reach[q2]
    r3 = reach[q3]
    r4 = reach[q4]
    n = 0
    last_cid = -1
    last = False
    for k in range(5):
        q = C.WINDOWS[w, k]
        if b[q] != 0:
            continue
        cid = state[q]
        if cid != last_cid:
            bit = C.PBITS[cid]
            cnt = (((r0 & bit) != 0) + ((r1 & bit) != 0) + ((r2 & bit) != 0)
                   + ((r3 & bit) != 0) + ((r4 & bit) != 0))
            last = donors[drow, cid] == cnt
            last_cid = cid
        if last:
            n += 1
    return n


@njit(cache=True)
def marginal(b, next3, weights):
    weights = np.asarray(weights, np.float64)
    stock = np.zeros(8, np.int16)
    empties = np.zeros(81, np.int32)
    balls = np.zeros(81, np.int32)
    n_empty = 0
    n_balls = 0
    for p in range(81):
        v = b[p]
        if v == 0:
            empties[n_empty] = p
            n_empty += 1
        else:
            balls[n_balls] = p
            n_balls += 1
            stock[v] += 1
    if n_empty == 0:
        return 0.0

    supply = np.zeros(8, np.float64)
    supply_plus = np.zeros(8, np.float64)
    for c in range(1, 8):
        supply[c] = weights[3] ** max(0.0, 5.0 - float(stock[c]))
        supply_plus[c] = weights[3] ** max(0.0, 5.0 - float(stock[c] + 1))

    live_w = np.zeros(C.NW, np.int16)
    live_c = np.zeros(C.NW, np.int8)
    live_n = np.zeros(C.NW, np.int8)
    live_v = np.zeros(C.NW, np.float64)
    n_live = 0
    wmask = np.zeros(C.NW, np.int16)
    wcnt = np.zeros(C.NW, np.int16)
    for w in range(C.NW):
        o5 = w * 5
        v0 = b[C.WINDOWS_FLAT[o5]]
        v1 = b[C.WINDOWS_FLAT[o5 + 1]]
        v2 = b[C.WINDOWS_FLAT[o5 + 2]]
        v3 = b[C.WINDOWS_FLAT[o5 + 3]]
        v4 = b[C.WINDOWS_FLAT[o5 + 4]]
        m = C.BIT[v0] | C.BIT[v1] | C.BIT[v2] | C.BIT[v3] | C.BIT[v4]
        n = (v0 != 0) + (v1 != 0) + (v2 != 0) + (v3 != 0) + (v4 != 0)
        wmask[w] = m
        wcnt[w] = n
        colour = C.MONO[m]
        if colour == 0 or n < 2 or n >= 5:
            continue
        live_w[n_live] = w
        live_c[n_live] = colour
        live_n[n_live] = n
        live_v[n_live] = weights[n - 2] * supply[colour]
        n_live += 1

    rel = np.zeros(8, np.int16)
    n_rel = 0
    for c in range(1, 8):
        if stock[c] >= 4:
            rel[c] = n_rel + 1
            n_rel += 1

    colours = np.zeros(3, np.int64)
    n_colours = 0
    for j in range(3):
        c = next3[j]
        if c == 0:
            continue
        seen = False
        for u in range(n_colours):
            if colours[u] == c:
                seen = True
        if not seen:
            colours[n_colours] = c
            n_colours += 1

    none = np.zeros(8, np.float64)
    base = C.evaluate(b, none, weights)

    pocket_of = np.empty(81, np.int16)
    sizes = np.empty(81, np.int16)
    queue = np.empty(82, np.int16)
    reach = np.zeros(81, np.uint64)
    donors = np.zeros((7, 64), np.int16)
    top_val = np.zeros(81, np.float64)
    touched = np.zeros(81, np.int64)
    joined = np.zeros(81, np.int64)
    join_val = np.zeros(81, np.float64)
    inlist = np.zeros(81, np.int64)
    cand = np.zeros(81, np.int32)
    through = np.zeros(C.NW, np.int64)
    around = np.zeros(20, np.int64)
    join_w = np.zeros(160, np.int16)
    join_n = np.zeros(160, np.int8)
    gain = np.zeros(8, np.float64)
    after = b.copy()

    n0 = C.pockets(b, pocket_of, sizes, queue, reach)
    base_sq = 0
    for cid in range(n0):
        base_sq += sizes[cid] * sizes[cid]
    base_trapped = 0
    for t in range(n_balls):
        if reach[balls[t]] == 0:
            base_trapped += 1
    if n_rel:
        for t in range(n_balls):
            q = balls[t]
            rq = reach[q]
            if rq:
                drow = rel[b[q]] - 1
                if drow >= 0:
                    for cid in range(n0):
                        if rq & C.PBITS[cid]:
                            donors[drow, cid] += 1

    pcell_n = np.zeros(81, np.int32)
    pball_n = np.zeros(81, np.int32)
    for t in range(n_empty):
        pcell_n[pocket_of[empties[t]]] += 1
    for t in range(n_balls):
        rq = reach[balls[t]]
        for cid in range(n0):
            if rq & C.PBITS[cid]:
                pball_n[cid] += 1
    pcell_start = np.zeros(81, np.int32)
    pball_start = np.zeros(81, np.int32)
    tot = 0
    for cid in range(n0):
        pcell_start[cid] = tot
        tot += pcell_n[cid]
    pballs_at = 0
    for cid in range(n0):
        pball_start[cid] = pballs_at
        pballs_at += pball_n[cid]
    pcells = np.zeros(81, np.int32)
    pballs = np.zeros(max(pballs_at, 1), np.int32)
    reach_save = np.zeros(max(pballs_at, 1), np.uint64)
    at = pcell_start.copy()
    for t in range(n_empty):
        q = empties[t]
        cid = pocket_of[q]
        pcells[at[cid]] = q
        at[cid] += 1
    at = pball_start.copy()
    for t in range(n_balls):
        q = balls[t]
        rq = reach[q]
        for cid in range(n0):
            if rq & C.PBITS[cid]:
                pballs[at[cid]] = q
                reach_save[at[cid]] = rq
                at[cid] += 1

    gaps = float(n_empty - 1)
    gaps_worth = weights[5] * gaps
    acc = 0.0

    for i in range(n_empty):
        p = empties[i]
        pstamp = p + 1
        P = pocket_of[p]

        pocket_of[p] = -2
        n_comp = 0
        comp_sq = 0
        for j in range(4):
            x = C.NEIGHBORS[p, j]
            if pocket_of[x] != P:
                continue
            cid = n0 + n_comp
            n_comp += 1
            queue[0] = x
            pocket_of[x] = cid
            head, tail = 0, 1
            while head < tail:
                y = queue[head]
                head += 1
                for k in range(4):
                    z = C.NEIGHBORS[y, k]
                    if pocket_of[z] == P:
                        pocket_of[z] = cid
                        queue[tail] = z
                        tail += 1
            sizes[cid] = tail
            comp_sq += tail * tail

        trapped = base_trapped
        if n_rel:
            for r in range(n_rel):
                for u in range(n_comp):
                    donors[r, n0 + u] = 0
        for u in range(pball_n[P]):
            q = pballs[pball_start[P] + u]
            rq = np.uint64(0)
            for k in range(4):
                cid = pocket_of[C.NEIGHBORS[q, k]]
                if cid >= 0:
                    rq |= C.PBITS[cid]
            reach[q] = rq
            if rq == 0:
                trapped += 1
            elif n_rel:
                drow = rel[b[q]] - 1
                if drow >= 0:
                    for u in range(n_comp):
                        if rq & C.PBITS[n0 + u]:
                            donors[drow, n0 + u] += 1
        rq = np.uint64(0)
        for k in range(4):
            cid = pocket_of[C.NEIGHBORS[p, k]]
            if cid >= 0:
                rq |= C.PBITS[cid]
        reach[p] = rq
        if rq == 0:
            trapped += 1

        sprawl = gaps
        if gaps:
            sprawl -= (base_sq - sizes[P] * sizes[P] + comp_sq) / gaps
        gaps_worth_p = gaps_worth
        sprawl_penalty = weights[6] * sprawl
        trapped_penalty = weights[7] * trapped

        n_around = 0
        for t in range(C.N_CELL_WINDOWS[p]):
            w = C.CELL_WINDOWS[p, t]
            through[w] = pstamp
            around[n_around] = w
            n_around += 1

        n_cand = 0
        for li in range(n_live):
            w = live_w[li]
            if through[w] == pstamp:
                continue
            colour = live_c[li]
            value = live_v[li]
            if stock[colour] >= 5:
                value *= weights[8] ** holes_rel(b, w, rel[colour] - 1,
                                                pocket_of, reach, donors)
            share = value / live_n[li]
            o5 = w * 5
            for j in range(5):
                q = C.WINDOWS_FLAT[o5 + j]
                if b[q] != colour:
                    continue
                if touched[q] != pstamp:
                    touched[q] = pstamp
                    top_val[q] = share
                    if inlist[q] != pstamp:
                        inlist[q] = pstamp
                        cand[n_cand] = q
                        n_cand += 1
                elif share > top_val[q]:
                    top_val[q] = share

        for u in range(n_colours):
            colour = colours[u]
            cstamp = 8 * pstamp + colour
            after[p] = colour

            n_join = 0
            completes = False
            bit = C.BIT[colour]
            for t in range(n_around):
                w = around[t]
                win_colour = C.MONO[wmask[w] | bit]
                if win_colour == 0:
                    continue
                count = wcnt[w] + 1
                if count < 2:
                    continue
                if count >= 5:
                    completes = True
                    break
                join_w[n_join] = w
                join_n[n_join] = count
                n_join += 1
            if completes:
                C.clear_after_move(after, p)
                gain[colour] = C.evaluate(after, none, weights) - base
                after[:] = b
                continue

            for li in range(n_live):
                if live_c[li] != colour or through[live_w[li]] == pstamp:
                    continue
                join_w[n_join] = live_w[li]
                join_n[n_join] = live_n[li]
                n_join += 1

            in_stock = stock[colour] + 1
            discount = in_stock >= 5
            drow = rel[colour] - 1
            if discount:
                for u in range(n_comp):
                    if reach[p] & C.PBITS[n0 + u]:
                        donors[drow, n0 + u] += 1
            for t in range(n_join):
                w = join_w[t]
                value = weights[join_n[t] - 2] * supply_plus[colour]
                if discount:
                    value *= weights[8] ** holes_rel(after, w, drow, pocket_of,
                                                    reach, donors)
                share = value / join_n[t]
                o5 = w * 5
                for k in range(5):
                    q = C.WINDOWS_FLAT[o5 + k]
                    if joined[q] != cstamp:
                        joined[q] = cstamp
                        join_val[q] = 0.0
                        if inlist[q] != pstamp:
                            inlist[q] = pstamp
                            cand[n_cand] = q
                            n_cand += 1
                    if after[q] == colour and share > join_val[q]:
                        join_val[q] = share
            if discount:
                for u in range(n_comp):
                    if reach[p] & C.PBITS[n0 + u]:
                        donors[drow, n0 + u] -= 1

            plans = 0.0
            for t in range(n_cand):
                q = cand[t]
                if touched[q] == pstamp and b[q] != colour:
                    kept = top_val[q]
                else:
                    kept = 0.0
                if joined[q] == cstamp and join_val[q] > kept:
                    plans += join_val[q]
                else:
                    plans += kept
            gain[colour] = (plans + gaps_worth_p - sprawl_penalty
                            - trapped_penalty - base)
            after[p] = 0

        for u in range(pcell_n[P]):
            pocket_of[pcells[pcell_start[P] + u]] = P
        for u in range(pball_n[P]):
            k = pball_start[P] + u
            reach[pballs[k]] = reach_save[k]
        reach[p] = np.uint64(0)

        for j in range(3):
            c = next3[j]
            if c != 0:
                acc += gain[c]
    return acc / float(n_empty)


@njit(cache=True)
def shortlist(b, next3, weights, k, m):
    preview = np.zeros(8, np.float64)
    for c in next3:
        if c:
            preview[c] += 1.0
    srcs_all, dsts_all = C.candidates(b, preview, weights, k)

    keep = k if m <= 0 else min(m, k)
    vals = np.full(keep, -1e30)
    srcs = np.full(keep, -1, np.int16)
    dsts = np.full(keep, -1, np.int16)

    (state, sizes, queue, reach, stock, donors, best, wcol, wcnt, live, disc,
     base_stock, base_live, stamp, touched, owcol, owcnt, cols, cells,
     disc_base, seen) = C.search_scratch()
    empties0, n_blive = C.base_tables(b, preview, weights, wcol, wcnt,
                                      base_live, base_stock, disc_base)
    disc[:] = disc_base

    after = b.copy()
    for i in range(k):
        src, dst = srcs_all[i], dsts_all[i]
        if src < 0:
            break
        cleared, empties, n_live, n_touch = C.begin_candidate(
            b, after, src, dst, stock, base_stock, wcol, wcnt, live, base_live,
            n_blive, stamp, i + 1, touched, owcol, owcnt, cols, cells,
            empties0, preview, weights, disc_base, seen, disc)
        bonus = (weights[9] * (cleared + 3.0) / 8.0
                 if cleared and empties < weights[13] else 0.0)
        plans = C.plans_from_tables(after, weights, disc, best, wcol, wcnt,
                                    live, n_live)
        if (plans + weights[5] * empties
                + weights[10] * empties * empties
                + (weights[11] * 3.0 * n_live / empties
                   if weights[11] > 0 and empties else 0.0)
                + (weights[12] * n_live * 0.5 if weights[12] > 0 else 0.0)
                + bonus > vals[keep - 1]):
            value = C.evaluate_tail(after, weights, state, sizes, queue, reach,
                                    stock, donors, best, wcol, wcnt, live,
                                    n_live, disc, empties, preview) + bonus
            if value > vals[keep - 1]:
                pos = keep - 1
                while pos > 0 and value > vals[pos - 1]:
                    vals[pos] = vals[pos - 1]
                    srcs[pos] = srcs[pos - 1]
                    dsts[pos] = dsts[pos - 1]
                    pos -= 1
                vals[pos] = value
                srcs[pos] = src
                dsts[pos] = dst
        C.end_candidate(wcol, wcnt, touched, owcol, owcnt, n_touch, seen,
                        i + 1, disc, disc_base)
    return vals, srcs, dsts


@njit(cache=True)
def select_move(b, next3, weights, k, m):
    vals, srcs, dsts = shortlist(b, next3, weights, k, m)
    best, best_src, best_dst = -1e30, -1, -1
    after = b.copy()
    for i in range(len(vals)):
        src, dst = srcs[i], dsts[i]
        if src < 0:
            break
        after[:] = b
        after[dst], after[src] = after[src], 0
        C.clear_after_move(after, dst)
        value = vals[i] + marginal(after, next3, weights)
        if value > best:
            best, best_src, best_dst = value, src, dst
    return best_src, best_dst


class Policy(C.Policy):

    def __init__(self, k=96, m=0, weights=None):
        super().__init__(k=k, weights=weights)
        self.m = int(m)

    def get_action(self, board, next3):
        b = np.asarray(board, dtype=np.int8).reshape(81)
        src, dst = select_move(b, np.asarray(next3, dtype=np.int64),
                               self.weights, self.k, self.m)
        return None if src < 0 else (int(src), int(dst))

