import numpy as np
from numba import njit

import policy as C

N_CANDIDATES = 96


@njit(cache=True, inline='always')
def window_plan(b, w):
    colour = 0
    count = 0
    for j in range(5):
        v = b[C.WINDOWS[w, j]]
        if v:
            if colour and colour != v:
                return 0, 0
            colour = v
            count += 1
    if count < 2:
        return 0, 0
    return colour, count


@njit(cache=True)
def blocked(b, w, colour, comp, reach, donors, inventory):
    n = 0
    for k in range(5):
        q = C.WINDOWS[w, k]
        if b[q] != 0:
            continue
        cid = comp[q]
        bit = np.uint64(1) << np.uint64(cid)
        spare = donors[colour, cid]
        for u in range(5):
            o = C.WINDOWS[w, u]
            if b[o] == colour and reach[o] & bit:
                spare -= 1
        if spare == 0 and inventory >= 5:
            n += 1
    return n


@njit(cache=True)
def marginal(b, next3, weights):
    stock = np.zeros(8, np.int16)        # balls per colour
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
        supply[c] = weights[6] ** max(0.0, 5.0 - float(stock[c]))
        supply_plus[c] = weights[6] ** max(0.0, 5.0 - float(stock[c] + 1))

    live_w = np.zeros(140, np.int16)
    live_c = np.zeros(140, np.int8)
    live_n = np.zeros(140, np.int8)
    live_v = np.zeros(140, np.float64)
    n_live = 0
    for w in range(len(C.WINDOWS)):
        colour, count = window_plan(b, w)
        if colour == 0 or count >= 5:
            continue
        live_w[n_live] = w
        live_c[n_live] = colour
        live_n[n_live] = count
        live_v[n_live] = weights[count - 2] * supply[colour]
        n_live += 1

    need_donors = False
    for i in range(n_live):
        if stock[live_c[i]] >= 5:
            need_donors = True
            break
    for j in range(3):
        c = next3[j]
        if c != 0 and stock[c] >= 4:
            need_donors = True

    colours = np.zeros(3, np.int64)      # distinct colours among next3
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

    comp = np.empty(81, np.int16)        # pocket id of an empty cell
    sizes = np.empty(81, np.int16)
    queue = np.empty(81, np.int16)
    reach = np.zeros(81, np.uint64)      # pockets a ball can walk into
    donors = np.zeros((8, 81), np.int16)
    bits = np.zeros(64, np.uint64)
    top_val = np.zeros(81, np.float64)   # best plan value per ball
    touched = np.zeros(81, np.int64)     # stamps, so nothing has to be cleared
    joined = np.zeros(81, np.int64)
    join_val = np.zeros(81, np.float64)
    through = np.zeros(140, np.int64)    # stamp: window contains p
    around = np.zeros(20, np.int64)      # windows containing p
    join_w = np.zeros(160, np.int16)     # windows the new ball improves
    join_n = np.zeros(160, np.int8)
    gain = np.zeros(8, np.float64)
    no_spawn = np.zeros(8, np.float64)

    base = C.evaluate(b, no_spawn, weights)
    after = b.copy()
    discount_pockets = weights[11] > 0
    acc = 0.0

    for i in range(n_empty):
        p = empties[i]
        stamp = p + 1

        after[p] = 1
        n_comp = C.components_into(after, comp, sizes, queue, reach)
        after[p] = 0
        for cid in range(n_comp):
            bits[cid] = np.uint64(1) << np.uint64(cid)
        if need_donors:
            donors.fill(0)
        stuck = 1 if reach[p] == 0 else 0
        for t in range(n_balls):
            q = balls[t]
            if reach[q] == 0:
                stuck += 1
            elif need_donors:
                for cid in range(n_comp):
                    if reach[q] & bits[cid]:
                        donors[b[q], cid] += 1

        gaps = n_empty - 1
        sprawl = float(gaps)
        for cid in range(n_comp):
            sprawl -= sizes[cid] * sizes[cid] / float(gaps)
        gaps_worth = weights[3] * gaps
        sprawl_penalty = weights[4] * sprawl
        stuck_penalty = weights[5] * stuck

        n_around = 0
        for t in range(C.N_CELL_WINDOWS[p]):
            w = C.CELL_WINDOWS[p, t]
            through[w] = stamp
            around[n_around] = w
            n_around += 1

        for li in range(n_live):
            w = live_w[li]
            if through[w] == stamp:
                continue                 # re-read below, per colour
            colour = live_c[li]
            value = live_v[li]
            if discount_pockets and stock[colour] >= 5:
                value *= weights[12] ** blocked(b, w, colour, comp, reach,
                                                donors, stock[colour])
            cand = value / live_n[li]
            for j in range(5):
                q = C.WINDOWS[w, j]
                if b[q] != colour:
                    continue
                if touched[q] != stamp:
                    touched[q] = stamp
                    top_val[q] = cand
                elif cand > top_val[q]:
                    top_val[q] = cand

        for u in range(n_colours):
            colour = colours[u]
            cstamp = 8 * stamp + colour
            after[p] = colour

            n_join = 0
            completes = False
            for t in range(n_around):
                w = around[t]
                win_colour, count = window_plan(after, w)
                if win_colour == 0:
                    continue             # through p, so it is monochrome in `colour`
                if count >= 5:
                    completes = True
                    break
                join_w[n_join] = w
                join_n[n_join] = count
                n_join += 1
            if completes:
                C.clear_after_move(after, p)
                gain[colour] = C.evaluate(after, no_spawn, weights) - base
                after[:] = b
                continue
            for li in range(n_live):
                if live_c[li] != colour or through[live_w[li]] == stamp:
                    continue
                join_w[n_join] = live_w[li]
                join_n[n_join] = live_n[li]
                n_join += 1

            in_stock = stock[colour] + 1
            discount = discount_pockets and in_stock >= 5
            if discount and need_donors:
                for cid in range(n_comp):
                    if reach[p] & bits[cid]:
                        donors[colour, cid] += 1
            for t in range(n_join):
                w = join_w[t]
                value = weights[join_n[t] - 2] * supply_plus[colour]
                if discount:
                    value *= weights[12] ** blocked(after, w, colour, comp,
                                                    reach, donors, in_stock)
                cand = value / join_n[t]
                for k in range(5):
                    q = C.WINDOWS[w, k]
                    if joined[q] != cstamp:
                        joined[q] = cstamp
                        join_val[q] = 0.0
                    if after[q] == colour and cand > join_val[q]:
                        join_val[q] = cand
            if discount and need_donors:
                for cid in range(n_comp):
                    if reach[p] & bits[cid]:
                        donors[colour, cid] -= 1

            plans = 0.0
            for q in range(81):
                if touched[q] == stamp and b[q] != colour:
                    best = top_val[q]
                else:
                    # Nothing to keep: no plan here, or the plan is re-priced below.
                    best = 0.0
                if joined[q] == cstamp and join_val[q] > best:
                    plans += join_val[q]
                else:
                    plans += best
            gain[colour] = (plans + gaps_worth - sprawl_penalty
                            - stuck_penalty - base)
            after[p] = 0

        for j in range(3):
            c = next3[j]
            if c != 0:
                acc += gain[c]
    return acc / float(n_empty)


class Policy(C.Policy):

    def __init__(self, weights=None):
        super().__init__(N_CANDIDATES, weights)

    def get_action(self, board, next3):
        b = np.asarray(board, dtype=np.int8).reshape(81)
        src, dst = select_move(b, np.asarray(next3, dtype=np.int64), self.weights)
        return None if src < 0 else (int(src), int(dst))


@njit(cache=True)
def select_move(b, next3, weights):
    preview = np.zeros(8, np.float64)
    for c in next3:
        if c:
            preview[c] += 1.0
    sources, dests = C.candidates(b, preview, weights, N_CANDIDATES)
    best, best_src, best_dst = -1e30, -1, -1
    for i in range(N_CANDIDATES):
        src, dst = sources[i], dests[i]
        if src < 0:
            break
        after = b.copy()
        after[dst], after[src] = after[src], 0
        cleared = C.clear_after_move(after, dst)
        value = C.evaluate(after, preview, weights)
        if cleared:
            value += weights[9] * (cleared + 3.0) / 8.0
        value += marginal(after, next3, weights)
        if value > best:
            best, best_src, best_dst = value, src, dst
    return best_src, best_dst
