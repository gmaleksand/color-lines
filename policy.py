import numpy as np
from numba import njit

WINDOWS = []
for _dr, _dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
    for _r in range(9):
        for _c in range(9):
            if 0 <= _r + 4 * _dr < 9 and 0 <= _c + 4 * _dc < 9:
                WINDOWS.append([(_r + _i * _dr) * 9 + _c + _i * _dc
                                for _i in range(5)])
WINDOWS = np.asarray(WINDOWS, dtype=np.int16)
WINDOWS_FLAT = np.ascontiguousarray(WINDOWS.reshape(-1))

_through = [[] for _ in range(81)]
for _w, _cells in enumerate(WINDOWS):
    for _p in _cells:
        _through[_p].append(_w)
CELL_WINDOWS = np.full((81, max(len(_ws) for _ws in _through)), -1,
                       dtype=np.int16)
for _p, _ws in enumerate(_through):
    CELL_WINDOWS[_p, :len(_ws)] = _ws
N_CELL_WINDOWS = np.array([len(_ws) for _ws in _through], dtype=np.int16)

NEIGHBORS = np.empty((81, 4), dtype=np.int16)
for _p in range(81):
    _r, _c = divmod(_p, 9)
    for _j, (_dr, _dc) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
        _rr, _cc = _r + _dr, _c + _dc
        NEIGHBORS[_p, _j] = (_rr * 9 + _cc if 0 <= _rr < 9 and 0 <= _cc < 9
                             else _p)

RAY_BACK = np.full((81, 4, 8), -1, dtype=np.int16)
RAY_FWD = np.full((81, 4, 8), -1, dtype=np.int16)
N_BACK = np.zeros((81, 4), dtype=np.int16)
N_FWD = np.zeros((81, 4), dtype=np.int16)
for _p in range(81):
    _r, _c = divmod(_p, 9)
    for _j, (_dr, _dc) in enumerate(((0, 1), (1, 0), (1, 1), (1, -1))):
        for _step in range(1, 9):
            _rr, _cc = _r - _step * _dr, _c - _step * _dc
            if not (0 <= _rr < 9 and 0 <= _cc < 9):
                break
            RAY_BACK[_p, _j, _step - 1] = _rr * 9 + _cc
            N_BACK[_p, _j] += 1
        for _step in range(1, 9):
            _rr, _cc = _r + _step * _dr, _c + _step * _dc
            if not (0 <= _rr < 9 and 0 <= _cc < 9):
                break
            RAY_FWD[_p, _j, _step - 1] = _rr * 9 + _cc
            N_FWD[_p, _j] += 1

MONO = np.zeros(256, dtype=np.int16)
for _c in range(1, 8):
    MONO[1 << _c] = _c
BIT = np.array([0] + [1 << _c for _c in range(1, 8)], dtype=np.int16)
PBITS = np.array([np.uint64(1) << np.uint64(_k) for _k in range(64)],
                 dtype=np.uint64)

ROOM = 1.2
SPRAWL = 0.1749201519459942
STUCK = 0.15104473694978854
BLOCKED = 0.5245071261947328
CLEAR = 90.0
QROOM = 0.0
FORK = 0.0
CGATE = 99.0
TUNED_WEIGHTS = np.array([1.2430000621532056, 9.89853431273412, 32.0,
                          0.9152404662602716, 0.4570147378532552,
                          ROOM, SPRAWL, STUCK, BLOCKED, CLEAR, QROOM, 0.0,
                          FORK, CGATE])

NW = len(WINDOWS)


@njit(cache=True)
def pockets(b, state, sizes, queue, reach):
    state.fill(-2)
    for p in range(81):
        if b[p] == 0:
            state[p] = -1
    reach.fill(np.uint64(0))
    n = 0
    for p in range(81):
        if state[p] != -1:
            continue
        state[p] = n
        queue[0] = p
        head, tail = 0, 1
        while head < tail:
            q = queue[head]
            head += 1
            for j in range(4):
                v = NEIGHBORS[q, j]
                t = state[v]
                queue[tail] = v
                tail += 1 if t == -1 else 0
                state[v] = n if t == -1 else t
        sizes[n] = tail
        n += 1
    for p in range(81):
        if b[p]:
            r = np.uint64(0)
            for j in range(4):
                v = NEIGHBORS[p, j]
                if state[v] >= 0:
                    r |= PBITS[state[v]]
            reach[p] = r
    return n


HEAP_MIN_K = 160


@njit(cache=True, inline='always')
def hless(s0, k0, s1, k1):
    return s0 < s1 or (s0 == s1 and k0 > k1)


@njit(cache=True, inline='always')
def heap_push(hs, hk, n, k, score, key):
    if n < k:
        i = n
        n += 1
        while i > 0:
            p = (i - 1) >> 1
            if not hless(score, key, hs[p], hk[p]):
                break
            hs[i] = hs[p]
            hk[i] = hk[p]
            i = p
    elif score > hs[0]:
        i = 0
        while True:
            l = 2 * i + 1
            if l >= n:
                break
            r = l + 1
            c = l if r >= n or not hless(hs[r], hk[r], hs[l], hk[l]) else r
            if not hless(hs[c], hk[c], score, key):
                break
            hs[i] = hs[c]
            hk[i] = hk[c]
            i = c
    else:
        return n
    hs[i] = score
    hk[i] = key
    return n


@njit(cache=True)
def heap_sort(hs, hk, n):
    for end in range(n - 1, 0, -1):
        score = hs[end]
        key = hk[end]
        hs[end] = hs[0]
        hk[end] = hk[0]
        i = 0
        while True:
            l = 2 * i + 1
            if l >= end:
                break
            r = l + 1
            c = l if r >= end or not hless(hs[r], hk[r], hs[l], hk[l]) else r
            if not hless(hs[c], hk[c], score, key):
                break
            hs[i] = hs[c]
            hk[i] = hk[c]
            i = c
        hs[i] = score
        hk[i] = key


@njit(cache=True, inline='always')
def window_mask_count(b, w):
    o = w * 5
    v0 = b[WINDOWS_FLAT[o]]
    v1 = b[WINDOWS_FLAT[o + 1]]
    v2 = b[WINDOWS_FLAT[o + 2]]
    v3 = b[WINDOWS_FLAT[o + 3]]
    v4 = b[WINDOWS_FLAT[o + 4]]
    m = BIT[v0] | BIT[v1] | BIT[v2] | BIT[v3] | BIT[v4]
    n = (v0 != 0) + (v1 != 0) + (v2 != 0) + (v3 != 0) + (v4 != 0)
    return MONO[m], n


@njit(cache=True, inline='always')
def window_is_holed(r0, r1, r2, r3, r4, cid, colour, state, donors):
    bit = PBITS[cid]
    cnt = (((r0 & bit) != 0) + ((r1 & bit) != 0) + ((r2 & bit) != 0)
           + ((r3 & bit) != 0) + ((r4 & bit) != 0))
    return donors[colour, cid] == cnt


@njit(cache=True)
def plans_bound(b, preview, weights, stock, best, wcol, wcnt, live, disc):
    empties = stock_of(b, stock)
    n_live = window_tables(b, wcol, wcnt, live)
    for c in range(1, 8):
        missing = 5.0 - stock[c] - weights[4] * preview[c]
        disc[c] = weights[3] ** (missing if missing > 0.0 else 0.0)
    plans = plans_from_tables(b, weights, disc, best, wcol, wcnt, live,
                              n_live)
    return plans, empties, n_live


@njit(cache=True)
def stock_of(b, stock):
    stock.fill(0)
    empties = 0
    for p in range(81):
        c = b[p]
        if c == 0:
            empties += 1
        else:
            stock[c] += 1
    return empties


@njit(cache=True)
def window_tables(b, wcol, wcnt, live):
    n_live = 0
    for w in range(NW):
        colour, count = window_mask_count(b, w)
        wcol[w] = colour
        wcnt[w] = count
        if colour and count > 1 and count < 5:
            live[n_live] = w
            n_live += 1
    return n_live


@njit(cache=True)
def move_disc(preview, weights, stock, disc):
    for c in range(1, 8):
        missing = 5.0 - stock[c] - weights[4] * preview[c]
        disc[c] = weights[3] ** (missing if missing > 0.0 else 0.0)


@njit(cache=True)
def plans_from_tables(b, weights, disc, best, wcol, wcnt, live, n_live):
    best.fill(0.0)
    plans = 0.0
    for i in range(n_live):
        w = live[i]
        colour = wcol[w]
        share = weights[wcnt[w] - 2] * disc[colour] / wcnt[w]
        o5 = w * 5
        q0 = WINDOWS_FLAT[o5]
        q1 = WINDOWS_FLAT[o5 + 1]
        q2 = WINDOWS_FLAT[o5 + 2]
        q3 = WINDOWS_FLAT[o5 + 3]
        q4 = WINDOWS_FLAT[o5 + 4]
        if share > best[q0] and b[q0] == colour:
            plans += share - best[q0]
            best[q0] = share
        if share > best[q1] and b[q1] == colour:
            plans += share - best[q1]
            best[q1] = share
        if share > best[q2] and b[q2] == colour:
            plans += share - best[q2]
            best[q2] = share
        if share > best[q3] and b[q3] == colour:
            plans += share - best[q3]
            best[q3] = share
        if share > best[q4] and b[q4] == colour:
            plans += share - best[q4]
            best[q4] = share
    return plans


@njit(cache=True)
def evaluate_tail(b, weights, state, sizes, queue, reach, stock, donors, best,
                  wcol, wcnt, live, n_live, disc, empties, preview):
    n_pockets = pockets(b, state, sizes, queue, reach)
    trapped = 0
    for p in range(81):
        if b[p] and reach[p] == 0:
            trapped += 1

    need_donors = False
    for i in range(n_live):
        if stock[wcol[live[i]]] >= 5:
            need_donors = True
            break
    if need_donors:
        donors.fill(0)
        for p in range(81):
            c = b[p]
            if c:
                seen = np.uint64(0)
                for j in range(4):
                    cid = state[NEIGHBORS[p, j]]
                    if cid >= 0:
                        bit = PBITS[cid]
                        if not (seen & bit):
                            seen |= bit
                            donors[c, cid] += 1

    best.fill(0.0)
    plans = 0.0
    gift = 0.0
    fcol = np.zeros(81, np.int8)
    fcnt = np.zeros(81, np.int8)
    for i in range(n_live):
        w = live[i]
        colour = wcol[w]
        count = wcnt[w]
        if count == 4:
            gift += preview[colour]
        value = weights[count - 2] * disc[colour]
        o5 = w * 5
        q0 = WINDOWS_FLAT[o5]
        q1 = WINDOWS_FLAT[o5 + 1]
        q2 = WINDOWS_FLAT[o5 + 2]
        q3 = WINDOWS_FLAT[o5 + 3]
        q4 = WINDOWS_FLAT[o5 + 4]
        if stock[colour] >= 5:
            r0 = reach[q0]
            r1 = reach[q1]
            r2 = reach[q2]
            r3 = reach[q3]
            r4 = reach[q4]
            holes = 0
            last_cid = -1
            last = False
            if b[q0] == 0:
                last_cid = state[q0]
                last = window_is_holed(r0, r1, r2, r3, r4, last_cid, colour,
                                       state, donors)
                if last:
                    holes += 1
            for k in range(1, 5):
                q = WINDOWS_FLAT[o5 + k]
                if b[q] != 0:
                    continue
                cid = state[q]
                if cid != last_cid:
                    last = window_is_holed(r0, r1, r2, r3, r4, cid, colour,
                                           state, donors)
                    last_cid = cid
                if last:
                    holes += 1
            value *= weights[8] ** holes
        share = value / count
        if share > best[q0] and b[q0] == colour:
            plans += share - best[q0]
            best[q0] = share
        if share > best[q1] and b[q1] == colour:
            plans += share - best[q1]
            best[q1] = share
        if share > best[q2] and b[q2] == colour:
            plans += share - best[q2]
            best[q2] = share
        if share > best[q3] and b[q3] == colour:
            plans += share - best[q3]
            best[q3] = share
        if share > best[q4] and b[q4] == colour:
            plans += share - best[q4]
            best[q4] = share
        if count == 4:
            hole = -1
            if b[q0] == 0:
                hole = q0
            elif b[q1] == 0:
                hole = q1
            elif b[q2] == 0:
                hole = q2
            elif b[q3] == 0:
                hole = q3
            elif b[q4] == 0:
                hole = q4
            if hole >= 0:
                if fcol[hole] == 0:
                    fcol[hole] = colour
                    fcnt[hole] = 1
                elif fcol[hole] == colour:
                    fcnt[hole] += 1

    fork = 0
    for h in range(81):
        if fcnt[h] >= 2:
            fork += fcnt[h] - 1
    sprawl = float(empties)
    if empties:
        inv = 1.0 / float(empties)
        for cid in range(n_pockets):
            sprawl -= sizes[cid] * sizes[cid] * inv
    return (plans + weights[5] * empties - weights[6] * sprawl
            - weights[7] * trapped + weights[10] * empties * empties
            + (weights[11] * gift / empties if empties else 0.0)
            + weights[12] * fork)


@njit(cache=True)
def evaluate_into(b, preview, weights, state, sizes, queue, reach, stock,
                  donors, best, wcol, wcnt, live, disc):
    plans, empties, n_live = plans_bound(b, preview, weights, stock, best,
                                         wcol, wcnt, live, disc)
    return evaluate_tail(b, weights, state, sizes, queue, reach, stock, donors,
                         best, wcol, wcnt, live, n_live, disc, empties, preview)


@njit(cache=True)
def evaluate(b, preview, weights):
    state = np.empty(81, np.int16)
    sizes = np.zeros(81, np.int16)
    queue = np.empty(82, np.int16)
    reach = np.zeros(81, np.uint64)
    stock = np.zeros(8, np.int16)
    donors = np.zeros((8, 81), np.int16)
    best = np.zeros(81, np.float64)
    wcol = np.zeros(NW, np.int16)
    wcnt = np.zeros(NW, np.int16)
    live = np.zeros(NW, np.int16)
    disc = np.zeros(8, np.float64)
    return evaluate_into(b, preview, weights, state, sizes, queue, reach,
                         stock, donors, best, wcol, wcnt, live, disc)


@njit(cache=True)
def clear_after_move(b, dst):
    colour = b[dst]
    if colour == 0:
        return 0
    n = 0
    for d in range(4):
        left = 0
        for i in range(N_BACK[dst, d]):
            if b[RAY_BACK[dst, d, i]] != colour:
                break
            left += 1
        right = 0
        for i in range(N_FWD[dst, d]):
            if b[RAY_FWD[dst, d, i]] != colour:
                break
            right += 1
        if left + right >= 4:
            b[dst] = 0
            for i in range(left):
                b[RAY_BACK[dst, d, i]] = 0
            for i in range(right):
                b[RAY_FWD[dst, d, i]] = 0
            n += 1 + left + right
    return n


@njit(cache=True)
def clear_record(b, dst, cols, cells):
    colour = b[dst]
    if colour == 0:
        return 0, 0
    n = 0
    nrec = 0
    for d in range(4):
        left = 0
        for i in range(N_BACK[dst, d]):
            if b[RAY_BACK[dst, d, i]] != colour:
                break
            left += 1
        right = 0
        for i in range(N_FWD[dst, d]):
            if b[RAY_FWD[dst, d, i]] != colour:
                break
            right += 1
        if left + right >= 4:
            v = b[dst]
            if v:
                cols[nrec] = v
                cells[nrec] = dst
                nrec += 1
            b[dst] = 0
            for i in range(left):
                p = RAY_BACK[dst, d, i]
                v = b[p]
                if v:
                    cols[nrec] = v
                    cells[nrec] = p
                    nrec += 1
                b[p] = 0
            for i in range(right):
                p = RAY_FWD[dst, d, i]
                v = b[p]
                if v:
                    cols[nrec] = v
                    cells[nrec] = p
                    nrec += 1
                b[p] = 0
            n += 1 + left + right
    return n, nrec

@njit(cache=True)
def search_scratch():
    return (np.empty(81, np.int16),
            np.zeros(81, np.int16),
            np.empty(82, np.int16),
            np.zeros(81, np.uint64),
            np.zeros(8, np.int16),
            np.zeros((8, 81), np.int16),
            np.zeros(81, np.float64),
            np.zeros(NW, np.int16),
            np.zeros(NW, np.int16),
            np.zeros(NW, np.int16),
            np.zeros(8, np.float64),
            np.zeros(8, np.int16),
            np.zeros(NW, np.int16),
            np.zeros(NW, np.int64),
            np.zeros(512, np.int16),
            np.zeros(512, np.int16),
            np.zeros(512, np.int16),
            np.zeros(20, np.int8),
            np.zeros(20, np.int16),
            np.zeros(8, np.float64),
            np.zeros(8, np.int64))


@njit(cache=True)
def base_tables(b, preview, weights, wcol, wcnt, base_live, base_stock,
                disc_base):
    empties0 = stock_of(b, base_stock)
    n_blive = window_tables(b, wcol, wcnt, base_live)
    move_disc(preview, weights, base_stock, disc_base)
    return empties0, n_blive


@njit(cache=True)
def begin_candidate(b, after, src, dst, stock, base_stock, wcol, wcnt, live,
                    base_live, n_blive, stamp, gen, touched, owcol, owcnt,
                    cols, cells, empties0, preview, weights, disc_base, seen,
                    disc):
    after[:] = b
    stock[:] = base_stock
    empties = empties0
    n_touch = 0
    for n in range(N_CELL_WINDOWS[src]):
        w = CELL_WINDOWS[src, n]
        if stamp[w] != gen:
            stamp[w] = gen
            owcol[n_touch] = wcol[w]
            owcnt[n_touch] = wcnt[w]
            touched[n_touch] = w
            n_touch += 1
    for n in range(N_CELL_WINDOWS[dst]):
        w = CELL_WINDOWS[dst, n]
        if stamp[w] != gen:
            stamp[w] = gen
            owcol[n_touch] = wcol[w]
            owcnt[n_touch] = wcnt[w]
            touched[n_touch] = w
            n_touch += 1

    after[dst] = b[src]
    after[src] = 0
    cleared, nrec = clear_record(after, dst, cols, cells)
    for j in range(nrec):
        stock[cols[j]] -= 1
        empties += 1
        p = cells[j]
        for n in range(N_CELL_WINDOWS[p]):
            w = CELL_WINDOWS[p, n]
            if stamp[w] != gen:
                stamp[w] = gen
                owcol[n_touch] = wcol[w]
                owcnt[n_touch] = wcnt[w]
                touched[n_touch] = w
                n_touch += 1

    for j in range(n_touch):
        w = touched[j]
        colour, count = window_mask_count(after, w)
        wcol[w] = colour
        wcnt[w] = count

    for j in range(nrec):
        c = cols[j]
        if seen[c] != gen:
            seen[c] = gen
            missing = 5.0 - stock[c] - weights[4] * preview[c]
            disc[c] = weights[3] ** (missing if missing > 0.0 else 0.0)

    n_live = 0
    for j in range(n_blive):
        w = base_live[j]
        if stamp[w] != gen:
            live[n_live] = w
            n_live += 1
    for j in range(n_touch):
        w = touched[j]
        if wcol[w] and wcnt[w] > 1 and wcnt[w] < 5:
            live[n_live] = w
            n_live += 1

    return cleared, empties, n_live, n_touch


@njit(cache=True, inline='always')
def end_candidate(wcol, wcnt, touched, owcol, owcnt, n_touch, seen, gen,
                  disc, disc_base):
    for j in range(n_touch):
        w = touched[j]
        wcol[w] = owcol[j]
        wcnt[w] = owcnt[j]
    for c in range(1, 8):
        if seen[c] == gen:
            disc[c] = disc_base[c]


@njit(cache=True)
def value_table(stock, preview, weights):
    vtab = np.zeros((8, 6), np.float64)
    for c in range(1, 8):
        missing = max(0.0, 5.0 - stock[c] - weights[4] * preview[c])
        disc = weights[3] ** missing
        vtab[c, 2] = weights[0] * disc
        vtab[c, 3] = weights[1] * disc
        vtab[c, 4] = weights[2] * disc
        vtab[c, 5] = 1000.0
    return vtab


@njit(cache=True)
def candidates(b, preview, weights, k):
    state = np.empty(81, np.int16)
    sizes = np.zeros(81, np.int16)
    queue = np.empty(82, np.int16)
    reach = np.zeros(81, np.uint64)
    pockets(b, state, sizes, queue, reach)

    stock = np.zeros(8, np.int16)
    empties = np.empty(81, np.int16)
    ebit = np.zeros(81, np.uint64)
    n_empty = 0
    for p in range(81):
        if b[p] == 0:
            empties[n_empty] = p
            ebit[p] = PBITS[state[p]]
            n_empty += 1
        else:
            stock[b[p]] += 1

    vtab = value_table(stock, preview, weights)

    mask = np.zeros(NW, np.int16)
    cnt = np.zeros(NW, np.int16)
    counts = np.zeros((NW, 8), np.int16)
    now = np.zeros(NW, np.float64)
    for w in range(NW):
        o = w * 5
        v0 = b[WINDOWS_FLAT[o]]
        v1 = b[WINDOWS_FLAT[o + 1]]
        v2 = b[WINDOWS_FLAT[o + 2]]
        v3 = b[WINDOWS_FLAT[o + 3]]
        v4 = b[WINDOWS_FLAT[o + 4]]
        m = BIT[v0] | BIT[v1] | BIT[v2] | BIT[v3] | BIT[v4]
        n = (v0 != 0) + (v1 != 0) + (v2 != 0) + (v3 != 0) + (v4 != 0)
        mask[w] = m
        cnt[w] = n
        now[w] = vtab[MONO[m], n]
        counts[w, v0] += 1
        counts[w, v1] += 1
        counts[w, v2] += 1
        counts[w, v3] += 1
        counts[w, v4] += 1

    gain = np.zeros((81, 8), np.float64)
    for t in range(n_empty):
        dst = empties[t]
        for n in range(N_CELL_WINDOWS[dst]):
            w = CELL_WINDOWS[dst, n]
            m0 = mask[w]
            c0 = cnt[w]
            for c in range(1, 8):
                gain[dst, c] += (vtab[MONO[m0 | BIT[c]], c0 + 1] - now[w])

    heap = k >= HEAP_MIN_K
    nheap = 0
    cut = -1e30
    if heap:
        hs = np.empty(k, np.float64)
        hk = np.empty(k, np.int16)
    else:
        scores = np.full(k, -1e30)
        srcs = np.full(k, -1, np.int16)
        dsts = np.full(k, -1, np.int16)
    gone = np.zeros(NW, np.float64)
    delta = np.zeros(NW, np.float64)
    corr = np.zeros(81, np.float64)
    for src in range(81):
        colour = b[src]
        if colour == 0 or reach[src] == 0:
            continue
        bit = BIT[colour]
        lost = 0.0
        for n in range(N_CELL_WINDOWS[src]):
            w = CELL_WINDOWS[src, n]
            before = vtab[MONO[mask[w]], cnt[w] + 1] - now[w]
            counts[w, colour] -= 1
            cnt[w] -= 1
            if counts[w, colour] == 0:
                mask[w] = mask[w] & (255 ^ bit)
            gone[w] = vtab[MONO[mask[w]], cnt[w]]
            lost += gone[w] - now[w]
            delta[w] = (vtab[MONO[mask[w] | bit], cnt[w] + 1] - gone[w]) - before
            for j in range(5):
                corr[WINDOWS[w, j]] += delta[w]

        for t in range(n_empty):
            dst = empties[t]
            if not (reach[src] & ebit[dst]):
                continue
            score = lost + gain[dst, colour] + corr[dst]
            if score <= cut:
                continue
            if heap:
                nheap = heap_push(hs, hk, nheap, k, score,
                                  np.int16((src << 7) | dst))
                cut = hs[0] if nheap == k else -1e30
            else:
                pos = k - 1
                while pos > 0 and score > scores[pos - 1]:
                    scores[pos] = scores[pos - 1]
                    srcs[pos] = srcs[pos - 1]
                    dsts[pos] = dsts[pos - 1]
                    pos -= 1
                scores[pos] = score
                srcs[pos] = src
                dsts[pos] = dst
                cut = scores[k - 1]

        for n in range(N_CELL_WINDOWS[src]):
            w = CELL_WINDOWS[src, n]
            counts[w, colour] += 1
            cnt[w] += 1
            mask[w] = mask[w] | bit
            for j in range(5):
                corr[WINDOWS[w, j]] -= delta[w]
    if heap:
        heap_sort(hs, hk, nheap)
        srcs = np.empty(k, np.int16)
        for i in range(nheap):
            srcs[i] = hk[i] >> 7
            hk[i] = hk[i] & 127
        for i in range(nheap, k):
            srcs[i] = -1
            hk[i] = -1
        dsts = hk
    return srcs, dsts


@njit(cache=True)
def select_move(b, next3, weights, k):
    preview = np.zeros(8, np.float64)
    for c in next3:
        if c:
            preview[c] += 1.0
    srcs, dsts = candidates(b, preview, weights, k)

    (state, sizes, queue, reach, stock, donors, best, wcol, wcnt, live, disc,
     base_stock, base_live, stamp, touched, owcol, owcnt, cols, cells,
     disc_base, seen) = search_scratch()
    empties0, n_blive = base_tables(b, preview, weights, wcol, wcnt, base_live,
                                    base_stock, disc_base)
    disc[:] = disc_base

    best_val, best_src, best_dst = -1e30, -1, -1
    after = b.copy()
    for i in range(k):
        src, dst = srcs[i], dsts[i]
        if src < 0:
            break
        cleared, empties, n_live, n_touch = begin_candidate(
            b, after, src, dst, stock, base_stock, wcol, wcnt, live, base_live,
            n_blive, stamp, i + 1, touched, owcol, owcnt, cols, cells,
            empties0, preview, weights, disc_base, seen, disc)
        bonus = (weights[9] * (cleared + 3.0) / 8.0
                 if cleared and empties < weights[13] else 0.0)
        plans = plans_from_tables(after, weights, disc, best, wcol, wcnt, live,
                                  n_live)
        if (plans + weights[5] * empties + weights[10] * empties * empties
                + (weights[11] * 3.0 * n_live / empties
                   if weights[11] > 0 and empties else 0.0)
                + (weights[12] * n_live * 0.5 if weights[12] > 0 else 0.0)
                + bonus > best_val):
            value = evaluate_tail(after, weights, state, sizes, queue, reach,
                                  stock, donors, best, wcol, wcnt, live,
                                  n_live, disc, empties, preview) + bonus
            if value > best_val:
                best_val, best_src, best_dst = value, src, dst
        end_candidate(wcol, wcnt, touched, owcol, owcnt, n_touch, seen,
                      i + 1, disc, disc_base)
    return best_src, best_dst


class Policy:
    def __init__(self, k=64, weights=None):
        self.k = int(k)
        weights = TUNED_WEIGHTS if weights is None else weights
        self.weights = np.array(weights, dtype=np.float64)
        if self.weights.size < len(TUNED_WEIGHTS):
            self.weights = np.concatenate(
                [self.weights,
                 TUNED_WEIGHTS[self.weights.size:]])
        if not 1 <= self.k <= 6561:
            raise ValueError('k must be between 1 and 6561')

    def get_action(self, board, next3):
        b = np.asarray(board, dtype=np.int8).reshape(81)
        src, dst = select_move(b, np.asarray(next3, dtype=np.int64),
                               self.weights, self.k)
        return None if src < 0 else (int(src), int(dst))
