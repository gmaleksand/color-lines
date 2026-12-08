import numpy as np
from numba import njit

import policy as C
import policy_slow as S


@njit(cache=True)
def select_move(b, next3, weights, k, m, mub):
    vals, srcs, dsts = S.shortlist(b, next3, weights, k, m)
    best, best_src, best_dst = -1e30, -1, -1
    after = b.copy()
    for i in range(len(vals)):
        src, dst = srcs[i], dsts[i]
        if src < 0:
            break
        if m <= 0 and vals[i] + mub <= best:
            break
        after[:] = b
        after[dst], after[src] = after[src], 0
        C.clear_after_move(after, dst)
        total = vals[i] + S.marginal(after, next3, weights)
        if total > best:
            best, best_src, best_dst = total, src, dst
    return best_src, best_dst


class Policy(C.Policy):

    def __init__(self, k=96, m=6, mub=0.0, weights=None, fork=None,
                 gate=None):
        super().__init__(k=k, weights=weights)
        if fork is not None:
            self.weights[12] = float(fork)
        if gate is not None:
            self.weights[13] = float(gate)
        self.m = int(m)
        self.mub = float(mub)

    def get_action(self, board, next3):
        b = np.asarray(board, dtype=np.int8).reshape(81)
        src, dst = select_move(b, np.asarray(next3, dtype=np.int64),
                               self.weights, self.k, self.m, self.mub)
        return None if src < 0 else (int(src), int(dst))
