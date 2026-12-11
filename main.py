import os
import sys
from bisect import bisect_right


def solve_weight(items, W):
    # Dense DP over capacities. items: list of (w, v). n*W <= 2_000_000.
    # Exact pruning: of items sharing one weight w, at most W//w can ever
    # fit, so only the W//w largest values of that weight can be used.
    # (Big win when W is small and N large, e.g. N=20000, W=60.)
    by_weight = {}
    for w, v in items:
        by_weight.setdefault(w, []).append(v)
    pruned = []
    for w, vals in by_weight.items():
        vals.sort(reverse=True)
        pruned.extend((w, v) for v in vals[: W // w])
    dp = [0] * (W + 1)
    for w, v in pruned:
        # dp_new[c] = max(dp[c], dp[c-w] + v) for c >= w; RHS built first.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, W, total_value):
    # Dense DP over values: min weight to reach each value.
    INF = 1 << 62
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    ans = 0
    for val in range(total_value, -1, -1):
        if dp[val] <= W:
            ans = val
            break
    return ans


def _enum_pruned(items):
    # All subset (weight, value) pairs, pruned to non-dominated ones,
    # sorted by weight with strictly increasing value.
    pairs = [(0, 0)]
    for w, v in items:
        new = [(pw + w, pv + v) for pw, pv in pairs]
        merged = pairs + new
        merged.sort()
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    left = _enum_pruned(items[:half])
    right = _enum_pruned(items[half:])
    r_weights = [p[0] for p in right]
    r_values = [p[1] for p in right]
    ans = 0
    for lw, lv in left:
        if lw > W:
            continue
        i = bisect_right(r_weights, W - lw) - 1
        if i >= 0:
            tot = lv + r_values[i]
            if tot > ans:
                ans = tot
    return ans


def solve_sparse(items, W):
    # Pareto frontier fallback (should not be needed per the rules).
    pairs = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        if not cand:
            continue
        merged = pairs + cand
        merged.sort()
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def solve_case(items, W):
    # items already filtered: weight <= W and value > 0.
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    if n <= 30:
        return solve_mitm(items, W)
    if n * W <= 2000000:
        return solve_weight(items, W)
    if n * total_v <= 2000000:
        return solve_value(items, W, total_v)
    return solve_sparse(items, W)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        names = sorted(os.listdir("/input"))
        in_name = names[0]
        in_path = os.path.join("/input", in_name)
        stem = in_name[:-3] if in_name.endswith(".in") else in_name
        out_path = os.path.join("/output", stem + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(in_path, "rb") as f:
        data = f.read().split()
    it = iter(data)
    t = int(next(it))
    out_lines = []
    for _ in range(t):
        n = int(next(it))
        W = int(next(it))
        items = []
        for _ in range(n):
            w = int(next(it))
            v = int(next(it))
            if 0 < v and w <= W:
                items.append((w, v))
        out_lines.append(str(solve_case(items, W)))
    with open(out_path, "w") as f:
        f.write("\n".join(out_lines))
        if out_lines:
            f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
