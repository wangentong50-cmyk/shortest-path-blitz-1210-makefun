import gc
import os
import sys
from _heapq import heappop, heappush
from _json import make_scanner

gc.disable()


class _Ctx:
    object_hook = None
    object_pairs_hook = None
    parse_float = float
    parse_int = int
    parse_constant = float
    strict = True


def main():
    try:
        name = os.listdir("/input")[0]
        in_path = "/input/" + name
        out_path = "/output/" + name[:-3] + ".out"
    except Exception:
        in_path = sys.argv[1]
        out_path = sys.argv[2]

    data = open(in_path, "rb").read()

    # Parse all integers with the C JSON scanner: separators become commas.
    txt = data.translate(bytes.maketrans(b" \n", b",,"))
    if txt.endswith(b","):
        txt = txt[:-1]
    nums = make_scanner(_Ctx())("[" + txt.decode() + "]", 0)[0]
    n = nums[0]
    m = nums[1]
    q = nums[2]
    ans = [-1] * q

    if not m:
        i = 3
        for qi in range(q):
            if nums[i] == nums[i + 1]:
                ans[qi] = 0
            i += 2
    else:
        e = 3 + 3 * m
        # Adjacency with each edge packed into one int: (v << 40) | w
        # (w <= 10**12 < 2**40).
        adj = [[] for _ in range(n)]
        it = iter(nums[3:e])
        for u, v, w in zip(it, it, it):
            adj[u].append((v << 40) | w)

        # Group queries by source; each query packed as (t << 16) | index.
        by_source = {}
        i = e
        for qi in range(q):
            s = nums[i]
            code = (nums[i + 1] << 16) | qi
            i += 2
            lst = by_source.get(s)
            if lst is None:
                by_source[s] = [code]
            else:
                lst.append(code)

        inf = 1 << 62
        mask = (1 << 40) - 1
        need = bytearray(n)
        pop = heappop
        push = heappush
        # With many sources a fresh dist list per source costs more than
        # resetting only the touched nodes; with few sources fresh is faster.
        reuse = len(by_source) * n > 400000

        # Pick the search by graph shape, from a strided weight sample.
        # Mostly-light weights (ties / road grid): bucket Dijkstra keyed by
        # dist >> shift, width tied to the median weight, so bucket appends
        # replace most heap pushes. Otherwise binary-heap Dijkstra, plus
        # indegree-1 inlining on chain/fan-out shapes (below).
        sample = sorted(nums[5:e:3 * max(1, m // 256)])
        light = 0
        for w in sample:
            if w <= 2048:
                light += 1
        shift = -1
        if not reuse and light * 10 >= len(sample) * 9:
            med = sample[len(sample) // 2]
            shift = med.bit_length() - 2
            if shift < 0:
                shift = 0
            elif shift > 10:
                shift = 10

        indeg1 = None
        if shift < 0 and len(by_source) <= 16:
            lens = list(map(len, adj))
            # Chain-like (most nodes out-degree 1) or a huge hub: many
            # nodes then have indegree 1, and such a node's distance is
            # final the moment its sole predecessor settles, so it can be
            # settled inline instead of through the heap.
            if lens.count(1) * 5 > n * 3 or max(lens) * 4 > n:
                from collections import Counter

                indeg1 = bytearray(n)
                for v, c in Counter(nums[4:e:3]).items():
                    if c == 1:
                        indeg1[v] = 1

        dist = [inf] * n if reuse else None
        for s, targets in by_source.items():
            remaining = 0
            for code in targets:
                t = code >> 16
                if t == s:
                    ans[code & 65535] = 0
                elif not need[t]:
                    need[t] = 1
                    remaining += 1
            if remaining:
                if reuse:
                    touched = [s]
                else:
                    dist = [inf] * n
                dist[s] = 0
                if shift >= 0:
                    # Bucket Dijkstra. A bucket is final once emptied:
                    # any other path to its nodes goes through a node in
                    # this or a later bucket, so it cannot improve them
                    # after the bucket closes. Targets are therefore
                    # counted at bucket close, not on pop. The bucket
                    # stays in the dict while processed so same-bucket
                    # improvements append to the same list.
                    buckets = {0: [s]}
                    bheap = [0]
                    while bheap and remaining:
                        cur = pop(bheap)
                        lst = buckets.get(cur)
                        if lst is None:
                            continue
                        settled = 0
                        while lst:
                            u = lst.pop()
                            d = dist[u]
                            if d >> shift != cur:
                                continue
                            if need[u]:
                                need[u] = 0
                                settled += 1
                            for code in adj[u]:
                                v = code >> 40
                                nd = d + (code & mask)
                                if nd < dist[v]:
                                    dist[v] = nd
                                    if adj[v] or need[v]:
                                        b = nd >> shift
                                        bl = buckets.get(b)
                                        if bl is None:
                                            buckets[b] = [v]
                                            push(bheap, b)
                                        else:
                                            bl.append(v)
                        del buckets[cur]
                        remaining -= settled
                elif indeg1 is not None:
                    # Heap keys packed as (dist << 15) | node (N < 2**15).
                    heap = [s]
                    stack = []
                    while heap or stack:
                        if stack:
                            u = stack.pop()
                            d = dist[u]
                        else:
                            key = pop(heap)
                            u = key & 32767
                            d = key >> 15
                            if d != dist[u]:
                                continue
                        if need[u]:
                            need[u] = 0
                            remaining -= 1
                            if not remaining:
                                break
                        for code in adj[u]:
                            v = code >> 40
                            nd = d + (code & mask)
                            if nd < dist[v]:
                                if reuse and dist[v] == inf:
                                    touched.append(v)
                                dist[v] = nd
                                if adj[v] or need[v]:
                                    if indeg1[v]:
                                        stack.append(v)
                                    else:
                                        push(heap, (nd << 15) | v)
                elif reuse:
                    heap = [s]
                    while heap:
                        key = pop(heap)
                        u = key & 32767
                        d = key >> 15
                        if d != dist[u]:
                            continue
                        if need[u]:
                            remaining -= 1
                            if not remaining:
                                break
                        for code in adj[u]:
                            v = code >> 40
                            nd = d + (code & mask)
                            if nd < dist[v]:
                                if dist[v] == inf:
                                    touched.append(v)
                                dist[v] = nd
                                if adj[v] or need[v]:
                                    push(heap, (nd << 15) | v)
                else:
                    heap = [s]
                    while heap:
                        key = pop(heap)
                        u = key & 32767
                        d = key >> 15
                        if d != dist[u]:
                            continue
                        if need[u]:
                            remaining -= 1
                            if not remaining:
                                break
                        for code in adj[u]:
                            v = code >> 40
                            nd = d + (code & mask)
                            if nd < dist[v]:
                                dist[v] = nd
                                if adj[v] or need[v]:
                                    push(heap, (nd << 15) | v)
                for code in targets:
                    t = code >> 16
                    need[t] = 0
                    if t != s:
                        d = dist[t]
                        if d != inf:
                            ans[code & 65535] = d
                if reuse:
                    for v in touched:
                        dist[v] = inf

    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(map(str, ans)) + "\n").encode())
    os.close(fd)
    os._exit(0)


main()
