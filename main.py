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

    with open(in_path, "rb") as f:
        data = f.read()

    # Parse all integers with the C JSON scanner: separators become commas.
    txt = data.translate(bytes.maketrans(b" \n", b",,"))
    if txt.endswith(b","):
        txt = txt[:-1]
    nums = make_scanner(_Ctx())("[" + txt.decode() + "]", 0)[0]
    n = nums[0]
    m = nums[1]
    q = nums[2]
    ans = [-1] * q

    if m:
        # Adjacency with each edge packed into one int: (v << 40) | w.
        adj = [[] for _ in range(n)]
        e = 3 + 3 * m
        for u, v, w in zip(nums[3:e:3], nums[4:e:3], nums[5:e:3]):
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
        del nums, data, txt

        inf = 1 << 62
        mask = (1 << 40) - 1
        need = bytearray(n)
        # With many sources a fresh dist list per source costs more than
        # resetting only the touched nodes; with few sources fresh is faster.
        reuse = len(by_source) * n > 400000
        dist = [inf] * n if reuse else None
        pop = heappop
        push = heappush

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
                # Heap keys packed as (dist << 15) | node (N <= 25000 < 2**15).
                heap = [s]
                while heap:
                    key = pop(heap)
                    u = key & 32767
                    d = key >> 15
                    if d != dist[u]:
                        continue
                    # Settle u, then follow single-edge chains inline while
                    # the next distance cannot be beaten via the heap top.
                    while True:
                        if need[u]:
                            remaining -= 1
                            if not remaining:
                                break
                        edges = adj[u]
                        if len(edges) == 1:
                            code = edges[0]
                            v = code >> 40
                            nd = d + (code & mask)
                            if nd < dist[v]:
                                if reuse and dist[v] == inf:
                                    touched.append(v)
                                dist[v] = nd
                                if not heap or nd <= heap[0] >> 15:
                                    u = v
                                    d = nd
                                    continue
                                push(heap, (nd << 15) | v)
                            break
                        for code in edges:
                            v = code >> 40
                            nd = d + (code & mask)
                            if nd < dist[v]:
                                if reuse and dist[v] == inf:
                                    touched.append(v)
                                dist[v] = nd
                                # Leaves that are not targets never settle.
                                if adj[v] or need[v]:
                                    push(heap, (nd << 15) | v)
                        break
                    if not remaining:
                        break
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
    else:
        i = 3
        for qi in range(q):
            if nums[i] == nums[i + 1]:
                ans[qi] = 0
            i += 2

    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(map(str, ans)) + "\n").encode())
    os.close(fd)
    os._exit(0)


main()
