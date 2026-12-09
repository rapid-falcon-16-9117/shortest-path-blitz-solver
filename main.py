"""Shortest-path solver: one Dijkstra run per distinct query source.

Reads the single case file found in /input, answers every (s, t) query
with the least total weight of a directed path from s to t (or -1 when
t is unreachable), and writes the answers to /output/<id>.out.

Speed notes:
  * queries are grouped by source, so each source is searched once;
  * a run stops as soon as every target asked from that source is
    settled -- it never explores past the last needed node;
  * the whole input is parsed in one pass with bytes.split();
  * distances are exact Python ints throughout (answers pass 2**53).
"""

import os
from heapq import heappop, heappush


def load_case():
    """Return (case_id, n, edges, queries) from the only file in /input."""
    names = os.listdir("/input")
    name = next(n for n in names if n.endswith(".in"))
    with open(os.path.join("/input", name), "rb") as fh:
        raw = fh.read()
    nums = list(map(int, raw.split()))
    n, m, q = nums[0], nums[1], nums[2]
    pos = 3
    edges = []
    for _ in range(m):
        edges.append((nums[pos], nums[pos + 1], nums[pos + 2]))
        pos += 3
    queries = []
    for _ in range(q):
        queries.append((nums[pos], nums[pos + 1]))
        pos += 2
    return name[:-3], n, edges, queries


def build_graph(n, edges):
    """Adjacency lists: out[u] holds (v, w) for each directed edge u -> v."""
    out = [[] for _ in range(n)]
    for u, v, w in edges:
        out[u].append((v, w))
    return out


def settle_source(src, wanted, out, dist, seen, mark):
    """Dijkstra from src; returns {target: distance} for targets in wanted.

    Stops the moment every wanted target has been popped from the heap
    (a popped node is settled, so its distance is final). ``dist`` and
    ``seen`` are reused across sources: ``seen[u] == mark`` means
    ``dist[u]`` belongs to this run, so no fresh N-long list is needed.
    """
    dist[src] = 0
    seen[src] = mark
    heap = [(0, src)]
    push = heappush
    pop = heappop
    found = {}
    left = len(wanted)
    while heap and left:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        if u in wanted:
            found[u] = d
            left -= 1
            if not left:
                break
        for v, w in out[u]:
            nd = d + w
            if seen[v] != mark or nd < dist[v]:
                seen[v] = mark
                dist[v] = nd
                push(heap, (nd, v))
    return found


def main():
    case_id, n, edges, queries = load_case()
    out = build_graph(n, edges)

    # Group query indices by their source so each source is searched once.
    # A query with s == t is answered 0 up front, with no search at all.
    by_source = {}
    answers = [-1] * len(queries)
    for idx, (s, t) in enumerate(queries):
        if s == t:
            answers[idx] = 0
        else:
            by_source.setdefault(s, []).append((idx, t))

    dist = [0] * n
    seen = [0] * n
    mark = 0
    for src, jobs in by_source.items():
        mark += 1
        wanted = {t for _, t in jobs}
        done = settle_source(src, wanted, out, dist, seen, mark)
        for idx, t in jobs:
            if t in done:
                answers[idx] = done[t]

    os.makedirs("/output", exist_ok=True)
    text = "\n".join(map(str, answers)) + "\n"
    with open(os.path.join("/output", case_id + ".out"), "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
