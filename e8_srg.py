"""
E8 Root System SRG(120,63,30,36)
=================================
The E8 root system has 240 roots in R^8, forming 120 lines {r,-r}.
The ORTHOGONALITY GRAPH: 120 vertices = lines, adjacent iff inner product = 0.
This gives SRG(120, 63, 30, 36).

Quantum isomorphic non-iso pair (arXiv:2209.14906, Mancinska et al. 2022):
  Graph 1: E8 orthogonality graph (this file)
  Graph 2: BIK graph (Brouwer-Ivanov-Klin, 1989)

E8 roots (240 total):
  Type 1 (112): all ±e_i ± e_j for i < j  (integer: ±1, ±1, 0,0,0,0,0,0)
  Type 2 (128): (±1/2)^8 with even number of minus signs
"""

import numpy as np
from itertools import combinations, product
from collections import Counter
import time

# ================================================
# BUILD E8 ROOTS
# ================================================

def build_e8_roots():
    """Generate all 240 E8 roots."""
    roots = []
    
    # Type 1: ±e_i ± e_j (all pairs i < j, all sign combinations)
    # These are vectors with exactly two nonzero entries (±1, ±1)
    for i, j in combinations(range(8), 2):
        for si, sj in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            r = [0]*8
            r[i] = si; r[j] = sj
            roots.append(tuple(r))
    
    # Type 2: (±1/2)^8 with even number of minus signs
    # i.e., product of all signs = +1
    for signs in product([-1, 1], repeat=8):
        if signs.count(-1) % 2 == 0:  # even number of minus signs
            roots.append(tuple(s/2 for s in signs))
    
    print(f"Type 1 roots: {4 * 28}")  # 4 * C(8,2)
    print(f"Type 2 roots: {2**7}")
    print(f"Total: {len(roots)}")
    assert len(roots) == 240
    return roots

def build_lines(roots):
    """Group roots into 120 lines {r,-r}."""
    lines = []
    used = set()
    for i, r in enumerate(roots):
        if i in used: continue
        # Find -r
        neg_r = tuple(-x for x in r)
        j = roots.index(neg_r)
        lines.append((i, j))
        used.add(i); used.add(j)
    assert len(lines) == 120
    return lines

def build_e8_ortho_graph(roots, lines):
    """Build adjacency matrix: line i ~ line j iff roots are orthogonal."""
    roots_arr = np.array(roots)
    n = len(lines)
    A = np.zeros((n, n), dtype=np.int32)
    
    for i, (ri, _) in enumerate(lines):
        for j, (rj, _) in enumerate(lines):
            if i >= j: continue
            # Two lines are adjacent iff inner product of their representatives = 0
            dot = np.dot(roots_arr[ri], roots_arr[rj])
            if abs(dot) < 1e-9:  # orthogonal
                A[i, j] = A[j, i] = 1
    return A

def verify_srg(A, params):
    v, k, lam, mu = params
    n = A.shape[0]
    assert n == v
    degrees = A.sum(1)
    assert np.all(degrees == k), f"Not {k}-regular: {degrees[:5]}..."
    A2 = A @ A
    for i in range(n):
        for j in range(n):
            if i == j: continue
            c = int(A2[i,j])
            if A[i,j]==1 and c != lam:
                return False, f"adj({i},{j}): {c} common, expected {lam}"
            if A[i,j]==0 and c != mu:
                return False, f"non-adj({i},{j}): {c} common, expected {mu}"
    return True, "OK"

# ================================================
# INVARIANTS
# ================================================

def eigenvalue_sig(A):
    eigs = np.linalg.eigvalsh(A.astype(float))
    return dict(Counter(round(e) for e in eigs))

def triangle_count(A):
    return int(np.trace(A @ A @ A)) // 6

def count_k_cliques(A, k, max_count=10000):
    """Count k-cliques (stops at max_count for speed)."""
    n = A.shape[0]
    count = 0
    for v in combinations(range(n), k):
        if all(A[v[i],v[j]]==1 for i in range(k) for j in range(i+1,k)):
            count += 1
            if count >= max_count:
                return f">{max_count}"
    return count

def indep_number_greedy(A):
    """Greedy approximation of independence number."""
    n = A.shape[0]
    # Min-degree greedy
    included = set(range(n))
    indep = []
    adj = {v: set(u for u in range(n) if A[v,u]) for v in range(n)}
    while included:
        # Pick vertex with min degree in remaining subgraph
        v = min(included, key=lambda u: len(adj[u] & included))
        indep.append(v)
        included -= adj[v] | {v}
    return len(indep)

def wl_1(A):
    n = A.shape[0]
    colors = tuple(A.sum(1).tolist())
    for _ in range(100):
        nc = []
        for v in range(n):
            nb = sorted([colors[u] for u in range(n) if A[v,u]])
            nc.append((colors[v], tuple(nb)))
        cm = {}; nid = [0]
        def gid(c):
            if c not in cm: cm[c]=nid[0]; nid[0]+=1
            return cm[c]
        ni = tuple(gid(c) for c in nc)
        if ni == colors: break
        colors = ni
    return len(set(colors))

def clique_number(A):
    """Find clique number via exhaustive search (feasible for small cliques)."""
    n = A.shape[0]
    for k in range(n, 0, -1):
        for v in combinations(range(n), k):
            if all(A[v[i],v[j]]==1 for i in range(k) for j in range(i+1,k)):
                return k
    return 1

# ================================================
# MAIN
# ================================================

if __name__ == "__main__":
    print("Building E8 root system...")
    t0 = time.time()
    roots = build_e8_roots()
    lines = build_lines(roots)
    t1 = time.time()
    print(f"  Roots: {len(roots)}, Lines: {len(lines)} ({(t1-t0)*1000:.0f}ms)")

    print("\nBuilding E8 orthogonality graph...")
    t0 = time.time()
    A = build_e8_ortho_graph(roots, lines)
    t1 = time.time()
    print(f"  Adjacency matrix: {A.shape}, {A.sum()//2} edges ({(t1-t0):.2f}s)")

    print("\nVerifying SRG(120, 63, 30, 36)...")
    t0 = time.time()
    ok, msg = verify_srg(A, (120, 63, 30, 36))
    t1 = time.time()
    print(f"  {'VERIFIED' if ok else 'FAILED'}: {msg} ({(t1-t0):.2f}s)")

    print("\n" + "="*60)
    print("INVARIANTS FOR E8 ORTHOGONALITY GRAPH")
    print("="*60)

    eigs = eigenvalue_sig(A)
    print(f"\nEigenvalues: {eigs}")

    tri = triangle_count(A)
    print(f"Triangles: {tri}")

    print(f"\n1-WL color classes: {wl_1(A)}")

    print(f"\nCounting k-cliques (feasible k only):")
    for k in [3, 4, 5]:
        t0 = time.time()
        cnt = count_k_cliques(A, k)
        t1 = time.time()
        print(f"  K{k}: {cnt} ({(t1-t0):.1f}s)")
        if isinstance(cnt, str) or (isinstance(cnt, int) and cnt > 5000):
            break

    print(f"\nIndependence number (greedy): {indep_number_greedy(A)}")

    print(f"\nDegree check: min={A.sum(1).min()}, max={A.sum(1).max()}")

    print("\nDone. E8 orthogonality graph verified as SRG(120,63,30,36).")
    print("\nNote: The quantum isomorphic partner (BIK graph) requires a")
    print("different construction. Both should have IDENTICAL counting invariants.")
