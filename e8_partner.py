"""
Find the BIK quantum isomorphic partner via Godsil-McKay switching.
For SRG(120,63,30,36): use switching sets W of size 4 where
every vertex in Y = V\W has |N(v)∩W| ∈ {0, 2, 4}.
"""
import numpy as np
from itertools import combinations, product
import time

# Build E8 graph (same as before)
def build_e8_roots():
    roots = []
    for i, j in combinations(range(8), 2):
        for si, sj in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            r = [0]*8; r[i]=si; r[j]=sj
            roots.append(tuple(r))
    for signs in product([-1,1], repeat=8):
        if signs.count(-1) % 2 == 0:
            roots.append(tuple(s/2 for s in signs))
    return roots

def build_lines(roots):
    lines = []; used = set()
    for i, r in enumerate(roots):
        if i in used: continue
        neg_r = tuple(-x for x in r)
        j = roots.index(neg_r)
        lines.append((i,j)); used.add(i); used.add(j)
    return lines

def build_e8_graph(roots, lines):
    roots_arr = np.array(roots, dtype=float)
    n = len(lines)
    A = np.zeros((n,n), dtype=np.int8)
    reps = [roots_arr[li] for li, _ in lines]
    for i in range(n):
        for j in range(i+1, n):
            if abs(np.dot(reps[i], reps[j])) < 1e-9:
                A[i,j] = A[j,i] = 1
    return A

def godsil_mckay_switch(A, W):
    """Apply Godsil-McKay switching: flip edges between W and V\W."""
    B = A.copy()
    n = A.shape[0]
    Y = [v for v in range(n) if v not in W]
    for v in W:
        for u in Y:
            B[v,u] = 1 - A[v,u]
            B[u,v] = 1 - A[u,v]
    np.fill_diagonal(B, 0)
    return B

def is_srg_120(A):
    """Fast check: verify is SRG(120,63,30,36)."""
    if not np.all(A.sum(1) == 63): return False
    A2 = (A.astype(np.int32) @ A.astype(np.int32))
    adj_ok = np.all((A2[A==1] == 30) | (A==np.eye(120,dtype=np.int8))[A==1])
    # Vectorized: check lambda and mu
    mask_adj = (A == 1) & ~np.eye(120, dtype=bool)
    mask_nadj = (A == 0) & ~np.eye(120, dtype=bool)
    return np.all(A2[mask_adj] == 30) and np.all(A2[mask_nadj] == 36)

def check_gm_condition(A, W):
    """Check Godsil-McKay condition: all v∉W have |N(v)∩W| ∈ {0, |W|/2, |W|}."""
    n = A.shape[0]
    W_set = set(W)
    k = len(W)
    half = k / 2
    for v in range(n):
        if v in W_set: continue
        cnt = sum(A[v, w] for w in W)
        if cnt not in (0, half, k):
            return False
    return True

def canonical_deg_sig(A):
    """Quick non-iso test: sorted degree sequence of neighborhoods."""
    n = A.shape[0]
    sigs = []
    A2 = A.astype(np.int32) @ A.astype(np.int32)
    for v in range(n):
        nbr_tri = sorted(A2[v, u] for u in range(n) if A[v,u])
        sigs.append(tuple(nbr_tri))
    return tuple(sorted(sigs))

print("Building E8 graph...")
t0 = time.time()
roots = build_e8_roots()
lines = build_lines(roots)
A_e8 = build_e8_graph(roots, lines)
print(f"  Done in {time.time()-t0:.2f}s, edges={A_e8.sum()//2}")

sig_e8 = canonical_deg_sig(A_e8)
print(f"  E8 canonical sig (first 3): {sig_e8[:3]}")

print("\nSearching for valid Godsil-McKay switching sets (size 4)...")
found_new = False
tried = 0

# Strategy: try all C(120,4) is too many (C(120,4)=8,145,060)
# Better: try 4-cliques (vertices mutually adjacent) -- more structured
# Find K4 cliques in E8 graph
print("  Finding K4 cliques...")
cliques4 = []
for v in combinations(range(120), 4):
    if all(A_e8[v[i],v[j]]==1 for i in range(4) for j in range(i+1,4)):
        cliques4.append(v)
    if len(cliques4) >= 500: break  # cap search
print(f"  Found {len(cliques4)} K4 cliques to try")

for W in cliques4:
    if check_gm_condition(A_e8, W):
        B = godsil_mckay_switch(A_e8, W)
        if is_srg_120(B):
            sig_B = canonical_deg_sig(B)
            if sig_B != sig_e8:
                print(f"\nFOUND NON-ISOMORPHIC PARTNER via GM switching on clique {W}!")
                found_new = True
                break
            else:
                print(f"  Valid GM switch, but isomorphic to E8 (same sig)")
    tried += 1
    if tried % 100 == 0:
        print(f"  Tried {tried}/{len(cliques4)} cliques, found: {found_new}")

# Also try 4-independent sets
if not found_new:
    print("\n  Trying 4-independent sets...")
    import random; random.seed(42)
    for _ in range(500):
        W = tuple(random.sample(range(120), 4))
        if any(A_e8[W[i],W[j]]==1 for i in range(4) for j in range(i+1,4)):
            continue  # not independent
        if check_gm_condition(A_e8, W):
            B = godsil_mckay_switch(A_e8, W)
            if is_srg_120(B):
                sig_B = canonical_deg_sig(B)
                if sig_B != sig_e8:
                    print(f"  FOUND NON-ISO via indep set {W}!")
                    found_new = True
                    break

if not found_new:
    print("\nNo non-iso partner found via size-4 GM switching.")
    print("The BIK graph requires a different switching type or explicit construction.")

print("\nDone.")
