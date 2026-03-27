"""Exact K4 count for E8 and J(10,3)^2 using the neighborhood formula.
K4 = sum_v (# triangles in N(v)) / 4
# triangles in N(v) = (1/6) * sum_{i,j in N(v)} (A^2_{N(v)})[i,j]*A[i,j] ...
Simpler: use tr(A^4) based formula.
"""
import numpy as np
from itertools import combinations, product
import time

def build_e8():
    roots = []
    for i, j in combinations(range(8), 2):
        for si, sj in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            r=[0]*8; r[i]=si; r[j]=sj; roots.append(tuple(r))
    for signs in product([-1,1], repeat=8):
        if signs.count(-1)%2==0:
            roots.append(tuple(s/2 for s in signs))
    lines=[]; used=set()
    for i,r in enumerate(roots):
        if i in used: continue
        neg=tuple(-x for x in r); j=roots.index(neg)
        lines.append((i,j)); used.add(i); used.add(j)
    ra=np.array(roots,dtype=float); reps=[ra[li] for li,_ in lines]
    n=len(lines); A=np.zeros((n,n),dtype=np.int32)
    for i in range(n):
        for j in range(i+1,n):
            if abs(np.dot(reps[i],reps[j]))<1e-9:
                A[i,j]=A[j,i]=1
    return A

def build_j10():
    verts = list(combinations(range(10), 3))
    n = 120
    A = np.zeros((n,n), dtype=np.int32)
    for i in range(n):
        for j in range(i+1, n):
            if len(set(verts[i]) & set(verts[j])) == 1:
                A[i,j]=A[j,i]=1
    return A

def exact_k4(A):
    """Exact K4 count using matrix formula.
    K4 = sum_{v} T(v) / 4  where T(v) = # triangles in N(v)
    T(v) = # K4 containing v
    T(v) = (1/6) * tr((A * A[v]^outer)^3) ... complex
    
    Simpler: for each vertex v, directly count triangles in N(v).
    N(v) has 63 vertices. We restrict A to N(v) and count triangles.
    
    tr(A_Nv^3) / 6 = # triangles in N(v)
    """
    n = A.shape[0]
    total_k4_from_v = 0
    
    for v in range(n):
        nbrs = np.where(A[v])[0]
        # Subgraph on N(v)
        A_sub = A[np.ix_(nbrs, nbrs)]
        # # triangles = tr(A_sub^3) / 6
        A_sub2 = A_sub @ A_sub
        tr3 = int(np.trace(A_sub @ A_sub2))
        triangles_in_Nv = tr3 // 6
        total_k4_from_v += triangles_in_Nv
    
    return total_k4_from_v // 4  # each K4 counted from each of its 4 vertices

def per_vertex_k4(A):
    """K4 count per vertex (= # triangles in N(v))."""
    n = A.shape[0]
    k4_per_v = []
    for v in range(n):
        nbrs = np.where(A[v])[0]
        A_sub = A[np.ix_(nbrs, nbrs)]
        A_sub2 = A_sub @ A_sub
        tr3 = int(np.trace(A_sub @ A_sub2))
        k4_per_v.append(tr3 // 6)
    return k4_per_v

print("Building graphs...")
A_e8 = build_e8()
A_j10 = build_j10()

print("\nComputing exact K4 counts...")
t0 = time.time()
k4_e8 = exact_k4(A_e8)
t1 = time.time()
print(f"  E8: K4 = {k4_e8} ({(t1-t0):.1f}s)")

t0 = time.time()
k4_j10 = exact_k4(A_j10)
t1 = time.time()
print(f"  J(10,3)^2: K4 = {k4_j10} ({(t1-t0):.1f}s)")

print("\nComputing per-vertex K4 distributions...")
pv_e8 = per_vertex_k4(A_e8)
pv_j10 = per_vertex_k4(A_j10)

from collections import Counter
print(f"  E8 K4/vertex: {dict(Counter(pv_e8))}")
print(f"  J10 K4/vertex: {dict(Counter(pv_j10))}")

print("\n" + "="*50)
print("RESULT")
print("="*50)
if k4_e8 == k4_j10:
    print(f"K4 SAME: both = {k4_e8}")
    if sorted(pv_e8) == sorted(pv_j10):
        print("K4/vertex dist SAME too")
        print("-> Consistent with isomorphic or quantum isomorphic")
    else:
        print("K4/vertex dist DIFFERENT!")
        print("-> NOT quantum isomorphic (but wait, they should be if QI)")
else:
    print(f"K4 DIFFERENT: E8={k4_e8}, J10={k4_j10}")
    print("-> NOT quantum isomorphic")
    print("-> J(10,3)^2 is NOT the quantum isomorphic partner of E8")
    print("-> The BIK graph must be found differently")
