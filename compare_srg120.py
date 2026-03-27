"""
Compare two SRG(120,63,30,36) graphs:
  1. E8 orthogonality graph
  2. J(10,3) distance-2 graph (Johnson scheme)

If they're non-isomorphic (and they should be based on group orders),
AND they're quantum isomorphic, then ALL counting invariants should match.
"""
import numpy as np
from itertools import combinations, product
from collections import Counter
import time

# ── Build E8 graph ───────────────────────────────────────────────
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
    n=len(lines); A=np.zeros((n,n),dtype=np.int8)
    for i in range(n):
        for j in range(i+1,n):
            if abs(np.dot(reps[i],reps[j]))<1e-9:
                A[i,j]=A[j,i]=1
    return A

# ── Build J(10,3) distance-2 graph ──────────────────────────────
def build_j10_3():
    """Vertices = 3-subsets of {0..9}, adjacent iff |S∩T|=1 (dist-2 in J(10,3))."""
    verts = list(combinations(range(10), 3))
    assert len(verts) == 120
    n = 120
    A = np.zeros((n,n), dtype=np.int8)
    for i in range(n):
        for j in range(i+1, n):
            overlap = len(set(verts[i]) & set(verts[j]))
            if overlap == 1:  # distance-2 in J(10,3)
                A[i,j] = A[j,i] = 1
    return A, verts

# ── Verify SRG ──────────────────────────────────────────────────
def is_srg(A, v,k,lam,mu):
    if A.shape[0]!=v: return False, "wrong n"
    if not np.all(A.sum(1)==k): return False, "wrong degree"
    A2=A.astype(np.int32)@A.astype(np.int32)
    mask_adj=(A==1)&~np.eye(v,dtype=bool)
    mask_nAdj=(A==0)&~np.eye(v,dtype=bool)
    if not np.all(A2[mask_adj]==lam): return False, "wrong lambda"
    if not np.all(A2[mask_nAdj]==mu): return False, "wrong mu"
    return True, "OK"

# ── Invariants ──────────────────────────────────────────────────
def eigen_sig(A):
    ev=np.linalg.eigvalsh(A.astype(float))
    return dict(Counter(round(e) for e in ev))

def tri_count(A): return int(np.trace(A.astype(np.int32)@A.astype(np.int32)@A.astype(np.int32)))//6

def wl1_classes(A):
    n=A.shape[0]; c=tuple(A.sum(1).tolist())
    for _ in range(100):
        nc=[]
        for v in range(n):
            nb=sorted([c[u] for u in range(n) if A[v,u]])
            nc.append((c[v],tuple(nb)))
        cm={}; nid=[0]
        def g(x): 
            if x not in cm: cm[x]=nid[0]; nid[0]+=1
            return cm[x]
        ni=tuple(g(x) for x in nc)
        if ni==c: break
        c=ni
    return len(set(c))

def k4_count_fast(A):
    """Count K4 subgraphs via matrix formula."""
    # K4 count = (tr(A^4) - 4*k*(k-1) - ...) / 24
    # More direct: for each edge (u,v), count common neighbors
    # and count triangles among them
    A2 = A.astype(np.int32)@A.astype(np.int32)
    A3 = A.astype(np.int32)@A2
    # K4 count = tr(A4 - ...) / 24 approach
    # Simpler: K4 = sum_{i<j, A[i,j]=1} C(A2[i,j], 2) corrected for overlaps
    # Actually use: K4 = (1/24) * (sum_{i!=j,k!=l all diff} A[i,j]*A[i,k]*A[j,k]*A[i,l]*A[j,l]*A[k,l])
    # Or: K4 = sum_{i<j<k<l, all 6 edges present} 1
    # Use fast formula: 
    # K4 = tr(A^4)/24 - 3*tr(A^2)*n/24 + ...
    # Let's use: for every edge (u,v), count number of common neighbors = cn[u,v]
    # K4 contributions per edge = C(cn[u,v]-2, 2) ... this is complex
    # Just sample a subset
    n = A.shape[0]
    count = 0
    # Check all C(120,4) = 8.1M subsets -- too slow
    # Use sampling instead
    import random
    random.seed(42)
    sampled = 0
    for _ in range(500000):
        i,j,k,l = random.sample(range(n), 4)
        if A[i,j] and A[i,k] and A[i,l] and A[j,k] and A[j,l] and A[k,l]:
            count += 1
        sampled += 1
    # Extrapolate: total = count/sampled * C(120,4)
    from math import comb
    total_subsets = comb(120, 4)
    estimated = count/sampled * total_subsets
    return int(estimated), count

def local_structure(A):
    """For each vertex, count triangles in its neighborhood."""
    n = A.shape[0]
    A2 = A.astype(np.int32)@A.astype(np.int32)
    # For vertex v, A2[v,u] = # common neighbors of v,u
    # Triangles through v = A[v]*A2[v]*A[v] / 2 ... = sum_{u,w neighbor of v, u~w} 1/2
    tri_per_v = []
    for v in range(n):
        nbrs = [u for u in range(n) if A[v,u]]
        # Count edges among neighbors
        edges_in_nbr = sum(A[nbrs[i],nbrs[j]] for i in range(len(nbrs)) for j in range(i+1,len(nbrs)))
        tri_per_v.append(edges_in_nbr)
    return dict(Counter(tri_per_v))

print("Building E8 orthogonality graph...")
t0=time.time()
A_e8 = build_e8()
print(f"  Done {time.time()-t0:.2f}s, edges={A_e8.sum()//2}")

print("Building J(10,3) distance-2 graph...")
t0=time.time()
A_j10, verts = build_j10_3()
print(f"  Done {time.time()-t0:.2f}s, edges={A_j10.sum()//2}")

print("\nVerifying SRG parameters...")
for name, A in [("E8", A_e8), ("J(10,3)^2", A_j10)]:
    ok, msg = is_srg(A, 120,63,30,36)
    print(f"  {name}: {'VERIFIED' if ok else 'FAILED'} - {msg}")

print("\n" + "="*60)
print("COMPARING INVARIANTS")
print("="*60)

names = ["E8", "J(10,3)^2"]
graphs = [A_e8, A_j10]
results = {}

for name, A in zip(names, graphs):
    print(f"\n  {name}:")
    eig = eigen_sig(A)
    print(f"    Eigenvalues: {eig}")
    tri = tri_count(A)
    print(f"    Triangles: {tri}")
    w1 = wl1_classes(A)
    print(f"    1-WL classes: {w1}")
    loc = local_structure(A)
    print(f"    Triangles-per-vertex dist: {dict(sorted(loc.items()))}")
    k4_est, k4_sample = k4_count_fast(A)
    print(f"    K4 estimate (500K samples): ~{k4_est:,} ({k4_sample} hits)")
    results[name] = {'eig':eig,'tri':tri,'wl1':w1,'local':loc,'k4_est':k4_est}

print("\n" + "="*60)
print("DISTINGUISHABILITY SUMMARY")
print("="*60)
for key in ['eig','tri','wl1','local']:
    same = results["E8"][key] == results["J(10,3)^2"][key]
    print(f"  {key}: {'SAME' if same else 'DIFFERENT'}")
print(f"  K4 estimates: E8~{results['E8']['k4_est']:,}, J10^2~{results['J(10,3)^2']['k4_est']:,}")

print("\nNote: If quantum isomorphic, ALL invariants must be identical.")
print("If local (triangle-per-vertex) differs, they are NOT quantum isomorphic.")
