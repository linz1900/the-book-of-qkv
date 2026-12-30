"""Causal edges, nonempty tiles and a deterministic retrieval baseline."""
from collections import Counter
edges = [(i,j) for i in range(7) for j in range(max(0,i-2), i+1)]
tiles = Counter((i//2,j//2) for i,j in edges)
assert len(tiles)==7 and len(edges)==18
r=[{i} for i in range(7)]
z=[1]+[0]*6
for _ in range(3):
    r=[set.union(*r[max(0,i-2):i+1]) for i in range(7)]
    z=[sum(z[max(0,i-2):i+1])/min(i+1,3) for i in range(7)]
    print(sorted(r[-1]),z[-1])
assert z[-1]==1/27
hits=[int(i<2 or 9-i<=2) for i in range(9)]
print(tiles,hits)
assert sum(hits)==4
