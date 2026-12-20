"""Counting only. No orbitals, nodal density, projections, or gate probes."""
from itertools import product
import numpy as np
from split_geometry import geometry, orbits, L, sites

c3,id3,inv3,n3=orbits(8)
c4,id4,inv4,n4=orbits(16)
geom=geometry(c4,16)
prev=~np.isin(inv3,[4,5])
parent=inv3[(c4//2)@[64,8,1]]
exists=~np.isin(parent,[4,5])
nuclear=geom[:,0]==0.
adj=(geom[:,0]>0)&(geom[:,0]<2*L/16)
hard=geom[:,3].astype(bool)
outer=geom[:,4].astype(bool)
face=np.isclose(geom[:,0],L/16)
edge=np.isclose(geom[:,0],np.sqrt(2)*L/16)
vertex=np.isclose(geom[:,0],np.sqrt(3)*L/16)
surface=hard|outer
# The only L5 parents forced to split in these design counts are the
# 64 corner boxes. Every L4 box needed for their balance already belongs
# to the 64 nucleus-incident parents. Count the L3 halo of all L4 splits.
def counts(label, split4, split5, keep=prev):
    split3=keep.copy()
    box=c4[split4]
    for offset in product((0,1),repeat=3):
        near=((box//2)+(2*(box%2)-1)*offset)%8
        split3[near@[64,8,1]]=True
    l3=512-split3.sum()
    l4=8*split3.sum()-split4.sum()
    l5=8*split4.sum()-split5
    l6=8*split5
    leaves=l3+l4+l5+l6
    print(label,"n4 splits",split4.sum(),"n3 from 128",np.count_nonzero(split3&~prev),
          "population",l3,l4,l5,l6,"total",leaves)

def describe(where):
    for name,region in [
            ("all",np.ones_like(where)),("corner",nuclear),("face",face),("edge",edge),
            ("vertex",vertex),("adjacent",adj),("a",hard),("s",outer),("both",hard&outer),
            ("either",surface),("adjacent & surface",adj&surface),
            ("more distant surface",~(adj|nuclear)&surface),
            ("other",~(adj|nuclear|surface))]:
        print(name,np.count_nonzero(where&region))

print("L4 orbit IDs behind logged errors")
for box in [(0,0,0),(0,0,15),(2,1,1),(3,0,0),(3,0,15),(2,1,0),(3,1,0)]:
    print(box, inv4[np.array(box)@[256,16,1]])
print("All previously sampled L4 boxes"); describe(exists)
print("At L3 the 128 unsplit boxes intersect a/s:",geometry(c3[~prev],8)[:,3:5].sum(axis=0))
print("Compulsory and design counts")
forced=nuclear|np.isin(inv4,[33,3])
counts("cover corners alone",nuclear,64)
counts("logged indiv L2 floor",forced,0)
counts("logged indiv floor+corner level6",forced,64)
counts("same L5/L6 constraints; no frozen L3 mask",forced,64,keep=np.zeros(512,bool))
counts("all a cuts on L5+corners",hard|nuclear,64)
counts("all a/s cuts on L5+corners",surface|nuclear,64)
counts("all a/s on L5 without cusp",surface,0)
print("recovered threshold subset")
with open('/tmp/nmto-lead/D1b/orbit_tails.log') as f:
    rows=[s.split() for s in f if s.split() and s.split()[0].isnumeric()]
assert int(rows[-1][-1])==640
marks=[int(row[0]) for row in rows if float(row[-2])>1]
mask=np.isin(inv4,marks)
print("marks",marks); describe(mask)
counts("original topology",mask,0)
counts("original + corner L6",mask,64)
counts("cusp removed; surface marks retained",mask&~nuclear,0)
counts("all a plus observed s-only and corners",mask|hard,64)
