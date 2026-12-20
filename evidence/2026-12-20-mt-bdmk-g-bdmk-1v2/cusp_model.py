"""Manufactured radial examples only. No package/fixture imports, no actual density."""
from math import pi, sqrt, log
from itertools import product
import numpy as np
from scipy.fft import dctn

# Dimensionless stress locations are independent of the gate quadrature.
p=12
angle=pi*(np.arange(p)+.5)/p
nodes=(1-np.cos(angle))/2
grid=np.linspace(0.,1.,41)
v=np.polynomial.chebyshev.chebvander(2*grid-1,p-1)
idx=np.arange(p)
def weight(i):
    return np.divide(1.,1.-i**2,out=np.zeros_like(i,dtype=float),where=i%2==0)
G=.5*(weight(idx[:,None]+idx)+weight(idx[:,None]-idx))
scale=np.where(idx==0,1.,2.)*(-1)**idx
def modes(y):
    return dctn(y,norm="forward")*scale[:,None,None]*scale[None,:,None]*scale

def radial(r):
    # Coulombic analytic model, rounded trace scales. s-node and Kato
    # slope; p term has a peak at 0.4. No fit to a projection error.
    return 5.44*(1-r/.365)**2*np.exp(-(12-2/.365)*r)+.312*(r/.4)**2*np.exp(2-5*r)

def distance(t,box):
    a,b,c=((t+i)**2 for i in box)
    return np.sqrt(a[:,None,None]+b[None,:,None]+c)

q=weight(idx)
unit_r=distance(nodes,(0,0,0))
analytic=sqrt(3)/4+log(2+sqrt(3))/2-pi/24
err=np.einsum("ijk,i,j,k",modes(unit_r),q,q,q)-analytic
print("unit r on [0,1]^3: signed integrated defect",err)
print("level, offset, tail RMS, largest model error on stress nodes with 0.28<=r<=1")
for k, offsets in [(3,[(0,0,0),(1,0,0)]),
                   (4,[(0,0,0),(1,0,0),(1,1,0),(1,1,1),(2,0,0),(2,1,0)]),
                   (5,list(product((0,1),repeat=3))[:1]+[(1,0,0),(1,1,0),(1,1,1)]),
                   (6,[(0,0,0),(1,0,0),(1,1,0),(1,1,1)])]:
    h=6.740879853675/(2**k)
    print("h",h,"corner radius",h*sqrt(3),"combined 64-corner scale, linear term",-64*12*5.44*err*h**4)
    for box in offsets:
        m=modes(radial(h*distance(nodes,box)))
        vals=np.einsum("ijk,ai,bj,ck->abc",m,v,v,v,optimize=True)
        m[:10,:10,:10]=0.
        tail=np.sqrt(np.einsum("ijk,il,jm,kn,lmn",m,G,G,G,m,optimize=True))
        r=h*distance(grid,box)
        keep=(r>=.28)&(r<=1.)
        sample=np.max(abs(vals[keep]-radial(r[keep]))) if np.any(keep) else None
        print(k,box,tail,sample)
