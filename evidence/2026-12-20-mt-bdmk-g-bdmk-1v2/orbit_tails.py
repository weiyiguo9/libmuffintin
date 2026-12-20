"""Recover the logged 640 L4 marks, not a tree projection or a gate.
Only high-mode indicators on previously sampled level-four orbit representatives.
No children, field, integrated charge, gate probes or acceptance errors.
"""
import numpy as np
from scipy.fft import dctn
from bdmk_fixture import load_diamond
from split_geometry import L, images, orbits, possible, rot, geometry

p=12
h=L/16
# On [0,1] the first-kind sampling rule is unchanged.
t=.5*(1-np.cos(np.pi*(np.arange(p)+.5)/p))
local=np.stack(np.meshgrid(t,t,t,indexing="ij"),axis=-1).reshape(-1,3)
i=np.arange(p)
def moment(j):
    return np.where(j%2==0,1/(1.-j*j),0.)
gram=.5*(moment(i[:,None]+i)+moment(i[:,None]-i))
sc=np.where(i==0,1.,2.)
perm=np.argsort(abs(rot).argmax(axis=2),axis=1)
flips=[tuple(np.where(row<0)[0]) for row in rot.sum(axis=2)]
evaluator, P=load_diamond()


def high_modes(c):
    # Evaluate each distinct orbit image on its original L4 grid once.
    # Gather to the representative using the exact signed-permutation action.
    boxes, which=np.unique(images(c[None],16)[:,0],axis=0,return_inverse=True)
    star=np.zeros((p,p,p))
    for k in range(0,len(boxes),32):
        x=h*(boxes[k:k+32,None,:]+local[None,:,:])
        nodal=evaluator.raw_density(x.reshape(-1,3),P).reshape(-1,p,p,p)
        for j in np.flatnonzero((which>=k)&(which<k+32)):
            star+=np.flip(nodal[which[j]-k],axis=flips[j]).transpose(perm[j])
    # Only the discarded modes enter this diagnostic. Signs for ascending
    # nodes cancel in the even-parity Gram blocks.
    hi=dctn(star/len(rot),type=2,norm="forward")
    hi[:10,:10,:10]=0.
    hi*=sc[:,None,None]*sc[None,:,None]*sc
    return np.sqrt(np.einsum("ijk,il,jm,kn,lmn",hi,gram,gram,gram,hi,optimize=True))


if __name__=="__main__":
    (coarse,)=possible()
    cells,ids,orbit,size=orbits(16)
    parent=orbits(8)[2][(cells[ids]//2) @ [64,8,1]]
    present=set(np.flatnonzero(~np.isin(parent,coarse)).tolist())
    # The logged leaves in descending error contribution first, then
    # the remaining hard-sphere cuts, adjacent boxes, and other orbits.
    priority=[0,15,33,3,12,38,17,26,28,31,34,29,18,25,32,39,1,14,16,27,2,13]
    count=0
    print("orbit size cell min_r center_r upper_r crosses_a crosses_s tail/tol cumulative")
    for j in priority+sorted(present-set(priority)):
        if j not in present: continue
        c=cells[ids[j]]
        ratio=high_modes(c)/1.e-7
        if ratio>1: count+=int(size[j])
        print(j,size[j],c.tolist(),geometry(c[None],16)[0].round(6).tolist(),f"{ratio:.9g}",count)
        if count==640: break
