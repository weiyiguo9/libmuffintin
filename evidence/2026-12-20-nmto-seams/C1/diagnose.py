"""Direct one-sided derivatives, surface map, source closure and value probes."""
import numpy as np
from pymuffintin.mto.usw import real_spherical_harmonics
from seams import ROOT, KEYS, diamond, density_jumps

model = diamond()
ev = model.ev
g = model.g
print("k, q count, image count, symmetry", g.k, len(g.wave_vectors), len(g.translations), len(model.rot))
print("E, V0, epsilon, reference", ev.energies, ev.energies[0]-ev.interstitial_energies[0],
      ev.interstitial_energies, g.reference_energy)
print("angular channels", ev.channels)
print("all small max", max(abs(z.small).max() for z in ev.radial_samples.values()))
print("max inverse c", max(z.inverse_speed_of_light for z in ev.radial_samples.values()))
print("orders 3 4 5; all jumps outside minus inside, e/bohr^(3+m)")
rays = np.array([[1.,1.,1.], [-1.,-1.,-1.], [1.,2.,3.]])
rays /= np.linalg.norm(rays,axis=1)[:,None]
N = 12
wedge = np.array([[N,j,k] for j in range(N+1) for k in range(-j,j+1)],float)
d = np.vstack((rays, wedge/np.linalg.norm(wedge,axis=1)[:,None]))
print("site 0, three legacy rays then wedge grid", len(d))
save = {"directions":d}
for seam in ("a","s"):
    print("\nSEAM", seam, "max abs orbital component differences over all sites and columns")
    for key, value in model.checks[seam].items():
        print(key, value)
    data = model.measure(0,d,seam,traces=True)
    for key, value in data.items():
        save[seam+"_"+key] = value
    print("raw side jets after symmetry (orders 0:5): bond, antibond, generic")
    print("inside\n",data["inside"][:3],"\noutside\n",data["outside"][:3])
    print("max absolute direct differences at m=0:2",
          abs(data["outside"][:,:3]-data["inside"][:,:3]).max(axis=0))
    print("m=3:5, legacy jumps followed by signed min/max, absolute min/max")
    for key in (*KEYS,"representation","total","observed","closure","moment_residual"):
        v = data[key]
        print(key, "\n", v[:3])
        print("  signed", v.min(axis=0),v.max(axis=0))
        print("  abs   ", abs(v).min(axis=0),abs(v).max(axis=0))
    if seam == "a":
        for name,v in [("frozen first-moment remainder+basis",data["moment_residual"]+data["basis"]),
                       ("frozen first moment, all",data["total"]-data["fourier"]+data["moment_residual"])]:
            print(name, v[:,2].min(),v[:,2].max())
    # Independent evaluation of the actual large-component implementation.
    ids, dirs, x, shift = model.orbit(0,rays,seam)
    value = ev.basis_values(x,0)[0]
    y = real_spherical_harmonics(dirs,ev.channels)*np.exp(1j*(shift@g.k))[:,None]
    direct = model.background(x,dirs,ids,shift,0)[0]+np.einsum("pc,pcb->pb",y,model.local[seam][0][ids,0,0])
    print("max value difference vs production basis on 576 transforms",abs(value-direct).max())
    # t -> +/- t: even sum minus twice the center contains [n''']t^3/6.
    # Eliminate the t^2,4,5,6 terms. No high-order finite-difference claim.
    h = .003
    t = np.arange(1.,6.)
    w = np.linalg.solve(t[None,:]**np.arange(2,7)[:,None], [0,6,0,0,0])
    points = x+np.r_[0.,t,-t][:,None,None]*h*dirs
    samples = ev.raw_density(points.reshape(-1,3),model.P[None]).reshape(11,3,-1)
    fd = w @ (samples[1:6]+samples[6:]-2*samples[0]).mean(axis=2)/h**3
    print("FD third h=0.003", fd, "minus direct",fd-data["observed"][:3,0])
    save[seam+"_fd3"] = fd
    np.savez(ROOT/"traces.npz", **save)

# Exercise the public import path on an equivalent centre and opposite rays.
public = density_jumps(4,-rays)
print("site 4, inverted rays: max abs difference vs direct site 0")
for seam in ("a","s"):
    print(seam,abs(public[seam]["total"]-save[seam+"_observed"][:3]).max(axis=0))
