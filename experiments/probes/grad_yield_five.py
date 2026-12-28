"""GRAD-FINAL follow-up (RESEARCH_LOG 146): how simple is Hill in the 5 exact gradient directions? No PySR.

    uv run python experiments/probes/grad_yield_five.py > experiments/outputs/grad_yield_five.txt
"""
import h5py, numpy as np
from scipy.optimize import least_squares
iu=np.triu_indices(6)
for name,f in [("vm25","vonMises25_full"),("hill","hill_full"),("rh3","rotatedhill_full")]:
    X=h5py.File(f"data/hill_ladder_full/{f}.hdf")["stress"][()].astype(float); X=X if X.shape[1]==6 else X.T
    w=np.linalg.lstsq(X[:,iu[0]]*X[:,iu[1]],np.ones(len(X)),rcond=None)[0]
    M=np.zeros((6,6)); M[iu]=w/2; M=M+M.T
    G=X@M; G/=np.linalg.norm(G,axis=1,keepdims=True)
    V=np.linalg.svd(G,full_matrices=False)[2][:5]; Z=X@V.T
    r=least_squares(lambda c:np.sqrt(np.abs(Z**2@c))-1,np.linalg.lstsq(Z**2,np.ones(len(X)),rcond=None)[0])
    j=np.triu_indices(5); full=np.linalg.lstsq(Z[:,j[0]]*Z[:,j[1]],np.ones(len(X)),rcond=None)[0]
    print(name,"raw quadratic terms >1e-6:",int((abs(w)>1e-6*abs(w).max()).sum()),
      "| 5 squares only, error %.1e"%np.sqrt(np.mean(r.fun**2)),
      "| 15 terms, error %.1e"%np.sqrt(np.mean((np.sqrt((Z[:,j[0]]*Z[:,j[1]])@full)-1)**2)),
      "| cross terms:",np.round(np.sort(abs(full[j[0]!=j[1]]))[::-1]/abs(full).max(),3))
