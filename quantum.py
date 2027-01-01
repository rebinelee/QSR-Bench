import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

def states(x):
    x=np.asarray(x,dtype=np.float64)
    n=x.shape[1]
    size=2**n
    bits=((np.arange(size)[:,None]>>np.arange(n))&1).astype(float)
    z=np.pi-x
    phase=np.exp(2j*(x@bits.T+(z[:,:-1]*z[:,1:])@np.abs(np.diff(bits)).T))
    a=phase.copy()
    for j in range(n):
        v=a.reshape(len(x),-1,2,2**j)
        u,w=v[:,:,0],v[:,:,1]
        u[:],w[:]=u+w,u-w
    return a*phase/size

def kernel(q,d,idx):
    uniq,inv=np.unique(idx.flatten(),return_inverse=True)
    data=np.vstack((q,d[uniq]))
    a=np.vstack([states(data[i:i+64]) for i in range(0,len(data),64)])
    refs=inv.reshape(idx.shape)+len(q)
    return np.array([abs(a[r]@a[i].conj())**2 for i,r in enumerate(refs)]).clip(0,1)

def circuit(x):
    return zz_feature_map(len(x),reps=2,entanglement='linear').assign_parameters(x.tolist())

def check(x,y):
    c=circuit(x).compose(circuit(y).inverse())
    p=abs(Statevector.from_instruction(c).data[0])**2
    a,b=states(np.stack((x,y)))
    assert abs(p-abs(np.vdot(a,b))**2)<1e-10
    return c
