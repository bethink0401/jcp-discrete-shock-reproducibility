"""Independent Euler/Rusanov finite-volume implementation for endpoint transfer.

No imports from the uploaded research-flux implementation. q acts ONLY on
the normal entropy-variable shear channel specified in manuscript Eq. (6.3).
"""
import numpy as np
from scipy.linalg import eig, solve, block_diag

GAMMA = 1.4

def primitive(U):
    rho = U[..., 0]
    u, v = U[..., 1] / rho, U[..., 2] / rho
    p = (GAMMA - 1) * (U[..., 3] - .5 * rho * (u*u + v*v))
    return rho, u, v, p

def conserved(rho, u, v, p):
    rho, u, v, p = np.broadcast_arrays(rho, u, v, p)
    return np.stack((rho, rho*u, rho*v, p/(GAMMA-1)+rho*(u*u+v*v)/2), -1)

def far_states(M):
    compression = (GAMMA+1)*M*M/((GAMMA-1)*M*M+2)
    u = M*np.sqrt(GAMMA)
    return conserved(1.,u,0.,1.), conserved(compression,u/compression,0.,1+2*GAMMA/(GAMMA+1)*(M*M-1))

def physical(U, axis):
    rho,u,v,p = primitive(U)
    un = u if axis == 0 else v
    return np.stack((rho*un, rho*u*un+p*(axis==0), rho*v*un+p*(axis==1), (U[...,3]+p)*un),-1)

def entropy_variables(U):
    rho,u,v,p = primitive(U)
    return np.stack(((GAMMA-np.log(p)+GAMMA*np.log(rho))/(GAMMA-1)-rho*(u*u+v*v)/(2*p),rho*u/p,rho*v/p,-rho/p),-1)

def speed(L,R,axis):
    rl,ul,vl,pl=primitive(L); rr,ur,vr,pr=primitive(R)
    al=np.sqrt(GAMMA*pl/rl); ar=np.sqrt(GAMMA*pr/rr)
    unl=ul if axis==0 else vl; unr=ur if axis==0 else vr
    # Branch extension is used only for differentiating a differentiable full
    # flux at the real base. At equal states the speed derivative is multiplied
    # by the zero jump; transverse Jacobians are evaluated analytically.
    sl=np.where(unl.real>=0,unl,-unl)+al
    sr=np.where(unr.real>=0,unr,-unr)+ar
    return np.where(sl.real>=sr.real,sl,sr)

def shear_channel(L,R):
    _,_,vl,pl=primitive(L); _,_,vr,pr=primitive(R)
    t=np.zeros(L.shape,dtype=np.result_type(L,R));t[...,2]=1.;t[...,3]=(vl+vr)/2
    pairing=np.sum(t*(entropy_variables(R)-entropy_variables(L)),axis=-1)
    return -.5*(speed(L,R,0)*(pl+pr)/2*pairing)[...,None]*t

def rusanov(L,R,axis):
    return .5*(physical(L,axis)+physical(R,axis))-.5*speed(L,R,axis)[...,None]*(R-L)

def normal_flux(L,R,q=0.):
    return rusanov(L,R,0)+q*shear_channel(L,R)

def normal_residual(U,left,dx,q=0.):
    L=np.concatenate((left[None,:],U),axis=0)
    R=np.concatenate((U,U[-1:]),axis=0)
    f=normal_flux(L,R,q)
    return -(f[1:]-f[:-1])/dx

def residual_2d(V,left,dx,dy,q=0.,weights=(1.,)):
    n,ny,_=V.shape
    L=np.concatenate((np.broadcast_to(left,(1,ny,4)),V),axis=0)
    R=np.concatenate((V,V[-1:]),axis=0)
    fx=normal_flux(L,R,q)
    out=-(fx[1:]-fx[:-1])/dx
    # Symmetric two-point physical central flux, with conservative pairwise
    # wide interactions; transverse dissipation stays nearest-neighbor.
    for r,w in enumerate(weights,1):
        plus=np.roll(V,-r,axis=1); minus=np.roll(V,r,axis=1)
        out-=w*(.5*(physical(V,1)+physical(plus,1))-.5*(physical(minus,1)+physical(V,1)))/dy
    plus=np.roll(V,-1,axis=1)
    df=-.5*speed(V,plus,1)[...,None]*(plus-V)
    out-=(df-np.roll(df,1,axis=1))/dy
    return out

def face_jacobian(L,R,channel=False):
    fn=shear_channel if channel else lambda l,r:rusanov(l,r,0)
    ans=[]
    for side in (0,1):
        J=np.zeros(L.shape[:-1]+(4,4))
        for k in range(4):
            lc=L.astype(complex);rc=R.astype(complex)
            step=1e-25*np.maximum(1,np.abs((L if side==0 else R)[...,k]))
            (lc if side==0 else rc)[...,k]+=1j*step
            J[...,k]=fn(lc,rc).imag/step[...,None]
        ans.append(J)
    return ans

def assemble(jl,jr,dx):
    n=len(jl)-1; A=np.zeros((4*n,4*n))
    for f in range(n+1):
        for row,sign in ((f-1,-1),(f,1)):
            if 0<=row<n:
                sl=slice(4*row,4*row+4)
                if f>0:A[sl,4*(f-1):4*f]+=sign*jl[f]/dx
                col=min(f,n-1);A[sl,4*col:4*col+4]+=sign*jr[f]/dx
    return A

def transverse_jacobian(U):
    # dG/dU for the full Euler physical flux; independently complex-differenced
    # smooth physical flux (no nonsmooth wave-speed differentiation needed).
    A=np.zeros(U.shape[:-1]+(4,4))
    for k in range(4):
        z=U.astype(complex);z[...,k]+=1e-25j
        A[...,k]=physical(z,1).imag/1e-25
    return A

def components(U,left,dx):
    L=np.vstack((left,U));R=np.vstack((U,U[-1]))
    jl,jr=face_jacobian(L,R);bl,br=face_jacobian(L,R,True)
    rho,u,v,p=primitive(U)
    assert np.max(abs(v))==0
    return dict(X=assemble(jl,jr,dx),B=assemble(bl,br,dx),Ay=block_diag(*transverse_jacobian(U)),D=block_diag(*[a*np.eye(4) for a in np.sqrt(GAMMA*p/rho)]))

def symbol(co,delta,dy,q,wide=False):
    # Stable trigonometric expressions for theta=pi-delta.
    g=np.sin(delta)*(np.sin(delta/2)**2 if wide else 1.)
    d=2*np.cos(delta/2)**2
    return co['X'].astype(complex)+q*co['B']-1j*g*co['Ay']/dy-d*co['D']/dy

def indices(n):
    return np.array([4*i+k for i in range(n) for k in (0,1,3)]),np.arange(n)*4+2

def modal(A,target=None,scale=None):
    if scale is None:scale=np.ones(len(A))
    As=A/scale[:,None]*scale[None,:]
    vals,ls,rs=eig(As,left=True,right=True)
    if target is None:
        # Deterministic target: rightmost compression eigenvalue; conjugate
        # pair tie is broken toward the positive imaginary part.
        candidates=np.where(vals.real>=np.max(vals.real)-1e-7)[0]
        j=candidates[np.argmax(vals[candidates].imag)]
    else:j=np.argmin(abs(vals-target))
    l=ls[:,j]/scale;r=rs[:,j]*scale
    cond=1/abs(np.vdot(ls[:,j],rs[:,j]))
    gap=np.sort(abs(vals-vals[j]))[1]
    return vals[j],l,r,cond,gap

def endpoint(co,dy,q,scale):
    n=len(scale)//4;c,s=indices(n);A=symbol(co,0.,dy,q)
    C=A[np.ix_(c,c)];S=A[np.ix_(s,s)];B=co['B'][np.ix_(s,s)]
    val,l,r,cond,gap=modal(C,scale=scale[c])
    E=-1j*co['Ay'][np.ix_(c,s)]/dy;F=-1j*co['Ay'][np.ix_(s,c)]/dy
    H=val*np.eye(n)-S
    chi=np.vdot(l,E@solve(H,B@solve(H,F@r)))/np.vdot(l,r)
    sep=np.min(abs(np.linalg.eigvals(S)-val))
    scaledH=H/scale[s,None]*scale[None,s]
    resolvent=1/np.linalg.svd(scaledH,compute_uv=False)[-1]
    return dict(value=val,l=l,r=r,chi2=chi,condition=cond,compression_gap=gap,shear_gap=sep,resolvent_norm=resolvent)
