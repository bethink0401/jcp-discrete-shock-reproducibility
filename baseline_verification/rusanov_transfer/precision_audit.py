"""Independent arbitrary-precision analytic linearization and block solves.

The saved binary64 Rusanov base is held fixed. Flux constants use decimal 1.4.
No binary64 Jacobian is promoted to higher precision. Right/left eigenvectors
are inverse-iterated with separately assembled high-precision block matrices.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,csv,argparse,time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import mpmath as mp
import numpy as np
from core import components,endpoint,symbol,modal

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data'

def pp(U):
    g=mp.mpf('1.4');rho,mx,my,e=U;u=mx/rho;v=my/rho
    p=(g-1)*(e-(mx*mx+my*my)/(2*rho));a=mp.sqrt(g*p/rho)
    return rho,u,v,p,a,(e+p)/rho

def df(U):
    g=mp.mpf('1.4');rho,u,v,p,a,H=pp(U)
    assert v==0
    return mp.matrix([[0,1,0,0],[(g-3)*u*u/2,(3-g)*u,0,g-1],[0,0,u,0],[u*((g-1)*u*u/2-H),H-(g-1)*u*u,0,g*u]])

def wave_derivative(U):
    g=mp.mpf('1.4');rho,u,v,p,a,H=pp(U);sign=1 if u>=0 else -1
    return mp.matrix([[ -sign*u/rho+a/2*((g-1)*u*u/(2*p)-1/rho), sign/rho-a*(g-1)*u/(2*p), 0, a*(g-1)/(2*p)]])

def face(L,R):
    rl,ul,vl,pl,al,_=pp(L);rr,ur,vr,pr,ar,_=pp(R)
    sl=abs(ul)+al;sr=abs(ur)+ar;alpha=max(sl,sr)
    JL=df(L)/2+alpha*mp.eye(4)/2;JR=df(R)/2-alpha*mp.eye(4)/2
    jump=mp.matrix([r-l for l,r in zip(L,R)])
    if sl>=sr:JL-=jump*wave_derivative(L)/2
    else:JR-=jump*wave_derivative(R)/2
    # Derivative of t_s^T[W] at v_L=v_R=0 is
    # (rho_L/p_L+rho_R/p_R)(dv_R-dv_L)/2.
    k=alpha*((pl+pr)/2)*(rl/pl+rr/pr)/4
    BL=mp.matrix(4);BR=mp.matrix(4);BL[2,2]=k/rl;BR[2,2]=-k/rr
    return JL,JR,BL,BR

def build_components(U,left):
    n=len(U);X=[[mp.matrix(4) for _ in range(n)] for _ in range(3)]
    B=[[mp.matrix(4) for _ in range(n)] for _ in range(3)]
    for f in range(n+1):
        L=left if f==0 else U[f-1];R=U[min(f,n-1)]
        jl,jr,bl,br=face(L,R)
        for target,ls,rs in ((X,jl,jr),(B,bl,br)):
            for cell,sgn in ((f-1,-1),(f,1)):
                if 0<=cell<n:
                    for col,j in ([(f-1,ls)] if f>0 else [])+[(min(f,n-1),rs)]:
                        target[col-cell+1][cell]+=sgn*n*j
    AY=[];D=[];g=mp.mpf('1.4')
    for u0 in U:
        rho,u,v,p,a,H=pp(u0)
        AY.append(mp.matrix([[0,0,1,0],[0,0,u,0],[(g-1)*u*u/2,-(g-1)*u,0,g-1],[0,0,H,0]]));D.append(a)
    return X,B,AY,D

def assemble(co,delta,q,wide):
    X,B,AY,D=co;n=len(D);s=mp.sin(delta)
    g=s*mp.sin(delta/2)**2 if wide else s
    d=2*mp.cos(delta/2)**2;T=mp.diag([1,1,1j,1]);TI=mp.diag([1,1,-1j,1])
    A=[[TI*(X[k][i]+q*B[k][i])*T for i in range(n)] for k in range(3)]
    for i in range(n):A[1][i]+=TI*(-1j*g*32*AY[i]-d*32*D[i]*mp.eye(4))*T
    return A

def transpose(A):
    n=len(A[1]);b=A[1][0].rows
    return [[mp.matrix(b) if i==0 else A[2][i-1].T for i in range(n)],[x.T for x in A[1]],[mp.matrix(b) if i==n-1 else A[0][i+1].T for i in range(n)]]

def mv(A,x):
    n=len(x);b=x[0].rows
    return [A[1][i]*x[i]+(A[0][i]*x[i-1] if i else mp.matrix(b,1))+(A[2][i]*x[i+1] if i<n-1 else mp.matrix(b,1)) for i in range(n)]
def dot(x,y):return sum((a.T*b)[0] for a,b in zip(x,y))
def hdot(x,y):return sum((a.H*b)[0] for a,b in zip(x,y))
def norm(x):return mp.sqrt(sum(abs(v)**2 for a in x for v in a))

def factor(A,shift):
    n=len(A[1]);b=A[1][0].rows;inv=[];upper=[]
    for i in range(n):
        h=A[1][i]-shift*mp.eye(b)
        if i:h-=A[0][i]*upper[i-1]
        inv.append(h**-1);upper.append(inv[-1]*A[2][i])
    def solve(rhs):
        y=[]
        for i in range(n):y.append(inv[i]*(rhs[i]-(A[0][i]*y[i-1] if i else mp.matrix(b,1))))
        for i in range(n-2,-1,-1):y[i]-=upper[i]*y[i+1]
        return y
    return solve

def inverse(A,seed,lam_seed):
    solve=factor(A,lam_seed+mp.mpf('.05'));x=seed
    for it in range(100):
        y=solve(x);length=norm(y);x=[z/length for z in y];av=mv(A,x)
        lam=hdot(x,av)/hdot(x,x);res=norm([a-lam*b for a,b in zip(av,x)])/max(1,abs(lam))
        if res<mp.power(10,-mp.mp.dps+12):break
    if res>=mp.power(10,-mp.mp.dps+12):raise RuntimeError(f'inverse iteration failed {res}')
    return lam,x,res,it+1

def seeds(l,r):
    n=len(r)//4;T=np.tile([1,1,1j,1],n)
    def vec(z):return [mp.matrix([mp.mpc(complex(x)) for x in z[4*i:4*i+4]]) for i in range(n)]
    return vec(l.conj()*T),vec(r/T)

def audit_setup(M):
    z=np.load(DATA/f'rusanov_M{M}_N64.npz');U=z['U'];left=z['inflow'];scale=z['scale']
    cd=components(U,left,1/64)
    cm=build_components([list(map(mp.mpf,u)) for u in U],list(map(mp.mpf,left)))
    # Independent analytic assembly vs full complex-step flux differentiation.
    n=len(U);Xm=np.zeros((4*n,4*n));Bm=Xm.copy()
    for i in range(n):
        for off in (-1,0,1):
            if 0<=i+off<n:
                Xm[4*i:4*i+4,4*(i+off):4*(i+off)+4]=np.array(cm[0][off+1][i].tolist(),float)
                Bm[4*i:4*i+4,4*(i+off):4*(i+off)+4]=np.array(cm[1][off+1][i].tolist(),float)
    assembly=dict(M=M,normal_jacobian_relative_difference=float(np.linalg.norm((Xm-cd['X'])/scale[:,None]*scale[None,:])/np.linalg.norm(Xm/scale[:,None]*scale[None,:])),channel_relative_difference=float(np.linalg.norm(Bm-cd['B'])/np.linalg.norm(Bm)))
    return U,left,scale,cd,cm,assembly

def endpoint_mp(cd,cm,scale,q):
    ep=endpoint(cd,1/32,float(q),scale);n=len(scale)//4;c=np.array([4*i+k for i in range(n) for k in (0,1,3)])
    rr=np.zeros(4*n,complex);ll=rr.copy();rr[c]=ep['r'];ll[c]=ep['l']
    ls,rs=seeds(ll,rr);A=assemble(cm,mp.mpf(0),q,False)
    lam,r,res,it=inverse(A,rs,mp.mpc(complex(ep['value'])))
    _,l,resl,itl=inverse(transpose(A),ls,mp.mpc(complex(ep['value'])))
    chi=coefficient(cm,q,lam,l,r)
    return lam,l,r,chi,max(res,resl)

def coefficient(cm,q,lam,l,r):
    n=len(r);A=assemble(cm,mp.mpf(0),q,False)
    # Form the scalar shear resolvent once, using endpoint eigenvalue.
    S=[[mp.matrix([[a[2,2]]]) for a in blocks] for blocks in A]
    solve=factor(S,lam) # solves (S-lambda I)z=b
    rhs=[mp.matrix([-32*sum(cm[2][i][2,k]*r[i][k] for k in (0,1,3))]) for i in range(n)]
    z=[-x for x in solve(rhs)]
    Bs=[[mp.matrix([[a[2,2]]]) for a in blocks] for blocks in cm[1]]
    w=[-x for x in solve(mv(Bs,z))]
    feedback=[mp.matrix([32*cm[2][i][k,2]*w[i][0] if k!=2 else 0 for k in range(4)]) for i in range(n)]
    chi=dot(l,feedback)/dot(l,r)
    return chi

def writecsv(name,data):
    with (DATA/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def run(dps=50,nylist=(32,64,128,256,512)):
    mp.mp.dps=dps;q=mp.mpf('.001');results=[];eps=[];assemblies=[]
    old=list(csv.DictReader((DATA/'double_validation.csv').open()))
    for M in (6,10):
        U,left,scale,cd,cm,assembly=audit_setup(M);assemblies.append(assembly)
        lam0,l0,r0,chi,res0=endpoint_mp(cd,cm,scale,q)
        eps.append(dict(M=M,dps=dps,lambda_re=str(lam0.real),lambda_im=str(lam0.imag),chi2_re=str(chi.real),chi2_im=str(chi.imag),chi6_re=str(chi.real/16),chi6_im=str(chi.imag/16),residual=str(res0)))
        print('ENDPOINT',M,dps,str(lam0),str(chi),flush=True)
        for wide in (False,True):
            tag='wide' if wide else 'nearest'
            # Every prescribed finite mode is seeded by the independently
            # tracked double-precision branch; its value is then recomputed.
            for ny in sorted(nylist,reverse=True):
                delta=2*mp.pi/ny
                match=next(x for x in old if int(x['M'])==M and x['template']==tag and int(x['Ny'])==ny)
                vd,ld,rd,k,gap=modal(symbol(cd,float(delta),1/32,float(q),wide),complex(float(match['lambda_re']),float(match['lambda_im'])),scale)
                ls,rs=seeds(ld,rd);A=assemble(cm,delta,q,wide)
                lam,r,res,it=inverse(A,rs,mp.mpc(complex(vd)))
                _,l,resl,itl=inverse(transpose(A),ls,mp.mpc(complex(vd)))
                direct=dot(l,mv(cm[1],r))/dot(l,r)
                pred=delta**(6 if wide else 2)*chi/(16 if wide else 1)
                row=dict(M=M,template=tag,Ny=ny,ell=ny//2-1,q=str(q),delta=str(delta),dps=dps,
                    lambda_re=str(lam.real),lambda_im=str(lam.imag),sensitivity_re=str(direct.real),sensitivity_im=str(direct.imag),
                    prediction_re=str(pred.real),prediction_im=str(pred.imag),relative_error_complex=str(abs(pred-direct)/abs(direct)),relative_error_growth=str(abs(pred.real-direct.real)/abs(direct.real)),right_residual=str(res),left_residual=str(resl))
                results.append(row);print('POINT',M,tag,ny,'growth',mp.nstr(direct.real,9),'errors',mp.nstr(abs(pred-direct)/abs(direct),7),mp.nstr(abs(pred.real-direct.real)/abs(direct.real),7),flush=True)
                writecsv(f'precision_{dps}.csv',results)
        writecsv(f'endpoint_precision_{dps}.csv',eps)
    (DATA/f'analytic_assembly_{dps}.json').write_text(json.dumps(assemblies,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dps',type=int,default=50);parser.add_argument('--ny',type=int,nargs='+',default=[32,64,128,256,512]);args=parser.parse_args();run(args.dps,args.ny)
