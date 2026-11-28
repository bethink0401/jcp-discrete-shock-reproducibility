"""Multiprecision fixed-input audit using a separately coded scalar face flux.
mp.diff differentiates the scalar implementation; not a promoted FD Jacobian.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"vendor"))
import mpmath as m
import numpy as np,json,argparse
from spectral import components,symbol,mode

def pp(U):
 r=U[0];u=U[1]/r;v=U[2]/r;p=(m.mpf('1.4')-1)*(U[3]-r*(u*u+v*v)/2);return r,u,v,p

def flux_mp(L,R,axis,q=0,kind='main',unit=False):
 g=m.mpf('1.4');rl,ul,vl,pl=pp(L);rr,ur,vr,pr=pp(R)
 def logmean(a,b):
  z=(b-a)/(b+a)
  return (a+b)/2 if z==0 else (a+b)/2*z/m.atanh(z)
 def ent(r,u,v,p):
  b=r/p;return m.matrix([(g-m.log(p)+g*m.log(r))/(g-1)-b*(u*u+v*v)/2,b*u,b*v,-b])
 u=(ul+ur)/2;v=(vl+vr)/2;rho=(rl+rr)/2;p=(pl+pr)/2;a=m.sqrt(g*p/rho);un=u if axis==0 else v;ut=v if axis==0 else -u
 bl=rl/(2*pl);br=rr/(2*pr);mass=logmean(rl,rr)*un;ph=(rl+rr)/(2*(bl+br));fx=u*mass+ph*(axis==0);fy=v*mass+ph*(axis==1)
 ef=(1/(2*(g-1)*logmean(bl,br))-(ul*ul+ur*ur+vl*vl+vr*vr)/4)*mass+u*fx+v*fy
 ec=m.matrix([mass,fx,fy,ef]);dw=ent(rr,ur,vr,pr)-ent(rl,ul,vl,pl)
 C=m.matrix(4);W=m.matrix(4);k=(u*u+v*v)/2
 if kind=='main':
  ma=max(m.sqrt(ul*ul+vl*vl)/m.sqrt(g*pl/rl),m.sqrt(ur*ur+vr*vr)/m.sqrt(g*pr/rr),abs(un/a));du=(ur-ul) if axis==0 else (vr-vl)
  J=(1+ma)*(((pr-pl)/(pr+pl))**2+(du/(a*(1+ma)))**2);sg=m.sqrt(g-1)
  C=m.matrix([[1,0,0,-sg],[u,a*(axis==0),-a*(axis==1),-sg*u],[v,a*(axis==1),a*(axis==0),-sg*v],[k+a*a/(g-1),a*un,a*ut,-sg*k]])*m.sqrt(rho/g)
  if unit:W[2,2]=J
  else:
   rm=(1-ma)/(1+ma);tau=ma*m.sqrt(1+rm*rm);dm=ma*rm/2;mu=un/a
   W[0,0]=m.mpf('.55')*(tau+dm)+m.mpf('3.96')*J;W[1,1]=m.mpf('.55')*(tau-dm)+m.mpf('3.96')*J;W[0,1]=W[1,0]=m.mpf('.55')*mu
   W[2,2]=m.mpf('.2')*ma*ma/(1+ma)+q*J;W[3,3]=m.mpf('.2')*ma*ma/(1+ma)
  D=a*C*W*C.T
 else:
  rho=logmean(rl,rr);beta=logmean(bl,br);a=m.sqrt(g/(2*beta));p=rho*a*a/g;k=(ul*ul+ur*ur+vl*vl+vr*vr)/4;H=a*a/(g-1)+k
  C=m.matrix([[1,1,0,1],[u-a*(axis==0),u,-int(axis==1),u+a*(axis==0)],[v-a*(axis==1),v,int(axis==0),v+a*(axis==1)],[H-a*un,k,ut,H+a*un]])
  if unit:W[2,2]=p
  else:W[0,0]=W[3,3]=rho/(2*g);W[1,1]=(g-1)*rho/g;W[2,2]=(1+q)*p
  D=(abs(un)+a)*C*W*C.T
 return -D*dw/2 if unit else ec-D*dw/2

def jac(L,R,axis,kind,unit=False):
 ans=[]
 for side in [0,1]:
  J=m.matrix(4)
  for k in range(4):
   def f(t):
    a=L.copy();b=R.copy();(a if side==0 else b)[k]=t;return flux_mp(a,b,axis,kind=kind,unit=unit)
   v=m.diff(f,(L if side==0 else R)[k])
   for j in range(4):J[j,k]=v[j]
  ans.append(J)
 return ans

def make_blocks(U,left,kind):
 n=len(U);dx=m.mpf(1)/n;zero=lambda:m.matrix(4)
 X=[[zero() for i in range(n)] for j in range(3)];B=[[zero() for i in range(n)] for j in range(3)]
 for f in range(n+1):
  L=left if f==0 else U[f-1];R=U[min(f,n-1)]
  for target,unit in [(X,False),(B,True)]:
   jl,jr=jac(L,R,0,kind,unit)
   for cell,sg in [(f-1,-1),(f,1)]:
    if not 0<=cell<n:continue
    for col,J in ([(f-1,jl)] if f>0 else [])+[(min(f,n-1),jr)]:target[col-cell+1][cell]+=sg*J/dx
 AY=[];QY=[];AT=[];QT=[]
 for V in U:
  yl,yr=jac(V,V,1,kind);tl,tr=jac(V,V,1,kind,True);AY.append(yl+yr);QY.append(yl-yr);AT.append(tl+tr);QT.append(tl-tr)
 return X,B,AY,QY,AT,QT

def build(co,delta,q,ny,wide=True):
 X,B,AY,QY,AT,QT=co;n=len(AY);th=m.pi-delta;g=m.sin(th)*(1+m.cos(th))/2 if wide else m.sin(th)
 # Similarity D^-1 A D with shear component multiplied by i makes symbol real.
 D=m.diag([1,1,1j,1]);DI=m.diag([1,1,-1j,1]);out=[[X[k][i]+q*B[k][i] for i in range(n)] for k in range(3)];bo=[[B[k][i].copy() for i in range(n)] for k in range(3)]
 for i in range(n):
  out[1][i]+=(-1j*g*AY[i]-(1-m.cos(th))*(QY[i]+q*QT[i])-1j*q*m.sin(th)*AT[i])*ny
  bo[1][i]+=(-(1-m.cos(th))*QT[i]-1j*m.sin(th)*AT[i])*ny
 for k in range(3):
  for i in range(n):out[k][i]=DI*out[k][i]*D;bo[k][i]=DI*bo[k][i]*D
 return out,bo

def mv(A,x):
 n=len(x);return [A[1][i]*x[i]+(A[0][i]*x[i-1] if i else m.matrix(4,1))+(A[2][i]*x[i+1] if i<n-1 else m.matrix(4,1)) for i in range(n)]
def dot(x,y):return sum((a.T*b)[0] for a,b in zip(x,y))
def norm(x):return m.sqrt(sum(abs(z)**2 for a in x for z in a))
def transpose(A):
 n=len(A[1]);return [[m.matrix(4) if i==0 else A[2][i-1].T for i in range(n)],[a.T for a in A[1]],[m.matrix(4) if i==n-1 else A[0][i+1].T for i in range(n)]]
def inverse_iteration(A,seed,shift):
 n=len(seed);inv=[];upper=[]
 for i in range(n):
  h=A[1][i]-shift*m.eye(4)
  if i:h-=A[0][i]*upper[i-1]
  inv.append(h**-1);upper.append(inv[-1]*A[2][i])
 x=seed
 for iteration in range(100):
  y=[]
  for i in range(n):y.append(inv[i]*(x[i]-(A[0][i]*y[i-1] if i else m.matrix(4,1))))
  for i in range(n-2,-1,-1):y[i]-=upper[i]*y[i+1]
  scale=norm(y);y=[a/scale for a in y];av=mv(A,y);lam=dot(y,av)/dot(y,y);res=norm([a-lam*b for a,b in zip(av,y)])/max(m.mpf(1),abs(lam))
  x=y
  if res<m.power(10,-m.mp.dps+12):break
 return lam,x,res

def run(base,kind,dps,delta,q,ny):
 m.mp.dps=dps;data=np.load(base);U=data['U'];left=data['inflow'];co=components(U,left,1/len(U),kind,h=1e-25);Ad=symbol(co,np.pi-delta,1/ny,q,(.5,.25) if kind=='main' else (1.,));val,l,r,k=mode(Ad)
 D=np.tile([1,1,1j,1],len(U));rt=r/D;lt=l.conj()*D
 def seed(x):return [m.matrix([m.mpc(complex(z)) for z in x[i:i+4]]) for i in range(0,len(x),4)]
 # mpmath inputs preserve binary64 state exactly; constants follow decimal manuscript definitions.
 Um=[list(map(m.mpf,row)) for row in U];lm=list(map(m.mpf,left));cm=make_blocks(Um,lm,kind);A,B=build(cm,m.mpf(str(delta)),m.mpf(str(q)),ny,kind=='main');shift=m.mpc(complex(val)) + m.mpf('.05')
 lam,rr,res=inverse_iteration(A,seed(rt),shift);_,ll,resl=inverse_iteration(transpose(A),seed(lt),shift);sens=dot(ll,mv(B,rr))/dot(ll,rr)
 result=dict(base=base,kind=kind,dps=dps,delta=delta,q=q,eigenvalue=str(lam),sensitivity=str(sens),right_residual=str(res),left_residual=str(resl),double_seed=str(val))
 if kind=='main':
  # Independent explicit Schur coefficient, not a fit of finite-delta samples.
  ae,be=build(cm,m.mpf(0),m.mpf(str(q)),ny,True)
  vd,ld,rd,_=mode(symbol(co,np.pi,1/ny,q))
  le,re,_=inverse_iteration(ae,seed(rd/D),m.mpc(complex(vd))+m.mpf('.05'))
  _,lle,_=inverse_iteration(transpose(ae),seed(ld.conj()*D),m.mpc(complex(vd))+m.mpf('.05'))
  nn=len(U)
  def shear_solve(b):
   ds=[];us=[];ys=[]
   for i in range(nn):
    lower=-ae[0][i][2,2];diag=le-ae[1][i][2,2]
    if i:diag-=lower*us[-1]
    ds.append(diag);us.append(-ae[2][i][2,2]/diag);ys.append((b[i]-(lower*ys[-1] if i else 0))/diag)
   for i in range(nn-2,-1,-1):ys[i]-=us[i]*ys[i+1]
   return ys
  # In transformed coordinates E3=+ny Ay_cs/4, F3=-ny Ay_sc/4.
  fy=[-sum(cm[2][i][2,j]*re[i][j] for j in [0,1,3])*ny/4 for i in range(nn)]
  zz=shear_solve(fy)
  bz=[be[1][i][2,2]*zz[i]+(be[0][i][2,2]*zz[i-1] if i else 0)+(be[2][i][2,2]*zz[i+1] if i<nn-1 else 0) for i in range(nn)]
  ww=shear_solve(bz);action=[m.matrix([cm[2][i][j,2]*ww[i]*ny/4 if j!=2 else 0 for j in range(4)]) for i in range(nn)]
  chi=dot(lle,action)/dot(lle,re)
  result['endpoint_eigenvalue']=str(le);result['explicit_chi6']=str(chi);result['explicit_chi2']=str(16*chi)

 if q>0:
  for h in ['.001','.0005']:
   h=m.mpf(h);ap,_=build(cm,m.mpf(str(delta)),m.mpf(str(q))+h,ny,kind=='main');am,_=build(cm,m.mpf(str(delta)),m.mpf(str(q))-h,ny,kind=='main');vp,_,_=inverse_iteration(ap,rr,shift);vm,_,_=inverse_iteration(am,rr,shift);fd=(vp-vm)/(2*h);result['fd_'+str(h)]=str(fd);result['fd_rel_'+str(h)]=str(abs((fd-sens)/sens))
 out=f'results/precision_{kind}_{dps}_q{q}_delta{delta}.json';open(out,'w').write(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('--kind',default='main');p.add_argument('--dps',type=int,default=50);p.add_argument('--delta',type=float,default=.025);p.add_argument('--q',type=float,default=.198);p.add_argument('--ny',type=int,default=32);a=p.parse_args();run(a.base,a.kind,a.dps,a.delta,a.q,a.ny)
