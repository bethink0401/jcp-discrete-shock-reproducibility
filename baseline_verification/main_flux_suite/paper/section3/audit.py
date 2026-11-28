from pathlib import Path
import sys,json
import os
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
import numpy as np
from scipy.linalg import block_diag
sys.path.insert(0,'input/sixth_order_selection')
from spectral import components,mode,symbol,coeff
from flux import prim

results=[]
for M in [6,10]:
 data=np.load(f'input/sixth_order_selection/data/accepted_main_M{M}_N128.npz')
 U,up=data['U'],data['inflow'];n=len(U);dx=1/n;dy=1/32
 co=components(U,up,dx,h=1e-25)
 L=np.vstack((up,U));R=np.vstack((U,U[-1]))
 rl,ul,vl,pl=prim(L);rr,ur,vr,pr=prim(R)
 a=np.sqrt(1.4*(pl+pr)/(rl+rr))
 m=np.maximum.reduce([abs(ul)/np.sqrt(1.4*pl/rl),abs(ur)/np.sqrt(1.4*pr/rr),abs((ul+ur)/2)/a])
 J=(1+m)*(((pr-pl)/(pr+pl))**2+((ur-ul)/(a*(1+m)))**2)
 d=.5*a*J*.5*(pl+pr)*.5*(rl/pl+rr/pr)
 B=np.zeros((n,n))
 for f in range(n+1):
  for cell,sgn in ((f-1,-1),(f,1)):
   if not 0<=cell<n:continue
   if f>0:B[cell,f-1]+=sgn*d[f]/rl[f]/dx
   B[cell,min(f,n-1)]-=sgn*d[f]/rr[f]/dx
 c=np.array([4*i+k for i in range(n) for k in [0,1,3]])
 s=4*np.arange(n)+2
 H=block_diag(*co['Ay']);Q=block_diag(*co['Q']);end=co['X']-2*Q/dy
 val,lc,rc,k=mode(end[np.ix_(c,c)])
 S=end[np.ix_(s,s)];Bs=co['Bx'][np.ix_(s,s)]
 E=-1j*H[np.ix_(c,s)]/(4*dy);F=-1j*H[np.ix_(s,c)]/(4*dy)
 ar=lc.conj()@E/np.vdot(lc,rc);b=F@rc;q=.198
 Rq=np.linalg.inv(val*np.eye(n)-S-q*Bs);R0=np.linalg.inv(val*np.eye(n)-S)
 chi=ar@Rq@Bs@Rq@b;chic=coeff(co,dy,q)[1]/16
 K1=ar@(Rq-R0)@b;K2=q*ar@Rq@Bs@R0@b
 A=symbol(co,np.pi-np.pi/16,dy,q,weights=(.5,.25))
 lam,ll,rr,kk=mode(A,val);x=rr[c];u=ll[c].conj()
 EE=A[np.ix_(c,s)];FF=A[np.ix_(s,c)];RH=np.linalg.inv(lam*np.eye(n)-A[np.ix_(s,s)])
 sb=u@EE@RH@Bs@RH@FF@x/(u@(np.eye(3*n)+EE@RH@RH@FF)@x)
 sd=np.vdot(ll,co['Bx']@rr)/np.vdot(ll,rr)
 row={'Mach':M,'B_relative':float(np.linalg.norm(B-Bs)/np.linalg.norm(Bs)),
      'chi_relative':float(abs(chi-chic)/abs(chic)),
      'resolvent_identity_relative':float(abs(K1-K2)/abs(K2)),
      'sensitivity_identity_relative':float(abs(sb-sd)/abs(sd))}
 results.append(row)
print(json.dumps(results,indent=2))
with open('paper/section3/audit_results.json','w') as f:json.dump(results,f,indent=2)
