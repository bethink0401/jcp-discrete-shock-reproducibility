"""Full face differencing; no freezing of state-dependent dissipation."""
import numpy as np
from scipy.linalg import eig
from flux import flux,diss

def face_jac(L,R,axis,kind='main',q=0.,h=1e-6,order=4,unit=False):
 out=[]
 fn=(lambda a,b:-.5*diss(a,b,axis,kind=kind,unit=True)) if unit else (lambda a,b:flux(a,b,axis,q,kind))
 for side in range(2):
  J=np.zeros(L.shape[:-1]+(4,4))
  for k in range(4):
   state=L if side==0 else R;step=h*np.maximum(1,np.abs(state[...,k]));d=np.zeros_like(state);d[...,k]=step
   def ev(t):return fn(L+t*d,R) if side==0 else fn(L,R+t*d)
   if order==0:
    dc=d.astype(complex);J[...,k]=np.imag(fn(L.astype(complex)+1j*dc,R) if side==0 else fn(L,R.astype(complex)+1j*dc))/step[...,None]
   elif order==4:J[...,k]=(ev(-2)-8*ev(-1)+8*ev(1)-ev(2))/(12*step[...,None])
   else:J[...,k]=(ev(1)-ev(-1))/(2*step[...,None])
  out.append(J)
 return out

def components(U,inflow,dx,kind='main',h=1e-6):
 order=0 if h<1e-15 else 4
 n=len(U);L=np.vstack((inflow,U));R=np.vstack((U,U[-1]));JL,JR=face_jac(L,R,0,kind,h=h,order=order)
 BL,BR=face_jac(L,R,0,kind,h=h,order=order,unit=True)
 def assemble(jl,jr):
  X=np.zeros((4*n,4*n))
  for f in range(n+1):
   for cell,sgn in ((f-1,-1),(f,1)):
    if not 0<=cell<n:continue
    row=slice(4*cell,4*cell+4)
    if f>0:X[row,4*(f-1):4*f]+=sgn*jl[f]/dx
    col=min(f,n-1);X[row,4*col:4*col+4]+=sgn*jr[f]/dx
  return X
 YL,YR=face_jac(U,U,1,kind,h=h,order=order);TL,TR=face_jac(U,U,1,kind,h=h,order=order,unit=True)
 return dict(X=assemble(JL,JR),Bx=assemble(BL,BR),Ay=YL+YR,Q=YL-YR,At=TL+TR,Qt=TL-TR)

def symbol(comp,theta,dy,q=0.,weights=(1.,)):
 A=comp['X'].astype(complex)+q*comp['Bx'];n=len(comp['Ay']);g=sum(w*np.sin(r*theta) for r,w in enumerate(weights,1))
 for i in range(n):
  sl=slice(4*i,4*i+4)
  A[sl,sl]+=-1j*g*comp['Ay'][i]/dy-(1-np.cos(theta))*(comp['Q'][i]+q*comp['Qt'][i])/dy-1j*q*np.sin(theta)*comp['At'][i]/dy
 return A

def channel(comp,theta,dy):
 B=comp['Bx'].astype(complex).copy()
 for i in range(len(comp['Ay'])):
  sl=slice(4*i,4*i+4);B[sl,sl]+=-(1-np.cos(theta))*comp['Qt'][i]/dy-1j*np.sin(theta)*comp['At'][i]/dy
 return B

def mode(A,target=None):
 vals,ls,rs=eig(A,left=True,right=True);j=np.argmax(vals.real) if target is None else np.argmin(abs(vals-target))
 l=ls[:,j];r=rs[:,j];return vals[j],l,r,float(1/abs(np.vdot(l,r)))

def coeff(comp,dy,q=0.):
 n=len(comp['Ay']);c=np.array([4*i+k for i in range(n) for k in [0,1,3]]);s=np.arange(n)*4+2
 A=symbol(comp,np.pi,dy,q);C=A[np.ix_(c,c)];S=A[np.ix_(s,s)];val,l,r,cond=mode(C)
 Ay=np.zeros_like(A)
 for i in range(n):Ay[4*i:4*i+4,4*i:4*i+4]=comp['Ay'][i]
 K=-Ay[np.ix_(c,s)]/dy;L=-Ay[np.ix_(s,c)]/dy;Bs=channel(comp,np.pi,dy)[np.ix_(s,s)]
 from scipy.linalg import solve
 H=val*np.eye(n)-S;z=solve(H,L@r);w=solve(H,Bs@z);chi=-np.vdot(l,K@w)/np.vdot(l,r)
 return val,chi,cond
if __name__=='__main__':
 import argparse,json,csv
 p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('--kind',default='main');p.add_argument('--ny',type=int,default=32);p.add_argument('--h',type=float,default=1e-6);a=p.parse_args();data=np.load(a.base);U=data['U'];co=components(U,data['inflow'],1/len(U),a.kind,a.h)
 np.savez(a.base.replace('.npz','_components.npz'),**co);dy=1/a.ny;rows=[]
 for q in [0,.198,.396]:
  if a.kind=='main':
   end,chi,cond=coeff(co,dy,q);print('ENDPOINT',q,end,chi,cond,flush=True)
   for tag,weights,power,factor in [('nearest',(1.,),2,1),('wide',(.5,.25),6,1/16)]:
    prev=end
    for delta in [.1,.05,.025,.0125]:
     A=symbol(co,np.pi-delta,dy,q,weights);v,l,r,k=mode(A,prev);prev=v;direct=np.vdot(l,channel(co,np.pi-delta,dy)@r)/np.vdot(l,r);pred=delta**power*chi*factor
     rows.append(dict(q=q,template=tag,delta=delta,lambda_re=v.real,lambda_im=v.imag,sensitivity_re=direct.real,sensitivity_im=direct.imag,prediction_re=pred.real,prediction_im=pred.imag,relative_error=abs(direct-pred)/abs(direct),condition=k))
  else:
   v,l,r,k=mode(symbol(co,np.pi,dy,q));rows.append(dict(q=q,lambda_re=v.real,lambda_im=v.imag,condition=k));print(rows[-1],flush=True)
 with open(a.base.replace('.npz','_spectrum.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
