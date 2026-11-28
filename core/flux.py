"""Reconstructed from manuscript; not historical source."""
import numpy as np
G=1.4
def prim(U):
 r=U[...,0];u=U[...,1]/r;v=U[...,2]/r;p=(G-1)*(U[...,3]-.5*r*(u*u+v*v));return r,u,v,p
def cons(r,u,v,p):
 r,u,v,p=np.broadcast_arrays(r,u,v,p);return np.stack((r,r*u,r*v,p/(G-1)+.5*r*(u*u+v*v)),-1)
def ent(U):
 r,u,v,p=prim(U);b=r/p;return np.stack(((G-np.log(p)+G*np.log(r))/(G-1)-.5*b*(u*u+v*v),b*u,b*v,-b),-1)
def lm(a,b):
 z=(b-a)/(b+a);x=z*z;small=np.abs(z)<1e-3;zz=np.where(small,.01,z)
 return (a+b)/2*np.where(small,1-x/3-4*x*x/45-44*x**3/945,zz/np.arctanh(zz))
def ec(L,R,axis):
 rl,ul,vl,pl=prim(L);rr,ur,vr,pr=prim(R);bl=rl/(2*pl);br=rr/(2*pr);u=(ul+ur)/2;v=(vl+vr)/2
 f=lm(rl,rr)*(u if axis==0 else v);p=(rl+rr)/(2*(bl+br));fx=u*f+p*(axis==0);fy=v*f+p*(axis==1)
 e=(1/(2*(G-1)*lm(bl,br))-.25*(ul*ul+ur*ur+vl*vl+vr*vr))*f+u*fx+v*fy
 return np.stack((f,fx,fy,e),-1)
def diss(L,R,axis,q=0.,kind='main',unit=False):
 rl,ul,vl,pl=prim(L);rr,ur,vr,pr=prim(R);u=(ul+ur)/2;v=(vl+vr)/2;un=u if axis==0 else v;ut=v if axis==0 else -u
 rho=(rl+rr)/2;p=(pl+pr)/2;a=np.sqrt(G*p/rho);dw=ent(R)-ent(L)
 C=np.zeros(rho.shape+(4,4),dtype=np.result_type(L,R));k=.5*(u*u+v*v)
 if kind=='main':
  ml=np.sqrt(ul*ul+vl*vl)/np.sqrt(G*pl/rl);mr=np.sqrt(ur*ur+vr*vr)/np.sqrt(G*pr/rr)
  m=np.maximum(np.maximum(ml,mr),np.where(np.real(un)>=0,un/a,-un/a));du=(ur-ul) if axis==0 else (vr-vl)
  J=(1+m)*(((pr-pl)/(pr+pl))**2+(du/(a*(1+m)))**2);sg=np.sqrt(G-1)
  C[...,0,0]=1;C[...,1,0]=u;C[...,2,0]=v;C[...,3,0]=k+a*a/(G-1)
  C[...,1,1]=a*(axis==0);C[...,2,1]=a*(axis==1);C[...,3,1]=a*un
  C[...,1,2]=-a*(axis==1);C[...,2,2]=a*(axis==0);C[...,3,2]=a*ut
  C[...,0,3]=-sg;C[...,1,3]=-sg*u;C[...,2,3]=-sg*v;C[...,3,3]=-sg*k;C*=np.sqrt(rho/G)[...,None,None]
  z=np.einsum('...ji,...j->...i',C,dw);w=np.zeros_like(z)
  if unit:w[...,2]=J*z[...,2]
  else:
   rm=(1-m)/(1+m);tau=m*np.sqrt(1+rm*rm);dm=m*rm/2;mu=un/a;ct=.2*m*m/(1+m)
   w[...,0]=(.55*(tau+dm)+3.96*J)*z[...,0]+.55*mu*z[...,1]
   w[...,1]=.55*mu*z[...,0]+(.55*(tau-dm)+3.96*J)*z[...,1]
   w[...,2]=(ct+q*J)*z[...,2];w[...,3]=ct*z[...,3]
  return a[...,None]*np.einsum('...ij,...j->...i',C,w)
 rho=lm(rl,rr);beta=lm(rl/(2*pl),rr/(2*pr));a=np.sqrt(G/(2*beta));p=rho*a*a/G;k=.25*(ul*ul+ur*ur+vl*vl+vr*vr)
 C[...,0,0]=1;C[...,0,1]=1;C[...,0,3]=1
 for j,sg in ((0,-1),(3,1)):
  C[...,1,j]=u+sg*a*(axis==0);C[...,2,j]=v+sg*a*(axis==1);C[...,3,j]=a*a/(G-1)+k+sg*a*un
 C[...,1,1]=u;C[...,2,1]=v;C[...,3,1]=k;C[...,1,2]=-(axis==1);C[...,2,2]=axis==0;C[...,3,2]=ut
 w=np.stack((rho/(2*G),(G-1)*rho/G,p,rho/(2*G)),-1)
 if unit:w[...,0]=0;w[...,1]=0;w[...,3]=0
 else:w[...,2]*=1+q
 return (np.where(np.real(un)>=0,un,-un)+a)[...,None]*np.einsum('...ij,...j->...i',C,w*np.einsum('...ji,...j->...i',C,dw))
def flux(L,R,axis,q=0.,kind='main'):return ec(L,R,axis)-.5*diss(L,R,axis,q,kind)
def states(M):
 ratio=(G+1)*M*M/((G-1)*M*M+2);u=M*np.sqrt(G);return cons(1,u,0,1),cons(ratio,u/ratio,0,1+2*G/(G+1)*(M*M-1))
