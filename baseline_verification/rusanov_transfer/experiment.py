"""Frozen endpoint prediction and separate finite-wave-number validation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import argparse,json,csv,time,hashlib
import numpy as np
from core import components,endpoint,symbol,modal,indices,residual_2d,normal_residual

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data'
def dump(name,x): (DATA/name).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def rows(name,x):
    with (DATA/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def load(M):
    z=np.load(DATA/f'rusanov_M{M}_N64.npz')
    return z['U'],z['inflow'],z['scale'],components(z['U'],z['inflow'],1/64)

def predict():
    protocol=dict(Mach=[6,10],Nx=64,dy=1/32,Ny=[32,64,128],ell_rule='Ny/2-1',q0=.001,
       templates={'nearest':[1.],'wide':[.5,.25]},
       target='Rightmost endpoint compression eigenvalue; conjugate-pair tie favors positive imaginary part. Continue this branch, not independently rightmost at each wave number.',
       intervention='Only normal extra shear flux -q/2 alpha_x pbar t_s t_s^T [W]; no transverse parameter term.',
       predicted_powers={'nearest':2,'wide':6},coefficient_ratio='chi6=chi2/16',
       scope='New independent implementation of the manuscript standard Rusanov definitions; original independent source/base was not supplied. Wide case is a Rusanov-based modified central stencil, not unmodified standard Rusanov.',
       fixed_inputs='Existing manuscript and research-flux results were known. This protocol is saved before this experiment finite-wave-number validation; it is not external preregistration.',
       optional_finite_shift={'q_from':0.,'q_to':.01,'Ny':32,'quadrature_orders':[4,8]},
       base_sha256={str(M):hashlib.sha256((DATA/f'rusanov_M{M}_N64.npz').read_bytes()).hexdigest() for M in (6,10)})
    dump('protocol.json',protocol)
    out=[];checks=[]
    for M in protocol['Mach']:
        U,left,scale,co=load(M);c,s=indices(len(U))
        t=time.perf_counter();ep=endpoint(co,protocol['dy'],protocol['q0'],scale);elapsed=time.perf_counter()-t
        checks.append(dict(M=M,lambda_re=ep['value'].real,lambda_im=ep['value'].imag,chi2_re=ep['chi2'].real,chi2_im=ep['chi2'].imag,
          chi6_re=ep['chi2'].real/16,chi6_im=ep['chi2'].imag/16,scaled_condition=ep['condition'],compression_gap=ep['compression_gap'],shear_gap=ep['shear_gap'],scaled_resolvent_norm=ep['resolvent_norm'],
          channel_compression_columns=float(np.max(abs(co['B'][:,c]))),channel_compression_rows=float(np.max(abs(co['B'][c,:]))),endpoint_crossblock=float(np.max(abs(symbol(co,0,protocol['dy'],protocol['q0'])[np.ix_(c,s)]))),endpoint_compute_seconds=elapsed))
        for tag,power in protocol['predicted_powers'].items():
            chi=ep['chi2']/(16 if tag=='wide' else 1)
            for ny in protocol['Ny']:
                delta=2*np.pi/ny;pred=delta**power*chi
                out.append(dict(M=M,template=tag,Ny=ny,ell=ny//2-1,delta=delta,q=protocol['q0'],power=power,prediction_re=pred.real,prediction_im=pred.imag))
    rows('endpoint_conditions.csv',checks);rows('frozen_predictions.csv',out)
    print(json.dumps(checks,indent=2),flush=True)

def validate():
    protocol=json.loads((DATA/'protocol.json').read_text());out=[];audit=[]
    predicted=list(csv.DictReader((DATA/'frozen_predictions.csv').open()))
    for M in protocol['Mach']:
        U,left,scale,co=load(M);ep=endpoint(co,protocol['dy'],protocol['q0'],scale)
        for tag in ('nearest','wide'):
            # Smooth continuation from endpoint; save all intermediate tracking
            # diagnostics. Only the 3 prescribed samples enter accuracy tables.
            prev=ep['value'];oldr=None
            targets=sorted([(2*np.pi/ny,ny) for ny in protocol['Ny']])
            lastdelta=0.
            for delta,ny in targets:
                for dd in np.linspace(lastdelta,delta,5)[1:]:
                    A=symbol(co,dd,protocol['dy'],protocol['q0'],tag=='wide')
                    val,l,r,cond,gap=modal(A,prev,scale)
                    overlap=1. if oldr is None else abs(np.vdot(oldr/scale,r/scale))/(np.linalg.norm(oldr/scale)*np.linalg.norm(r/scale))
                    audit.append(dict(M=M,template=tag,delta=dd,lambda_re=val.real,lambda_im=val.imag,condition=cond,gap=gap,overlap=overlap))
                    prev=val;oldr=r
                sens=np.vdot(l,co['B']@r)/np.vdot(l,r)
                predrow=next(x for x in predicted if int(x['M'])==M and x['template']==tag and int(x['Ny'])==ny)
                pred=complex(float(predrow['prediction_re']),float(predrow['prediction_im']))
                As=A/scale[:,None]*scale[None,:];rs=r/scale
                out.append(dict(M=M,template=tag,Ny=ny,ell=ny//2-1,delta=delta,q=protocol['q0'],lambda_re=val.real,lambda_im=val.imag,
                     sensitivity_re=sens.real,sensitivity_im=sens.imag,prediction_re=pred.real,prediction_im=pred.imag,
                     relative_error_complex=abs(pred-sens)/abs(sens),relative_error_growth=abs(pred.real-sens.real)/abs(sens.real),
                     condition=cond,gap=gap,right_residual=np.linalg.norm(As@rs-val*rs)/(np.linalg.norm(As)*np.linalg.norm(rs))))
                lastdelta=delta
            # reverse continuation on the same points, independently checking
            # that a nearest-eigenvalue tracker did not switch branches.
            for entry in [x for x in audit if x['M']==M and x['template']==tag][::-1]:
                val,_,_,_,_=modal(symbol(co,entry['delta'],protocol['dy'],protocol['q0'],tag=='wide'),prev,scale)
                entry['reverse_difference']=abs(val-complex(entry['lambda_re'],entry['lambda_im']));prev=val
    rows('double_validation.csv',out);rows('branch_tracking.csv',audit)
    print(json.dumps(out,indent=2),flush=True)

def consistency():
    p=json.loads((DATA/'protocol.json').read_text());out=[]
    for M in p['Mach']:
        U,left,scale,co=load(M);ny=32;dy=p['dy'];q=p['q0'];dx=1/len(U)
        rng=np.random.default_rng(20261106+M)
        vec=(rng.normal(size=U.shape)+1j*rng.normal(size=U.shape))*scale.reshape(-1,4)
        vec/=max(np.max(abs(vec/scale.reshape(-1,4))),1)
        phase=np.exp(2j*np.pi*15*np.arange(ny)/ny)
        V=np.repeat(U[:,None,:],ny,axis=1);pert=(vec[:,None,:]*phase[None,:,None]).real
        for tag,w in p['templates'].items():
            A=symbol(co,np.pi/16,dy,q,tag=='wide');Av=(A@vec.ravel()).reshape(-1,4)
            expected=(Av[:,None,:]*phase[None,:,None]).real
            for h in (1e-4,1e-5,1e-6,1e-7):
                fd=(residual_2d(V+h*pert,left,dx,dy,q,w)-residual_2d(V-h*pert,left,dx,dy,q,w))/(2*h)
                err=np.linalg.norm((fd-expected)/scale.reshape(-1,1,4))/np.linalg.norm(expected/scale.reshape(-1,1,4))
                out.append(dict(M=M,template=tag,h=h,relative_error=err,
                 common_base_difference=np.max(abs(residual_2d(V,left,dx,dy,q,w)-residual_2d(V,left,dx,dy,0,w)))))
        # Nonuniform face weights are not needed here: that existing claim is
        # already covered in the uploaded admissible-family experiment.
    rows('residual_consistency.csv',out);print(out,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('predict','validate','consistency'));args=a.parse_args()
    globals()[args.stage]()
