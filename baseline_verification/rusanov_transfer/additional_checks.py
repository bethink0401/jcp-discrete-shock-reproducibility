"""Finite-parameter integral and independent parameter-difference checks."""
from precision_audit import *
mp.mp.dps=50
protocol=json.loads((DATA/'protocol.json').read_text())
protocol['finite_shift_range_note']='Evaluate the predeclared q=0 to 0.01 wide-template integral at original Ny=32 and the added near-endpoint Ny=512; no finite-shift fitting.'
(DATA/'protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[];diffrows=[];checks=[]
local=list(csv.DictReader((DATA/'precision_50.csv').open()))
for M in (6,10):
    U,left,scale,cd,cm,assembly=audit_setup(M)
    lam0,l0,r0,chi0,res0=endpoint_mp(cd,cm,scale,mp.mpf('.001'))
    def integrate(order):
        nodes,weights=np.polynomial.legendre.leggauss(order)
        return sum(mp.mpf('.005')*mp.mpf(float(w))*coefficient(cm,mp.mpf('.005')*(mp.mpf(float(t))+1),lam0,l0,r0)/16 for t,w in zip(nodes,weights))
    I4=integrate(4);I8=integrate(8)
    for ny in (32,512):
        delta=2*mp.pi/ny;match=next(x for x in local if int(x['M'])==M and x['template']=='wide' and int(x['Ny'])==ny)
        target=complex(float(match['lambda_re']),float(match['lambda_im']))
        vals=[]
        for q in (mp.mpf(0),mp.mpf('.01')):
            vd,ld,rd,_,_=modal(symbol(cd,float(delta),1/32,float(q),True),target,scale)
            _,rs=seeds(ld,rd);lam,rr,res,it=inverse(assemble(cm,delta,q,True),rs,mp.mpc(complex(vd)))
            vals.append(lam)
        actual=vals[1]-vals[0];pred=delta**6*I8
        rows.append(dict(M=M,Ny=ny,q_from=0,q_to=.01,actual_re=str(actual.real),actual_im=str(actual.imag),predicted_re=str(pred.real),predicted_im=str(pred.imag),relative_error_complex=str(abs(pred-actual)/abs(actual)),relative_error_growth=str(abs(pred.real-actual.real)/abs(actual.real)),quadrature_relative_difference=str(abs(I8-I4)/abs(I8))))
        print('INTEGRAL',M,ny,'shift',mp.nstr(actual,10),'errors',mp.nstr(abs(pred-actual)/abs(actual),7),mp.nstr(abs(pred.real-actual.real)/abs(actual.real),7),flush=True)
    # Weakest prescribed wide mode: independently differentiate finite-q
    # eigenvalues at two h, keeping the same branch and high precision.
    ny=512;delta=2*mp.pi/ny;q=mp.mpf('.001')
    match=next(x for x in local if int(x['M'])==M and x['template']=='wide' and int(x['Ny'])==ny)
    direct=mp.mpc(match['sensitivity_re'],match['sensitivity_im'])
    vd,ld,rd,_,_=modal(symbol(cd,float(delta),1/32,float(q),True),complex(float(match['lambda_re']),float(match['lambda_im'])),scale)
    _,rs=seeds(ld,rd)
    for hs in ('.0001','.00005'):
        h=mp.mpf(hs);vp,_,_,_=inverse(assemble(cm,delta,q+h,True),rs,mp.mpc(complex(vd)))
        vm,_,_,_=inverse(assemble(cm,delta,q-h,True),rs,mp.mpc(complex(vd)))
        fd=(vp-vm)/(2*h)
        diffrows.append(dict(M=M,Ny=ny,h=hs,fd_re=str(fd.real),fd_im=str(fd.imag),relative_difference_complex=str(abs(fd-direct)/abs(direct)),relative_difference_growth=str(abs(fd.real-direct.real)/abs(direct.real))))
        print('PARAMETER_DIFF',M,hs,mp.nstr(abs(fd-direct)/abs(direct),7),mp.nstr(abs(fd.real-direct.real)/abs(direct.real),7),flush=True)
    for q in np.linspace(0,.01,9):
        ep=endpoint(cd,1/32,q,scale)
        checks.append(dict(M=M,q=q,chi2_real=ep['chi2'].real,chi2_imag=ep['chi2'].imag,shear_gap=ep['shear_gap'],scaled_resolvent_norm=ep['resolvent_norm']))
writecsv('finite_parameter_validation.csv',rows);writecsv('parameter_difference.csv',diffrows);writecsv('parameter_interval_checks.csv',checks)
