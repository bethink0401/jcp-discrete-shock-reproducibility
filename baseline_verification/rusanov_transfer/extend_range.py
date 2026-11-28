"""Transparent range refinement after the initial 12 prescribed samples."""
from pathlib import Path
import json,shutil
import experiment
root=Path(__file__).resolve().parent;d=root/'data'
for name in ('protocol.json','frozen_predictions.csv','endpoint_conditions.csv','double_validation.csv','branch_tracking.csv'):
    dst=d/('initial_'+name)
    if not dst.exists():shutil.copyfile(d/name,dst)
p=json.loads((d/'protocol.json').read_text());p['Ny']=[32,64,128,256,512]
p['range_extension']={'reason':'Initial coarse modes show a limited endpoint-asymptotic range, particularly for the small real coefficient at M=10. Add Ny=256,512 with unchanged physical spacing, flux, base, channel, q and endpoint coefficient. Retain all original points, including the nearest-neighbor M=10 sign discrepancy at Ny=32.', 'coefficients_refitted':False}
(d/'protocol.json').write_text(json.dumps(p,indent=2))
import csv,numpy as np
pred=list(csv.DictReader((d/'frozen_predictions.csv').open()));ep=list(csv.DictReader((d/'endpoint_conditions.csv').open()))
for M in p['Mach']:
    e=next(x for x in ep if int(x['M'])==M);chi=complex(float(e['chi2_re']),float(e['chi2_im']))
    for tag,power in p['predicted_powers'].items():
        for ny in (256,512):
            delta=2*np.pi/ny;val=delta**power*chi/(16 if tag=='wide' else 1)
            pred.append(dict(M=M,template=tag,Ny=ny,ell=ny//2-1,delta=delta,q=p['q0'],power=power,prediction_re=val.real,prediction_im=val.imag))
experiment.rows('frozen_predictions.csv',pred)
experiment.validate()
