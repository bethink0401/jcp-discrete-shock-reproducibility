from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
import numpy as np
import os
from matplotlib.font_manager import findfont
def cjk_font():
    if os.environ.get('JCP_CJK_FONT'): return os.environ['JCP_CJK_FONT']
    for candidate in ['/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if Path(candidate).is_file(): return candidate
    for family in ['Noto Serif CJK SC','Noto Serif CJK JP','Source Han Serif SC','SimSun','Microsoft YaHei']:
        try: return findfont(family, fallback_to_default=False)
        except ValueError: pass
    raise RuntimeError('Install Noto CJK fonts or set JCP_CJK_FONT to a CJK font file.')
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'paper/section5/figures';OUT.mkdir(parents=True,exist_ok=True)
fp=FontProperties(fname=cjk_font())
plt.rcParams.update({'font.family':fp.get_name(),'font.size':10,'mathtext.fontset':'stix','axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'axes.labelsize':11})
d=pd.read_csv(ROOT/'paper/section5/paired_stencils.csv')
fig,ax=plt.subplots(1,2,figsize=(7,3.15),layout='constrained')
for M,col in [(6,'#27628A'),(10,'#AC4A2A')]:
    for st,ls,mk,lab in [('wide','-','o','宽模板'),('nearest','--','s','最近邻')]:
        z=d[(d.M==M)&(d.stencil==st)].sort_values('divisor',ascending=False)
        x=np.pi/z.divisor
        ax[0].loglog(x,np.hypot(z.actual_re,z.actual_im),color=col,ls=ls,marker=mk,ms=4,label=f'$M={M}$ {lab}')
        ax[1].loglog(x,z.relative_error*100,color=col,ls=ls,marker=mk,ms=4)
for a in ax:
    a.set_xticks(np.pi/np.array([256,64,16]),[r'$\pi/256$',r'$\pi/64$',r'$\pi/16$'])
    a.set_xlabel(r'端点距离 $\delta$');a.grid(True,which='major',alpha=.2)
ax[0].set_ylabel(r'直接响应 $|\Delta\lambda|$');ax[0].set_title('(a) 两种模板的响应量级',loc='left',fontsize=11)
ax[1].set_ylabel('预测相对误差 (%)');ax[1].set_title('(b) 首项预测的相对误差',loc='left',fontsize=11)
ax[0].legend(fontsize=8.5,loc='lower right',frameon=False)
fig.savefig(OUT/'stencil_orders.png');plt.close(fig)
r=pd.read_csv(ROOT/'output/shock_robustness/data/responses.csv');r=r[r.divisor==64]
cases=['reference','shift_left','shift_right','normal_N96','normal_N160','inlet_far','outlet_far','normal_D09','normal_D11']
labels=['基准','左移','右移',r'$N_x=96$',r'$N_x=160$','上游外移','下游外移',r'$\alpha_x=0.9$',r'$\alpha_x=1.1$']
fig,ax=plt.subplots(1,2,figsize=(7,3.45),layout='constrained',sharex=True)
for a,M in zip(ax,[6,10]):
    z=r[r.M==M].groupby('case')[['relative_error','frozen_reference_relative_error']].max().reindex(cases)
    new=z.relative_error.to_numpy()*100;old=z.frozen_reference_relative_error.to_numpy()*100;y=np.arange(9)
    a.hlines(y,np.minimum(new,old),np.maximum(new,old),color='#AAB0B8',lw=1)
    a.scatter(old,y,facecolor='white',edgecolor='#AC4A2A',marker='s',s=29,label='使用基准系数')
    a.scatter(new,y,color='#27628A',s=20,label='重算当前系数')
    a.set_yticks(y,labels);a.invert_yaxis();a.set_xlim(-.06,4.15);a.set_xlabel('增量预测最大相对误差 (%)')
    a.set_title(f'$M={M}$',loc='left');a.grid(True,axis='x',alpha=.2)
ax[1].legend(loc='lower right',fontsize=9,frameon=False)
fig.savefig(OUT/'recomputed_coefficients.png');plt.close(fig)
print('Two figures generated')
