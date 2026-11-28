from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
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
OUT=ROOT/'paper/section6/figures';OUT.mkdir(exist_ok=True)
font=FontProperties(fname=cjk_font())
plt.rcParams.update({'font.family':font.get_name(),'font.size':10.5,'mathtext.fontset':'stix','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10.5,'legend.fontsize':10,'savefig.dpi':300})
colors=['#27628A','#AC4A2A','#57734A']
d=pd.read_csv(ROOT/'output/sixth_order_value/data/crossover_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7,3.3),sharey=True)
for ax,M in zip(axs,[6,10]):
    s=d[d.M==M].sort_values('k')
    x=np.arange(5)
    for idx,(m,label) in enumerate([('closed','端点免求积'),('direct','直接逆迭代')]):
        y=s[m+'_median_ms'].to_numpy();lo=s[m+'_q25_ms'].to_numpy();hi=s[m+'_q75_ms'].to_numpy()
        ax.errorbar(x+(-.045 if idx==0 else .045),y,yerr=[y-lo,hi-y],fmt='o-' if idx==0 else 's--',color=colors[idx],lw=1.35,markersize=4,capsize=3,label=label)
    ax.set_title(f'({"a" if M==6 else "b"})  $M={M}$',fontsize=11.5)
    ax.set_xticks(x, s.k);ax.set_xlabel('非零参数查询数');ax.set_ylim(17,49)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].set_ylabel('冷启动总时间（ms）')
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.53,1.02))
fig.subplots_adjust(left=.09,right=.985,bottom=.19,top=.83,wspace=.18)
fig.savefig(OUT/'query_cost.png',facecolor='white');plt.close(fig)
d=pd.read_csv(ROOT/'output/sixth_order_value/data/accuracy_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7,3.45),sharey=True)
for ax,M in zip(axs,[6,10]):
    for idx,(m,label) in enumerate([('closed',r'完整有限参数 $P_K$'),('endpoint_linear',r'端点初始灵敏度 $P_{\rm EP}$'),('finite_delta_linear',r'有限波数初始灵敏度 $P_{\rm FD}$')]):
        s=d[(d.M==M)&(d.method==m)].sort_values('delta',ascending=False)
        ax.plot(np.arange(3),100*s.max_relative_error,marker=['o','s','^'][idx],linestyle=['-','--',':'][idx],color=colors[idx],lw=1.35,markersize=4,label=label)
    ax.set_yscale('log');ax.set_ylim(.04,10)
    ax.set_yticks([.05,.1,.5,1,5,10],['0.05','0.1','0.5','1','5','10'])
    ax.set_xticks(np.arange(3),[r'$\pi/16$',r'$\pi/32$',r'$\pi/64$'])
    ax.set_xlabel(r'端点距离 $\delta$');ax.set_title(f'({"a" if M==6 else "b"})  $M={M}$',fontsize=11.5)
    ax.grid(axis='y',which='major',alpha=.2);ax.set_axisbelow(True)
axs[0].set_ylabel('最大增长率增量相对误差（%）')
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=1,frameon=False,loc='upper center',bbox_to_anchor=(.55,1.0),labelspacing=.3)
fig.subplots_adjust(left=.11,right=.985,bottom=.18,top=.71,wspace=.18)
fig.savefig(OUT/'parameter_error.png',facecolor='white');plt.close(fig)
print(OUT)
