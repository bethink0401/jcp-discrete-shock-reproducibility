import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;D=ROOT/'data'
def read(name):return list(csv.DictReader((D/name).open()))
p=read('endpoint_predictions.csv');v=read('full_candidate_validation.csv');s=read('selection_validation.csv');hp=read('high_precision.csv')
def lookup(rows,M,q,key):return float(next(r[key] for r in rows if int(r['M'])==M and float(r['q'])==q))
lines=[];records=[]
for x in s:
 M=int(x['M']);q=float(x['q_selected']);a=lookup(hp,M,q,'shift');pred=float(x['predicted_shift']);budget=float(x['budget'])
 qs=[float(r['q']) for r in p if int(r['M'])==M];nq=qs[qs.index(q)+1];nshift=lookup(hp,M,nq,'shift')
 rec=dict(M=M,budget=budget,q=q,prediction=pred,actual50=a,error_percent=100*abs(pred/a-1),next_q=nq,next_actual50=nshift,feasible=a<=budget,next_infeasible=nshift>budget)
 records.append(rec)
 lines.append(f"| {M} | {budget:.2e} | {q:.3f} | {pred:.8e} | {a:.8e} | {rec['error_percent']:.4f}% | {nq:.3f} | {nshift:.8e} |")
with (D/'final_selection_checks.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
# Threshold analysis uses all existing candidate results, not chosen budgets only.
threshold=[]
for M in [6,10]:
 intervals=[]
 for r in p:
  if int(r['M'])!=M:continue
  q=float(r['q']);pred=float(r['predicted_shift']);a=lookup(v,M,q,'shift')
  intervals.append(dict(q=q,actual_threshold=a,predicted_threshold=pred))
 edges=sorted(set([0.,1e-6]+[t for x in intervals for t in [x['actual_threshold'],x['predicted_threshold']] if 0<t<1e-6]))
 match=unsafe=0.
 for lo,hi in zip(edges[:-1],edges[1:]):
  b=(lo+hi)/2;qp=max(x['q'] for x in intervals if x['predicted_threshold']<=b);qa=max(x['q'] for x in intervals if x['actual_threshold']<=b)
  if qp==qa:match+=hi-lo
  if qp>qa:unsafe+=hi-lo
 threshold.append(dict(M=M,budget_interval=[0,1e-6],agreement_fraction=match/1e-6,unsafe_fraction=unsafe/1e-6,thresholds=intervals))
(D/'budget_threshold_analysis.json').write_text(json.dumps(threshold,indent=2))
fig,axs=plt.subplots(1,2,figsize=(9,3.7),constrained_layout=True)
for ax,M in zip(axs,[6,10]):
 rr=[r for r in p if int(r['M'])==M];qs=[float(r['q']) for r in rr]
 ax.plot(qs,[1e6*float(r['predicted_shift']) for r in rr],'--',color='#bd562b',label='Endpoint sixth-order prediction')
 ax.plot(qs,[1e6*lookup(v,M,q,'shift') for q in qs],'o-',ms=3,color='#17678c',label='Full wide-stencil spectrum')
 for r in records:
  if r['M']!=M:continue
  ax.axhline(r['budget']*1e6,color='gray',lw=.7,alpha=.5)
  ax.plot(r['q'],1e6*r['actual50'],'s',ms=7,mfc='none',mec='black')
 ax.set(xlabel='Original-channel weight q',ylabel=r'Growth-rate increment ($10^{-6}$)',title=f'M = {M}, Ny = 32, ell = 15')
 ax.grid(alpha=.15)
axs[0].legend(fontsize=7,loc='upper left')
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'sixth_order_selection.{ext}',dpi=220)
table='\n'.join(lines)
text=f'''# 六次端点系数直接指导原通道离散选参：结果与边界

## 结论
完成一项保留原宽模板渐近结构的选参验证。两种 Mach 数、三档增长率增量预算的六次决策，均由端点系数单独生成；随后完整候选集谱扫描得到相同的最大可行 q。50 位精度复核确认，所选值满足预算，而其下一档候选值超出预算。

这支持“六次端点系数能够指导原通道的离散参数选择”，不支持“六次端点系数指导新增横向通道稳定化”。原通道响应为正，目标模态仍不稳定。

## 问题与方法
固定原重建研究通量、原宽模板权重 (1/2,1/4)、Nx=128、Ny=32、dx=1/128、dy=1/32、整数模态 ell=15，即 delta=pi/16。候选 Q={{0,0.025,...,0.375,0.396}}。在这些 q 中最大化原通道耗散权重，同时限制该目标模态相对 q=0 的增长率增量不超过 epsilon。增强 q 表示增强指定耗散项，不表示已证明剪切模态衰减率改善、误差降低或全局稳定。

预测为 P(q)=delta^6 integral_0^q Re chi6(s) ds，chi6 来自端点算子的显式 Schur 系数，不拟合有限波数或有限参数谱位移。使用8点 Gauss积分并以4点交叉检查。选择 q_hat=max{{q in Q:P(q)<=epsilon}}，无事后安全系数或重拟合。三档 epsilon=2.5e-7、5e-7、1e-6 是示范性设计容差，不是物理阈值。

已知该原通道的既往 q=0.396 结果，本实验不是历史盲试或外部预注册。代码先保存协议与端点预测、选参结果，之后独立运行有限波数验证。预算和规则在本次验证前固定。

## 数值结果
相对误差以实际位移为分母。实际位移用独立标量通量导数、50位运算在同一已保存 binary64 基态上计算，不宣称高精度重求基态或区间认证。

| M | 预算 | 选中 q | 六次积分预测 | 实际位移（50位复核） | 相对误差 | 下一档 q | 下一档实际位移 |
|---|---|---|---|---|---|---|---|
{table}

完整34组候选结果全部保留，未仅报告六个选中参数。各 Mach 数的全部候选增长率增量随 q 增加，所选参数与穷举最大可行参数相同；50位复核覆盖两组基线、六个所选值及六个下一档值，共14个特征值。

## 决策边界
不能把六次一致推广为所有预算下一致。利用完整候选谱结果，比较预算区间 [0,1e-6] 内两种规则的分段常值选择；按预算区间长度计算，M6一致比例为 {threshold[0]['agreement_fraction']:.4%}，M10为 {threshold[1]['agreement_fraction']:.4%}。这不是概率或统计置信度。其余预算区间主要位于实际阈值与预测阈值之间，预测会保守地选取较小 q。本次候选集未出现预测选择违反实际预算的区间，但渐近余项没有严格上下界，因此不能将其称为数学上保证保守的算法。

此结果的实际收益限于以端点问题提出候选参数，减少设计阶段对有限波数谱扫描的依赖。未实施计时基准，不报告加速倍数；本次完整扫描用于事后验证。未新增时间演化，已有宽模板时间域证据不能说成这些新选中参数都已逐项完成时间验证。目标增长率为正，预算量级很小，应将其定位为直接计算用途的概念验证，而非工业尺度稳定化或鲁棒优化方案。

## 稿件安排
建议在第5章末尾新增短节“Endpoint-guided discrete parameter selection”，主文用六行表，双面板图可放补充材料。第6章仍保持支撑诊断与新通道基线灵敏度的独立逻辑。两种用途不要合并成同一系数推导。
'''
(ROOT/'RESULTS_CN.md').write_text(text)
print(table)
print(json.dumps([{k:v for k,v in r.items() if k!='thresholds'} for r in threshold],indent=2))
