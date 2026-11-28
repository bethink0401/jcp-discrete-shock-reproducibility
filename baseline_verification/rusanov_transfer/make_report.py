"""Create figures, transparent summaries, manuscript inserts, and a Chinese PDF."""
import os
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parent/'tmp_mpl')
from pathlib import Path
import csv,json,math,platform,hashlib,textwrap,sys
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4,landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph,Table,TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data';FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((DATA/name).open()))
data=read('precision_50.csv');coefs=read('endpoint_precision_50.csv');double=read('double_validation.csv');p80=read('precision_80.csv')
base=json.loads((DATA/'base_checks.json').read_text());tracking=read('branch_tracking.csv');consistency=read('residual_consistency.csv');finite=read('finite_parameter_validation.csv');fd=read('parameter_difference.csv')
def sub(M,tag):return sorted([r for r in data if int(r['M'])==M and r['template']==tag],key=lambda r:int(r['Ny']))
summary=[]
for M in (6,10):
 for tag,p in [('nearest',2),('wide',6)]:
  a,b=sub(M,tag)[-2:]
  summary.append(dict(M=M,template=tag,Ny=512,predicted_power=p,
   observed_growth_order=math.log(abs(float(a['sensitivity_re'])/float(b['sensitivity_re'])),2),
   observed_growth_error_order=math.log(float(a['relative_error_growth'])/float(b['relative_error_growth']),2),
   growth_sensitivity=float(b['sensitivity_re']),complex_error_percent=100*float(b['relative_error_complex']),growth_error_percent=100*float(b['relative_error_growth'])))
sys.path.insert(0,str(ROOT/'vendor'));import mpmath as mp
mp.mp.dps=90;agree=[]
for b in p80:
 a=next(r for r in data if r['M']==b['M'] and r['template']==b['template'] and r['Ny']==b['Ny'])
 x=mp.mpc(a['sensitivity_re'],a['sensitivity_im']);y=mp.mpc(b['sensitivity_re'],b['sensitivity_im'])
 agree.append(dict(M=int(b['M']),template=b['template'],Ny=512,relative_complex_difference=str(abs(x-y)/abs(y)),relative_growth_difference=str(abs(x.real-y.real)/abs(y.real))))
metrics=dict(finest_samples=summary,precision_agreement=agree,
 branch_min_gap=min(float(x['gap']) for x in tracking),branch_min_overlap=min(float(x['overlap']) for x in tracking),
 branch_max_reverse_difference=max(float(x['reverse_difference']) for x in tracking),
 residual_directional_error_at_1e_7=max(float(x['relative_error']) for x in consistency if float(x['h'])==1e-7),
 maximum_common_base_difference=max(float(x['common_base_difference']) for x in consistency),
 max_eigen_residual_50=max(float(x[k]) for x in data for k in ('right_residual','left_residual')),
 parameter_difference_max_complex_at_smallest_h=max(float(x['relative_difference_complex']) for x in fd if x['h']=='.00005'),
 parameter_difference_max_growth_at_smallest_h=max(float(x['relative_difference_growth']) for x in fd if x['h']=='.00005'),
 initial_samples=12,final_samples=20,
 environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,mpmath=mp.__version__))
(DATA/'summary.json').write_text(json.dumps(metrics,indent=2))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':11,'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(12.7,6.8),layout='constrained')
palette={6:'#146c94',10:'#c76a22'}
for row,(tag,p) in enumerate([('nearest',2),('wide',6)]):
 for M in (6,10):
  d=sub(M,tag);xx=np.array([float(x['delta']) for x in d]);ss=np.array([complex(float(x['sensitivity_re']),float(x['sensitivity_im'])) for x in d]);pr=np.array([complex(float(x['prediction_re']),float(x['prediction_im'])) for x in d]);mark='o' if M==6 else 's'
  axs[row,0].loglog(xx,abs(ss),mark,color=palette[M],label=f'M={M}, direct (50 digits)',ms=4)
  axs[row,0].loglog(xx,abs(pr),'--',color=palette[M],label=f'M={M}, endpoint prediction',lw=1.3)
  axs[row,1].loglog(xx,[100*float(x['relative_error_complex']) for x in d],'-'+mark,color=palette[M],label=f'M={M}',ms=4,lw=1)
  axs[row,2].loglog(xx,[100*float(x['relative_error_growth']) for x in d],'-'+mark,color=palette[M],label=f'M={M}',ms=4,lw=1)
 axs[row,0].set_title('Nearest-neighbor: quadratic response' if row==0 else 'Wide-center: sixth-power response')
 axs[row,1].set_title('Complex sensitivity error')
 axs[row,2].set_title('Growth-rate sensitivity error')
 axs[row,0].set_ylabel(r'$|\partial_q\lambda|$')
 axs[row,1].set_ylabel('Relative error (%)');axs[row,2].set_ylabel('Relative error (%)')
 for j in (1,2):
  x=np.array([2*np.pi/512,2*np.pi/128]);anchor=float(sub(6,tag)[-1]['relative_error_complex' if j==1 else 'relative_error_growth'])*100*.5
  axs[row,j].loglog(x,anchor*(x/x[0])**2,':',color='#68737d',lw=1,label=r'$\delta^2$ reference')
 for ax in axs[row]:
  ax.grid(which='major',alpha=.22);ax.set_xlabel(r'Nyquist offset $\delta=2\pi/N_y$');ax.legend(frameon=False,loc='best')
axs[0,2].annotate('M=10: wrong sign\nat the coarsest mode',xy=(np.pi/16,156.1873),xytext=(.40,.96),textcoords='axes fraction',va='top',arrowprops={'arrowstyle':'->','color':'#ad3030','lw':.8},color='#ad3030',fontsize=8,bbox={'facecolor':'white','alpha':.9,'edgecolor':'none','pad':1.5})
fig.suptitle('Endpoint prediction transferred to an independent Rusanov baseline',fontsize=15)
fig.savefig(FIG/'endpoint_transfer.png',dpi=200);fig.savefig(FIG/'endpoint_transfer.pdf');fig.savefig(FIG/'endpoint_transfer.svg');plt.close(fig)

table='| M | 模板 | 观测增长率响应阶数 | 复灵敏度误差 | 增长率灵敏度误差 |\n|---|---|---:|---:|---:|\n'
for x in summary:table+=f"| {x['M']} | {'最近邻' if x['template']=='nearest' else '宽模板'} | {x['observed_growth_order']:.5f} | {x['complex_error_percent']:.6f}% | {x['growth_error_percent']:.6f}% |\n"
results=f'''# 独立 Rusanov 端点预测迁移验证

## 结论

新独立实现支持同一端点预测方法在标准 Rusanov 基线上给出二次响应，并在仅改动横向中心模板的 Rusanov 基础离散上给出六次响应。此结果直接补强“端点系数只在原构造通量上成立”的证据缺口。六次仍由指定模板的三次耦合零点产生；本实验不宣称所有标准格式均具有六次响应，也不宣称整体稳定化或通过 JCP 审稿。

原第6章独立程序和基态未随本轮上传，故本次从标准物理通量和局部最大波速定义重新实现并求解基态，没有复用主研究通量的通量、Jacobians、基态或谱装配源码。附带 mpmath 依赖来自用户上传包；高精度解析线性化和求解代码为本次独立实现。

## 冻结设置与范围加密

M=6、10；Nx=64，dx=1/64；dy=1/32；固定入流、复制出流和横向周期边界；q=0.001 只作用于原稿式(6.3)的法向附加剪切通道。最近邻权重(1)，宽中心权重(1/2,1/4)，横向 Rusanov 耗散均为最近邻。目标是端点压缩块最右特征值，共轭对取正虚部，再连续跟踪同一分支。

初始协议包含 Ny=32、64、128 共12点。初始结果显示最近邻渐近范围较窄，且 M=10 的实部投影较小，因此补充 Ny=256、512，共20点。通量、基态、参数、目标定义和端点系数没有重调。全部初始结果以及原始协议保留在 data/initial_* 中。随着 Ny 增大，横向周期长度增加，dy 不变；这不是固定物理域的网格收敛研究。该实验不是外部预注册，也未否认已有论文结果对实验设计的影响。

## 定量结果

下表误差取 Ny=512；响应阶数由 Ny=256、512 两点计算，仅作解析预测的验证，不用于拟合系数。

{table}

细端两档的增长率误差观测阶分别为 {', '.join(f"{x['observed_growth_error_order']:.4f}" for x in summary)}，与相对误差逐渐呈二次衰减相符。端点非退化系数、全部20点以及复部/实部误差均保存在 CSV，不只报告最有利点。

## 必须保留的失准与限制

M=10、最近邻、Ny=32 的直接增长率灵敏度约为 -0.0259348924，端点二次预测约为 +0.0145721252，符号错误。M=10、宽模板、Ny=32 的增长率相对误差约52.71%，但复灵敏度相对误差约1.382%。这体现渐近范围限制和实部投影抵消。不得删除这些点、换目标分支或将其描述为统一精度预测。

M=10 的 |Re chi2|/|chi2| 约1.09%，而 M=6 约27.7%；因此复特征值响应准确不能替代增长率响应准确。宽模板 Ny=512 的增长率灵敏度分别约1.3599e-12、8.1038e-14；这些是保存基态上的高精度谱响应，不是时间推进分辨到的变化。

## 独立可靠性检查

- 新基态归一化通量残差：M6 为 {base[0]['normalized_flux_residual']:.5e}，M10 为 {base[1]['normalized_flux_residual']:.5e}；它们仍是 binary64 数值基态。
- q 的压缩变量行、列作用均为零；端点跨块耦合为零；共同基态残差差值为零。
- 解析高精度法向 Jacobian 与完整通量复步导数的缩放相对差小于1.5e-16，通道导数相对差小于2.0e-16。
- 完整二维非线性残差方向差分在 h=1e-7 时的最大相对误差为 {metrics['residual_directional_error_at_1e_7']:.4e}。局部最大波速的非光滑性使所测方向差分主要呈一阶下降，未将其误写为必然二阶。
- 全部20点使用50位运算从独立解析通量导数计算。四个最细点另以80位复核；最差实部相对差约4.44e-33。
- 参数中心差分在 h=5e-5 时，最弱宽模板两点的最大复相对差为 {metrics['parameter_difference_max_complex_at_smallest_h']:.4e}，实部相对差为 {metrics['parameter_difference_max_growth_at_smallest_h']:.4e}；减半 h 后差异约缩小四倍。
- 双精度连续分支检查的最小谱间距 {metrics['branch_min_gap']:.6f}；正反跟踪最大差 {metrics['branch_max_reverse_difference']:.4e}。不把这些有限浮点检查当作全参数区间的严格认证。

## 有限参数积分附加检验

保留 q:0→0.01、宽模板，使用端点系数的8点 Gauss 积分，4点积分交叉核对。Ny=512 时，M6、M10 的增长率位移预测误差分别约0.02467%、0.77333%；Ny=32 时则约5.969%、66.619%。M10 的细端实际实部位移仅约4.5877e-16，来自50位谱差值；不能将其描述为已证实的实际工程收益。完整数据见 finite_parameter_validation.csv。

## 对论文的意义

支持：方法可跨越原通量的特殊配置系数，在另一常用基线上预测响应阶数、复系数和增长率分量，并识别渐近范围与投影抵消。

不支持：所有常用通量均为六次响应；宽模板就是未经修改的标准 Rusanov；任意参数/波数下均准确；新通道整体稳定化；一般扰动的长期非线性衰减；已经获得严格余项界或经过认证的稳定性。

建议新增一个短节、一张六面板图和一张条件/误差表，完整点表、范围扩展说明及精度检查放补充材料。无需为本项补强再扩展新的求解器或长时间二维测试。
'''
(ROOT/'RESULTS_CN.md').write_text(results)

conditions=r'''# 端点迁移结论的条件对应

| 条件 | 本次核查 | 对结论的作用 |
|---|---|---|
| 非线性附加通量在平面基态逐面为零 | t_s^T[W]=0；数值共同残差差为零 | 允许不同 q 比较同一基态 |
| 参数导数只进入剪切补空间 | 完整法向附加项导数只有横向动量行、列非零；不启用 q_y | 使第4章单项端点系数适用 |
| 压缩与剪切的横向耦合来自中心物理通量 | 同态 dG/dU 为压缩—剪切跨块结构；LLF横向耗散为 aI | 耦合阶数由 g(theta) 决定 |
| 最近邻与宽模板端点对角块相同 | 法向算子及最近邻横向耗散保持一致；中心 g(pi)=0 | 两者使用同一端点 C、S、B |
| 最近邻 g(pi-delta)=delta+O(delta^3) | g=sin(theta) | 候选二次响应 |
| 宽模板 g(pi-delta)=delta^3/4+O(delta^5) | g=sin(theta)(1+cos(theta))/2 | 候选六次响应，chi6=chi2/16 |
| 简单端点特征值及补空间分离 | endpoint_conditions.csv；q∈[0,0.01]九点检查 | 允许 Schur 预解算子与单分支展开 |
| 相似反射对称 | J=diag(I_c,-I_s)，对角块偶、跨块奇，J A(delta) J=A(-delta) | 对该简单延续分支支持二次相对误差 |
| 复系数非零与实部非零分开 | 独立50位端点系数；M10实部投影明显较小 | 不把频率响应误当成同精度增长率响应 |
| 同一分支和真实离散实现 | 正反向连续跟踪；完整非线性残差方向差分 | 避免分支切换和仅改 Fourier 符号的伪验证 |

上述结构性步骤不使用主研究通量的0.55、3.96、0.2等特定数值。端点具体特征值、系数、谱分离和渐近有效范围依赖当前基线，必须重算。

本表是现有一般命题的条件溯源与外部实例化，不作为新增一般定理。有限样本检查不替代一致谱分离和余项条件的理论假设。

附加法向通量的独立导数核查：在 v_L=v_R=0 时，

\[
d\{t_s^T[W]\}=\frac12\left(\frac{\rho_L}{p_L}+\frac{\rho_R}{p_R}\right)(dv_R-dv_L).
\]

前置波速、平均压力和 t_s 的变化要从完整乘积处理；其中 t_s 的变化已包含在上式。最终通道导数仅有剪切行列非零，但不能通过预先冻结全部状态依赖项来假定这一结论。

标准 Rusanov 与宽中心版本的非线性横向残差均保持成对守恒。宽中心项使用对称二点物理中心通量，耗散项仍使用最近邻 Rusanov 跳跃。因此，宽模板的结论有完整非线性离散实现，不只是对既有矩阵做三角函数替换。
'''
(ROOT/'CONDITIONS_CN.md').write_text(conditions)

insert=r'''# 独立 Rusanov 基线上的端点响应预测

建议置于独立 Rusanov 的一般灵敏度验证之后、通道重设计之前。最终节号和图表号随主文调整。

为检验端点预测是否依赖主研究通量的特殊配置，本节在标准 Rusanov 基线上进一步验证近端点响应的阶数与首项系数。该实验从物理通量、局部最大波速、边界装配和稳态求解独立实现；不复用主研究通量的基态或 Jacobian。法向与横向网格间距分别为1/64和1/32，取 M=6、10，使用固定入流、复制出流和横向周期边界。法向附加剪切通道采用式(6.3)，其权重固定在 q=0.001；本节不同时激活横向全变量耗散增强。

在平面基态上，该法向通道逐面为零，其完整一阶作用仅位于剪切变量块。因此，参数 q 只进入补空间 S，而端点压缩块保持不变，满足第4章端点公式的参数结构。目标取 Nyquist 压缩块中实部最大的特征值，共轭对取正虚部，并从该端点连续跟踪同一分支。两个基线目标均处于衰减区；本节检验的是谱响应预测，未将其描述为不稳定分支的稳定化。

最近邻横向中心离散取 g_nn(theta)=sin(theta)。在保持相同法向算子和横向最近邻 Rusanov 耗散的条件下，另采用中心权重(1/2,1/4)，得到 g_w(theta)=sin(theta)(1+cos(theta))/2。后者称为基于 Rusanov 的宽中心离散，不等同于未经修改的标准 Rusanov。由于两个模板的端点对角块相同，且两侧耦合的首项各相差1/4，第4章预测

\[
\partial_q\lambda_{\rm nn}=\delta^2\chi_2+O(\delta^4),\qquad
\partial_q\lambda_{\rm w}=\delta^6\chi_6+O(\delta^8),\qquad
\chi_6=\chi_2/16.
\]

全部系数由端点特征对和补空间线性求解计算，不由有限波数谱数据拟合。独立50位计算给出的系数约为

\[
\chi_2^{M=6}=6.3689696699-22.0647860935i,\qquad
\chi_2^{M=10}=0.3779750339-34.5936946329i.
\]

两组系数的实部均非零，但 M=10 的实部相对于复系数模明显较小，因而有必要分别报告复灵敏度与增长率灵敏度误差。

数值验证采用周期网格允许的整数模态 ell=Ny/2-1。初始 Ny=32、64、128；观察到较远模态未充分进入增长率响应的渐近区后，增加 Ny=256、512，且保留全部初始结果。该扩展不改变通量、基态、通道参数、目标定义或预测系数。横向网格间距固定，Ny 的变化对应周期域长度变化，不作为固定物理区域的网格收敛验证。

在最靠近端点的 Ny=512 处，最近邻复灵敏度误差对 M=6、10 分别为0.24366%、0.13388%，增长率灵敏度误差分别为0.33611%、1.03819%。宽模板对应的复灵敏度误差分别为0.007307%、0.005434%，增长率灵敏度误差分别为0.024260%、0.433351%。由最后两档样本得到的增长率响应阶数，最近邻分别约1.9853、2.0418，宽模板分别约6.0010、6.0186，与解析预测一致。上述观测阶仅用于验证，不参与系数构造。

较远模态同时显示首项近似的边界。M=10 的最近邻 Ny=32 样本中，直接增长率灵敏度约为-0.0259349，而端点预测约为+0.0145721，发生符号误判；宽模板同一 Ny 下，增长率灵敏度误差约52.71%，虽然复灵敏度误差约为1.382%。这些结果表明，复响应的准确性不能替代实部响应的准确性，也不能将近端点展开直接推广到整个波数区间。

可靠性检查包括完整二维非线性残差与 Fourier 算子的方向差分核对、正反向分支跟踪、独立解析线性化以及多精度验证。全部20点采用50位运算，四个最细样本另以80位复核，增长率灵敏度的最大相对差小于4.5e-33。高精度计算保持已保存的 binary64 基态输入，不代表基态本身经过同等精度的重新求解。最弱宽模板响应另由参数中心差分交叉核对。

作为附加检查，对宽模板将端点系数从 q=0 积分至0.01。在 Ny=512 时，两个 Mach 数的增长率位移预测误差分别约0.02467%和0.77333%；较远 Ny=32 处误差明显增大。该检验支持系数的有限参数预测用途，但不将极小谱位移解释为已证实的工程性能收益。

这些结果说明，一般端点方法能够在独立标准通量基线上，随横向耦合结构变化给出不同响应阶数及其系数。六次响应仍属于所规定宽中心模板的结构结果，不被宣称为所有常用格式的普遍性质。

图注建议：独立 Rusanov 基线上的端点预测迁移。上排为最近邻中心离散，下排为宽中心离散；各排分别比较复灵敏度模、复灵敏度预测误差和增长率灵敏度预测误差。实测量由50位谱计算获得，预测由端点信息独立计算。保留全部 Ny=32、64、128、256、512 整数模态样本，并标出最近邻 M=10 最远样本的增长率符号误判。所有样本固定 dy=1/32，横向周期长度随 Ny 改变。
'''
(ROOT/'MANUSCRIPT_INSERT_CN.md').write_text(insert)

en='''# Endpoint-response transfer to an independent Rusanov baseline

To test whether the endpoint predictions depend on the particular coefficients of the primary research flux, we independently implement the standard local Lax-Friedrichs (Rusanov) flux and recompute its planar shock bases at M=6 and 10. The normal grid has 64 cells with dx=1/64; dy=1/32 is fixed. Fixed inflow, copy outflow and transverse periodicity are retained. Only the additional normal shear channel of Eq. (6.3) is varied, with the derivative evaluated at q=0.001. The transverse all-variable dissipation multiplier is not activated. The channel vanishes at the planar base and its complete linearization has shear-block support, so the parameter enters only the complementary block required by the endpoint theory.

We compare the nearest-neighbor central symbol with a wide central symbol using weights (1/2,1/4), while retaining the same normal operator and nearest-neighbor transverse Rusanov dissipation. The second discretization is explicitly a Rusanov-based wide-center variant, not the unmodified standard flux scheme. Both have identical endpoint diagonal blocks. Their leading cross-coupling coefficients differ by a factor of 1/4 on each side, yielding quadratic and sixth-power sensitivities with chi6=chi2/16. All coefficients are computed from endpoint data without fitting finite-wave-number spectra.

The tracked target is the rightmost endpoint compression eigenvalue, choosing the member with positive imaginary part when conjugate. The targets are stable at baseline; this experiment tests response prediction rather than stabilization. The 50-digit quadratic coefficients are approximately 6.3689696699-22.0647860935i at M=6 and 0.3779750339-34.5936946329i at M=10. The small real projection in the latter case motivates separate complex and growth-rate error measures.

The initial protocol uses the actual integer modes ell=Ny/2-1 for Ny=32,64,128. Since the coarse samples do not all lie within a sufficiently accurate growth-rate asymptotic range, Ny=256,512 are added without changing the flux, base, parameter, target or coefficient. All initial samples are retained. This changes the transverse period at fixed spacing and is not mesh convergence on a fixed physical domain.

At Ny=512, the complex-sensitivity errors of the nearest-neighbor prediction are 0.24366% and 0.13388%, and the growth-rate errors are 0.33611% and 1.03819%, for M=6 and 10 respectively. For the wide stencil, the corresponding complex errors are 0.007307% and 0.005434%, and the growth-rate errors are 0.024260% and 0.433351%. The growth-rate response orders over the two finest samples are 1.9853 and 2.0418 for the nearest-neighbor stencil, and 6.0010 and 6.0186 for the wide stencil. These observed orders validate, rather than define, the analytic coefficients.

The coarse samples delineate the limitations. At M=10, the nearest-neighbor Ny=32 growth-rate sensitivity is approximately -0.0259349, whereas the endpoint prediction is +0.0145721. The sign is therefore wrong outside the useful asymptotic range. For the wide stencil at the same Mach number and Ny, the growth-rate relative error is about 52.71%, despite a complex-sensitivity error of about 1.382%. These points are retained and demonstrate why complex nondegeneracy and real-part nondegeneracy must be distinguished.

All 20 finite-mode samples are computed using independent analytic flux derivatives and 50-digit arithmetic; the four finest samples are checked at 80 digits, with growth-rate sensitivity differences below 4.5e-33 relative. The saved binary64 bases are held fixed, so these precision checks do not certify equally accurate steady bases. Additional checks include full nonlinear-residual/Fourier-operator consistency, forward and reverse branch continuation, and parameter-centered differences for the weakest wide-stencil responses. Integrating the endpoint coefficient over q from 0 to 0.01 also predicts the Ny=512 growth-rate shifts with errors of approximately 0.02467% and 0.77333%. The extremely small spectral shifts are not claimed as demonstrated engineering gains.

The results support transfer of the endpoint method and its structure-dependent orders beyond the primary research flux. They do not establish a universal sixth-power law, full-spectrum stabilization, or long-time nonlinear stability.
'''
(ROOT/'MANUSCRIPT_INSERT_EN.md').write_text(en)

readme='''# Independent Rusanov endpoint transfer

Read RESULTS_CN.md first. MANUSCRIPT_INSERT_CN.md and MANUSCRIPT_INSERT_EN.md contain reviewable insertion drafts. CONDITIONS_CN.md maps assumptions to implementation. Figures are in figures/; raw data, initial protocol, extended protocol, all failures and precision audits are in data/.

## Scope and provenance

This is a newly implemented standard Rusanov baseline, not the missing historical Chapter 6 source. No primary research-flux source or saved base is used. The normal extra channel follows manuscript Eq. (6.3). The wide-center version changes the central stencil and must not be described as unmodified standard Rusanov. The supplied mpmath dependency is copied unchanged from the user's uploaded Sixth_Order_Endpoint_Selection archive.

## Reproduce

Python 3 with NumPy, SciPy, Matplotlib and ReportLab is required. mpmath is bundled under vendor/ for numerical reproducibility. Copy this directory before rerunning: scripts overwrite local data/ and figure outputs. The supplied files preserve the original initial and extended records.

```bash
OPENBLAS_NUM_THREADS=1 python solve_bases.py
OPENBLAS_NUM_THREADS=1 python experiment.py predict
OPENBLAS_NUM_THREADS=1 python experiment.py validate
OPENBLAS_NUM_THREADS=1 python experiment.py consistency
OPENBLAS_NUM_THREADS=1 python extend_range.py
OPENBLAS_NUM_THREADS=1 python precision_audit.py --dps 50
OPENBLAS_NUM_THREADS=1 python precision_audit.py --dps 80 --ny 512
OPENBLAS_NUM_THREADS=1 python additional_checks.py
python make_report.py
```

The original 12-point protocol is preserved. Ny=256,512 are documented range refinements after inspecting the original errors, not retuned coefficients. Existing manuscript results were known; no external preregistration or blind design is claimed. Hardware-dependent timings in endpoint_conditions.csv are incidental, not a speedup benchmark.

The double-precision full-flux complex-step implementation is in core.py. precision_audit.py independently derives analytic Jacobians and computes eigenpairs via high-precision block inverse iteration. Fifty/eighty-digit results use the same fixed binary64 base. They are not an interval proof or certification of a high-precision steady solution.

## Data map

- base_checks.json: independently solved base residuals and admissibility.
- protocol.json and initial_protocol.json: full/current and original settings.
- frozen_predictions.csv: endpoint-only double-precision predictions, saved before the corresponding finite-mode validations.
- endpoint_precision_50.csv: independent high-precision coefficients, computed before high-precision finite-mode checks at each Mach number.
- precision_50.csv: authoritative 20-point table, including the coarse sign error.
- precision_80.csv: four finest-point checks.
- double_validation.csv and branch_tracking.csv: seeded branch identification and tracking diagnostics.
- residual_consistency.csv: complete nonlinear residual consistency, not just symbolic matrix checks.
- analytic_assembly_50.json: independent analytic and complex-step Jacobian agreement.
- parameter_difference.csv: finite-q difference check of weakest wide responses.
- finite_parameter_validation.csv: endpoint integrals versus actual finite shifts.
- parameter_interval_checks.csv: sampled complementary spectral separation over q in [0,0.01].
- summary.json: machine-readable summary and package versions.

No new long-time nonlinear integration or stabilization optimization is included. All original uploaded artifacts remain unchanged.
'''
(ROOT/'README.md').write_text(readme)

# Compact, visually reviewed Chinese report. Mixed portrait/landscape pages
# keep the scientific figure legible without shrinking it into a narrow page.
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
navy=colors.HexColor('#17354a');teal=colors.HexColor('#146c94');muted=colors.HexColor('#546674')
body=ParagraphStyle('body',fontName='STSong-Light',fontSize=10.3,leading=16.2,textColor=navy,wordWrap='CJK',spaceAfter=8)
small=ParagraphStyle('small',parent=body,fontSize=9,leading=13.3)
title=ParagraphStyle('title',parent=body,fontSize=20,leading=27,textColor=navy)
head=ParagraphStyle('head',parent=body,fontSize=13,leading=20,textColor=teal)
pdf=ROOT/'Rusanov_Endpoint_Transfer_Report.pdf';cv=canvas.Canvas(str(pdf),pagesize=A4);cv.setTitle('独立 Rusanov 端点预测迁移验证');page=0
def start(land=False,label=''):
 global page,W,H,y
 page+=1;W,H=landscape(A4) if land else A4;cv.setPageSize((W,H));y=H-42
 cv.setFillColor(muted);cv.setFont('STSong-Light',9);cv.drawString(40,H-24,'独立 Rusanov 端点预测迁移验证');cv.drawRightString(W-40,24,str(page))
 if label:para(label,title)
def para(s,style=body):
 global y
 p=Paragraph(s,style);w,h=p.wrap(W-80,H);p.drawOn(cv,40,y-h);y-=h+9
 if y<40:raise RuntimeError(f'Page {page} overflow')
def tab(values,widths,fs=9):
 global y
 t=Table(values,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('FONTSIZE',(0,0),(-1,-1),fs),('LEADING',(0,0),(-1,-1),fs+4),('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f7'),colors.white]),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('VALIGN',(0,0),(-1,-1),'MIDDLE')]));tw,th=t.wrap(W-80,H);t.drawOn(cv,40,y-th);y-=th+12
 if y<40:raise RuntimeError(f'Table page {page} overflow')
start(label='独立 Rusanov 端点预测迁移验证')
para('实施结果与论文补强说明',head)
para('补强结果：同一端点预测方法在独立标准 Rusanov 基线上得到二次响应，并在仅改变横向中心模板的版本中得到六次响应。预测系数由端点独立计算，没有用有限波数数据拟合。')
para('本次从标准通量定义重新实现并求解两组基态。原第6章独立程序未随本轮附件提供，因此不将本实现称为原程序的复跑。原研究通量的源码和基态均未用于本次计算。')
para('最靠近端点的定量结果',head)
tablepdf=[['M','模板','响应观测阶','复灵敏度误差','增长率误差']]
for s in summary:tablepdf.append([str(s['M']),'最近邻' if s['template']=='nearest' else '宽模板',f"{s['observed_growth_order']:.4f}",f"{s['complex_error_percent']:.5f}%",f"{s['growth_error_percent']:.5f}%"])
tab(tablepdf,[38,72,108,113,104],9.5)
para('误差取 Ny=512；响应阶由 Ny=256、512 两点计算。固定 dy=1/32，通过增加周期长度接近 Nyquist 端点，不属于固定物理域网格加密。',small)
para('对审稿风险的实际作用',head)
para('这组结果补上了“端点预测仅在原构造通量验证”的缺口。通量改变后，方法仍能根据耦合结构给出不同阶数及其系数。它支持框架迁移，不支持所有常用格式都具有六次响应，也不保证接收或整体稳定化。')
para('明确保留的边界',head)
para('初始12点有远端失准，因此增加两档近端模态，总计20点。全部初始结果保留。M=10 最近邻最远样本存在增长率符号误判；宽模板最远样本的增长率误差也明显大于复灵敏度误差。详见第3页。')
cv.showPage()
start(True,label='全部样本与预测误差')
figpath=FIG/'endpoint_transfer.png';fw=W-70;fh=fw*6.8/12.7
cv.drawImage(str(figpath),35,y-fh,width=fw,height=fh);y-=fh+10
para('横轴为端点偏移量；较小偏移量对应较大的横向周期。实心点为50位直接谱灵敏度，虚线为端点预测。上排最近邻，下排宽中心模板。保留全部五档整数模态；右上明确标记 M=10 最近邻最远样本的符号误判。',small)
cv.showPage()
start(label='可靠性与适用边界')
para('验证范围与实施约束',head)
para('M=6、10，Nx=64，dx=1/64，dy=1/32；固定入流、复制出流。参数 q=0.001 仅控制法向附加剪切通道，横向全变量耗散不随 q 变化。最近邻与宽中心模板保留同一端点对角块，因而预测 chi6=chi2/16。宽中心版本不能称为未经修改的标准 Rusanov。')
para('独立数值核查',head)
items=[f"两组新基态归一化通量残差为 {base[0]['normalized_flux_residual']:.3e} 和 {base[1]['normalized_flux_residual']:.3e}；不同 q 的共同基态残差差为零。",'完整通量复步导数与独立解析线性化相符：法向 Jacobian 的缩放相对差小于1.5e-16；通道导数相对差小于2.0e-16。',f"完整非线性残差与 Fourier 算子的方向差分核对，在 h=1e-7 时最大相对误差 {metrics['residual_directional_error_at_1e_7']:.3e}。",'全部20点用50位计算；四个最细点用80位复核，实部灵敏度最大相对差小于4.5e-33。高精度运算针对同一已保存 binary64 基态。',f"最弱宽模板响应另做参数中心差分；h=5e-5 时最大实部相对差 {metrics['parameter_difference_max_growth_at_smallest_h']:.3e}，步长减半呈约四倍改善。",f"连续分支核查最小谱间距 {metrics['branch_min_gap']:.4f}，正反跟踪最大差 {metrics['branch_max_reverse_difference']:.3e}。"]
for i,s in enumerate(items,1):para(f'{i}. {s}',small)
para('不能隐藏的远端结果',head)
para('M=10 最近邻 Ny=32：直接增长率灵敏度约 -0.0259349，预测约 +0.0145721，符号相反。M=10 宽模板 Ny=32：增长率误差约52.71%，而复灵敏度误差约1.382%。这些结果提示渐近范围和实部投影抵消，不能用复系数的非零性替代增长率精度。')
para('有限参数附加检查',head)
para('宽模板 q 从0积分至0.01。Ny=512 时，两组增长率位移误差约0.02467%、0.77333%；Ny=32 时约5.969%、66.619%。最弱实部位移约4.59e-16，来自高精度谱差值，不代表时间演化已分辨该变化或已证明工程收益。',small)
cv.showPage()
start(label='完整误差表与论文安排')
para('全部20点的50位核验结果',head)
tt=[['M','模板','Ny','增长率灵敏度','复误差 %','实部误差 %']]
for M in (6,10):
 for tag in ('nearest','wide'):
  for r in sub(M,tag):tt.append([str(M),'最近邻' if tag=='nearest' else '宽模板',r['Ny'],f"{float(r['sensitivity_re']):.5e}",f"{100*float(r['relative_error_complex']):.5f}",f"{100*float(r['relative_error_growth']):.5f}"])
tab(tt,[27,52,39,118,99,100],8)
para('论文并入建议',head)
para('在独立 Rusanov 一般灵敏度检验之后增加一个短节，使用随包中文或英文插入稿。正文保留图和精简条件/误差表；完整20点、范围扩展记录和精度核查放补充材料。新增工作属于现有方法的迁移验证，无需增加新的创新点。',small)
para('附件包括独立源码、基态、协议、CSV/JSON、可编辑矢量图、中文结果说明、条件对应表以及中英文正文插入稿。原上传稿件未直接改写。',small)
cv.save()
print(json.dumps(metrics,indent=2));print('PDF',pdf)
