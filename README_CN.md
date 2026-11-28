# 离散激波通道支撑盲区与有限参数谱灵敏度分析 — 完整复现代码包

本代码包对应中文定稿 **《离散激波通道支撑盲区与有限参数谱灵敏度分析》**（*Channel-Support Blind Spots and Finite-Parameter Spectral Sensitivity Analysis of Discrete Shocks*），所有核心算子、数值实验、预置验收基态与全部 **10 幅出版级插图（图 1–图 10，300 dpi PNG + 矢量 PDF）** 均完全自包含，不依赖任何外部路径。

---

## 1. 环境依赖与快速启动

```bash
pip install -r requirements.txt
```

验证通过环境：Python 3.11–3.13、`numpy>=1.26`、`scipy>=1.12`、`pandas>=2.1`、`matplotlib>=3.8`、`mpmath>=1.3`。

### 常用复现命令

```bash
# 1) 仅根据 data/ 中已验收数据，快速重绘全稿 10 幅插图（图 1–图 10，耗时 < 10 秒）
python run_all.py --figures-only

# 2) 从头运行核心实验 1–4 并重绘全稿 10 幅插图（约 2–4 分钟，含二维非线性 SSPRK3 推进）
python run_all.py

# 3) 包含 Nx=128, 256, 512 网格扩展性计时基准（表 6.4）的完整重算
python run_all.py --include-scalability
```

---

## 2. 目录结构与论文图表精确映射

```text
JCP_Code_Release/
├── README.md                                  # 本说明文档
├── requirements.txt                           # Python 依赖清单
├── run_all.py                                 # 一键复现主入口
├── core/                                      # 核心算子与降维组件
│   ├── flux.py                                # EC-Matrix 熵一致矩阵耗散主通量（第 2.2 节）
│   ├── spectral.py                            # 完整复步线性化、横向 Fourier 算子与端点解析系数
│   ├── closed_endpoint.py                     # 免求积 O(Nx) 三对角预解式求解器（式 4.1–4.2）
│   └── targeted_modes.py                      # 稀疏移位逆迭代与防消减交叉内积组件（式 2.27）
├── experiments/                               # 论文核心数值实验（完全解耦，可独立运行）
│   ├── exp1_stencil_family.py                 # 五大横向中心模板谱系（第 5.1 节，表 5.1，图 5）
│   ├── exp2_cross_flux_roe.py                 # 经典 Roe 通量（含平滑熵修正）迁移（第 5.2 节，表 5.2，图 6）
│   ├── exp3_channel_alignment.py              # 全波数色散、局部压力跳跃传感器与 O(1) 对齐（第 6.1 节，表 6.1，图 8）
│   ├── exp4_nonlinear_2d.py                   # 二维非线性 Euler SSPRK3 长时激波推进闭环（第 6.2 节，表 6.2，图 9）
│   └── exp5_scalability_benchmark.py          # Nx=128, 256, 512 纯谱与三模态查询计时（第 6.3 节，表 6.4，图 10）
├── plotting/                                  # 全部 10 幅论文插图生成脚本（PNG + PDF）
│   ├── make_schematic_figures.py              # 生成图 1–图 4（原理与架构图）
│   └── make_result_figures.py                 # 生成图 5–图 10（数值验证与非线性闭环结果图）
├── baseline_verification/                     # 基态稳健性、80 位精化、临界预算与独立 Rusanov 源码
│   ├── main_flux_suite/                       # 18 基态稳健性（第 5.3 节）、80 位固定相位精化（附录 A）与审计（附录 B）
│   └── rusanov_transfer/                      # 独立标准 Rusanov 50/80 位跨格式迁移完整源码（第 5.2 节，图 6(c)–(d)）
├── data/                                      # 预置验收基态与已验证实验数据文件
└── figures/                                   # 论文最终 10 幅插图（fig1–fig10，各含 .png 与 .pdf）
```

### 论文图件与脚本一一对应表

| 论文图号 | 输出文件名（`figures/`） | 生成脚本 | 对应数据来源（`data/`） |
| :---: | :--- | :--- | :--- |
| **图 1** | `fig1_domain_and_symbols` | `plotting/make_schematic_figures.py` | `roe_base_M6_N64.npz`（实时提取模态与传感器） |
| **图 2** | `fig2_subspace_coupling` | `plotting/make_schematic_figures.py` | 解析分块稀疏结构与耦合路径 |
| **图 3** | `fig3_resolvent_reduction` | `plotting/make_schematic_figures.py` | 解析维数缩减与求解次数标度 |
| **图 4** | `fig4_workflow_guard` | `plotting/make_schematic_figures.py` | 复平面实部投影几何与三级核查逻辑 |
| **图 5** | `fig5_stencil_family` | `plotting/make_result_figures.py` | `exp1_stencil_family.csv` |
| **图 6** | `fig6_cross_flux_transfer` | `plotting/make_result_figures.py` | `exp2_roe_validation.csv`, `rusanov_precision_50.csv` |
| **图 7** | `fig7_base_robustness` | `plotting/make_result_figures.py` | `main_robustness_responses.csv` |
| **图 8** | `fig8_channel_alignment` | `plotting/make_result_figures.py` | `exp3_dispersion.csv`, `exp3_alignment_meta.json` |
| **图 9** | `fig9_nonlinear_2d` | `plotting/make_result_figures.py` | `exp4_nonlinear_2d.npz`, `exp4_nonlinear_summary.json` |
| **图 10** | `fig10_value_and_scalability` | `plotting/make_result_figures.py` | `main_accuracy_summary.csv`, `exp3_scalability.csv` |

---

## 3. 补充高精度与独立迁移验证

- **独立标准 Rusanov 50/80 位跨格式迁移**（第 5.2 节、表 5.2 及图 6(c)–(d)）：位于 `baseline_verification/rusanov_transfer/`，入口脚本包括 `solve_bases.py`、`experiment.py`、`precision_audit.py`、`additional_checks.py`。
- **18 基态稳健性、80 位固定相位精化与临界预算审计**（第 5.3 节、表 5.3、表 6.3、附录 A 与附录 B）：位于 `baseline_verification/main_flux_suite/`，主控脚本为 `reproduce.py`。
