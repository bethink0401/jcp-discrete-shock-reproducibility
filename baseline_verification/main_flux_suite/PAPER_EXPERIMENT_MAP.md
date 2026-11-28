# 论文章节与实现及实验对应表

本文按第 4 节“端点预测的计算与使用条件”、第 5 节“数值验证与稳健性”、第 6 节“计算价值与选参表现”编号。此前数值验证 Word 文件标题为第 4 节，以下统一按第 5 节标识。

| 章节或实验问题 | 主要实现与入口 | 已保存的数据或结果 | 统一任务 |
|---|---|---|---|
| 第 2 节 主通量、基态线性化、Fourier 谱矩阵 | `input/sixth_order_selection/flux.py`、`spectral.py`；`output/shock_robustness/bases.py` | 原始 `data/accepted_main_M*_N128.npz`、稳健性 `bases/` | original / robustness |
| 第 3 节 剪切支撑、Schur 灵敏度、预解式恒等式 | `paper/section3/audit.py` | 同目录 `audit_results.json` | paper_formula |
| 第 4 节 免求积系数与带状求解 | `output/sixth_order_value/closed_endpoint.py`；`paper/section4/audit_linear.py` | 同目录 `linear_solve_audit.csv/json` | paper_linear |
| 第 4 节 复系数与实部裕量、适用条件 | `output/prediction_guard/policy.py`、`adapter.py`、`guarded_select.py` | `data/registry.json`、`historical_gate_replay.csv`、`guard_controls.csv` | guard |
| 第 4 节 微弱增量、最终选参与精度调整 | 同上，实验由 `experiment.py` 驱动 | `data/decisions.csv`、`direct_decision_logs.json`、`precision_escalation_decisions.csv` | guard |
| 第 5 节 激波位置试算、约束失败及锁定相位 | `output/shock_robustness/constrained_probe.py`、`phase_probe.py`、`generate_bases.py` | `data/constrained_attempts.json`、`free_phase_attempts.json`、`base_solves.json`；`attempted_bases/` | robustness |
| 第 5 节 18 个基态的支撑、谱分离、非退化与重算系数 | `output/shock_robustness/spectra.py`、`analyze.py` | `data/endpoint_conditions.csv`、`coefficients.csv`、`responses.csv`、`observed_orders.csv` | robustness |
| 第 5 节 法向设置与边界外移 | 同上 | `data/boundary_comparison.csv`；零波数与 Nyquist 分开记录 | robustness |
| 第 5 节 主算子宽模板/最近邻配对 | `paper/section5/paired_stencils.py` | `paired_stencils.csv`，20 个非零配对点 | paper_stencils |
| 第 5 节 固定基态上的独立高精度谱核验 | `output/shock_robustness/precision_audit.py`、`check_mp_bases.py` | `data/precision_audit.csv`、`precision_comparison.csv`、`mp_base_residuals.csv` | robustness |
| 第 5 节 基态求解误差与相位约束 | `output/base_precision/mp_stationary.py`、`mp_spectra.py`、`run_suite.py`、`base_quality_gate.py` | `data/M*_reference80.json`、`M*_tol_*.json`、`spectra_M*.json`、`base_comparisons.csv`、`response_comparisons.csv` | base_precision |
| 第 5 节 两幅正文图 | `paper/section5/make_figures.py` | `figures/stencil_orders.png`、`recomputed_coefficients.png` | paper_figures |
| 第 6 节 初始化与批量查询成本 | `output/sixth_order_value/benchmark.py time`、`crossover.py` | `data/timings.csv`、`timing_summary.csv`、`crossover.csv`、`crossover_summary.csv` | value |
| 第 6 节 参数依赖消融、原六项预算 | `benchmark.py validate`、`reference.py`、`analyze.py` | `data/ablation.csv`、`accuracy_summary.csv`、`ablation_decisions.csv`、`mp_comparison.csv` | value |
| 第 6 节 64 项临界预算、4 项精度提升与直接查询数 | `output/prediction_guard/experiment.py` | `data/decisions.csv`、`precision_escalation_decisions.csv`、`original_direct_work.csv` | guard |
| 第 6 节 图 6.1、图 6.2 | `paper/section6/make_figures.py` | `figures/query_cost.png`、`parameter_error.png` | paper_figures |
| 第 6 节 表 6.1 | `output/sixth_order_value/analyze.py` | `data/timing_summary.csv` | value / audit |
| 第 6 节 表 6.2 | 同上 | `data/ablation_decisions.csv`；裕量由预算和 mp_actual_shift 计算 | value / audit |
| 第 6 节 表 6.3 | `output/prediction_guard/experiment.py` 与成本记录 | `data/original_direct_work.csv`；二分查询数见 `output/sixth_order_value/data/timings.csv` | guard / value |
| 早期独立 Rusanov 实验 | 当前源程序与输入缺失 | 本包未包含可复算数据 | 无；需补入原文件 |

## 核心接口阅读顺序

1. 从 `input/sixth_order_selection/flux.py` 和 `spectral.py` 看通量与矩阵装配。
2. 从 `output/sixth_order_value/closed_endpoint.py` 看 `AffineEndpoint.solve()`、`coefficient()`、`displacement_coefficient()` 和 `shifts()`。
3. 从 `output/shock_robustness/targeted_modes.py` 看左右特征向量、分支跟踪及残差诊断。
4. 从 `output/prediction_guard/policy.py` 看经验预览与最终核查的分工；`adapter.py` 将这些判定接到实际离散算子。
5. 从 `output/base_precision/mp_stationary.py` 看高精度稳态求解和固定相位约束，再看 `mp_spectra.py` 的重新装配。

不要将 `attempted_bases/` 中失败的相位试算当作验收基态；不要将解析反例或 `components/` 的合成矩阵测试当作 Euler 激波数据。经验阈值、局部渐近预测和最终直接谱核查在代码中保持各自角色。
