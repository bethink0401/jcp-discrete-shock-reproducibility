# 离散激波端点响应研究代码与实验复现包

本包汇集当前工作区中已实现的主算子、谱分析、六次端点预测、稳健性、使用条件、基态精度和计算价值实验，并保存产生论文数值结果的输入基态、原始结果和绘图代码。建议先阅读本文件，再看 `PAPER_EXPERIMENT_MAP.md`。

## 内容范围

主模型为此前根据手稿重建的通量实现。本包按各组已执行实验保留模型快照，未把这些代码重命名为历史原始程序。不同目录中的模型副本是有意保留的：预测使用条件中的状态注册表依赖源文件与基态指纹，合并或重构副本会改变其身份。

早期独立 Rusanov 验证的实际源程序、基态与完整结果目前不在工作区，因此不包含在本包中。代码里的主算子最近邻对照，以及历史 `precision.py` 中的其他分支，均不能替代该实验。论文中相关历史结果应在取得原始文件后单独补入。当前包完整收录的是下表列出的现有实现与实验，而不是不存在于工作区的历史程序。

| 目录 | 内容 |
|---|---|
| `input/sixth_order_selection/` | 最初的有限参数预测和六项预算选参；通量、谱工具、独立标量高精度实现及原始基态 |
| `output/sixth_order_value/` | 免求积端点系数、直接逆迭代、批量和跨模态成本、线性化消融、高精度对照 |
| `output/shock_robustness/` | 基态生成、相位试算、法向网格及耗散改变、边界外移、18 个验收基态与谱核验 |
| `output/prediction_guard/` | 使用条件、实部裕量、最终直接核查、64 项临界预算与 4 项精度提升任务 |
| `output/base_precision/` | 固定相位高精度基态求解、容差阶梯、50/80 位谱计算与基态质量判定 |
| `paper/section3/` | 解析支撑公式、Schur 灵敏度和预解式恒等式的数值核对 |
| `paper/section4/` | 补空间线性系统后向残差核对 |
| `paper/section5/` | 主算子宽模板/最近邻配对实验及数值稳健性章节两幅图 |
| `paper/section6/` | 计算成本与参数依赖消融的两幅正文图 |
| `components/` | 早期代数组件和合成矩阵单元验证；不是激波物理实验 |
| `verification/` | 本次整理后的复现检查记录 |

## 环境与安装

推荐 Python 3.12。`requirements.txt` 固定此次整理环境的数值与绘图库版本；各历史实验目录的 `data/environment.json` 保留原运行环境。多精度模块显式使用各自 `vendor/` 中随原输入保存的 mpmath 1.4.1，而不是系统中的其他版本。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 改用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py --check
python reproduce.py --list
```

正文中文图需要 Noto Serif CJK、思源宋体、宋体或微软雅黑之一。也可设置 `JCP_CJK_FONT` 为中文字体文件的绝对路径。该字体要求只影响正文绘图，不影响谱计算。

## 三种使用方式

**核对已交付结果**：原数据已随包提供，可以直接阅读 CSV/JSON；执行下列命令会在新目录中重建统计量并运行已有数值断言。

```bash
python reproduce.py --task audit
```

**快速检查安装与实际谱计算**：检查代数组件、基态求解器的独立 KKT 对照、真实基态上的直接/端点谱计算，以及 M10 的最终选参和 M6 的预测预览。

```bash
python reproduce.py --task smoke
```

**按实验复算**：选择需要的任务。完整重算包含 50/80 位计算，耗时明显大于普通谱查询；计时任务应独占运行，避免并行任务污染计时。

```bash
python reproduce.py --task original
python reproduce.py --task robustness
python reproduce.py --task value
python reproduce.py --task guard
python reproduce.py --task base_precision
python reproduce.py --task paper_formula
python reproduce.py --task paper_linear
python reproduce.py --task paper_stencils
python reproduce.py --task paper_figures
```

`python reproduce.py --task all` 顺序重算所有列出的实验和正文附加核验。每个任务默认建立 `runs/任务名-时间戳/`，先复制输入和各实验快照，再执行。已有交付数据不会被覆盖。可用 `--run-dir 新目录` 指定结果位置；已有目录会被拒绝。各步骤日志在该目录的 `logs/`，状态和耗时在 `run_record.json`。返回码非零时立即停止后续步骤。

单独的 `paper_figures` 使用交付数据绘图。`all` 会在同一个工作副本内先重算相关数据再绘图。各历史包保留自身已验收输入快照，例如使用条件实验继续使用注册表所对应的 18 个基态，而不会自动把另一个实验刚生成的基态替换进去。若修改模型、基态或注册表，需要成套重新校准和验证，不能仅更新指纹。

## 直接调用现有接口

也可从各子目录运行其 README 所列命令；这些旧入口会覆盖该子目录的结果，推荐在统一入口创建的工作副本中操作。

```bash
cd output/prediction_guard
python guarded_select.py --case M10_reference --budget 5e-7
python guarded_select.py --mode preview --case M6_reference --divisor 32
```

第一条返回的核查结果应为 `DIRECT_VERIFIED_SELECTION`、`selected_q=0.125`。第二条仅返回预测预览。预算限制同一波数下相对 q=0 的增长率增量，不是绝对谱横坐标。两类结果的用途在 `policy.py` 和本目录 README 中说明。

## 结果与复现口径

存档结果包括原始六项预算、18 个稳健性基态、108 个位移与 108 个灵敏度记录、306 个复响应使用条件审计记录、64 项临界预算、4 项精度提升任务，以及基态精度比较和成本计时。各组记录有重复来源，不能把这些数量相加当作互相独立的样本数。各表的用途和生成入口见对应表。

本文计时是记录环境中的观测值。跨机器复算以方法、查询数、预算决策、残差和误差趋势为主要核对对象，不要求毫秒数相同。最终直接核查的查询数与未包含该核查的预测曲线速度分别报告。

本次整理不重新跑遍所有昂贵高精度实验；具体实际重跑的项目、返回状态和日志见 `verification/DELIVERY_CHECKS.json`。历史 CSV/JSON 均保留，新的快速核验在隔离目录进行。

## 文件追踪

`MANIFEST.json` 和 `SHA256SUMS.txt` 是本次交付的总清单；`SOURCE_PROVENANCE.json` 记录复制文件的来源、哈希以及正文脚本的路径适配。旧实验目录中原有 SHA 清单继续保留作历史记录；本包排除了旧 ZIP、Word/PDF 报告及 Python 缓存，所以核对当前交付时使用根目录总清单。论文正文的 Word 排版程序不属于数值实验代码，未收入；相应实验与绘图程序已收入。

旧 `components/README.md` 中“尚未恢复原输入”的表述是准备阶段记录；当前包已包含恢复后的主模型输入及完成版实验。它不改变前述独立 Rusanov 文件仍缺失的事实。

第三方 mpmath 的源码版本与许可说明在 `third_party/`。本次整理未替研究作者指定新的开源许可证。
