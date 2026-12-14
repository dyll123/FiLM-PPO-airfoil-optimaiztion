# 需求条件化 PPO 翼型优化

项目通过 14 个 CST 系数描述翼型，用给定的目标升力、面积约束和偏好进行选形。代码覆盖 PPO、XFOIL、MOEA/D 和 NSGA-II。公开内容只包括代码、测试、说明和消融输入条件。权重、计算结果、Fluent 文件和论文材料均留在本地。

## 安装与检查

建议用 Python 3.11，在项目根目录执行以下 PowerShell 命令。离线测试使用模拟气动数据，无需训练和调用求解器。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/train_study.py generalisation
python scripts/train_study.py conditioning
```

最后两条只打印训练计划。实际运行前需要单独安装 XFOIL，并确认命令行能找到 xfoil。服务器有特定 CPU 或 CUDA 需求时，可先安装相应的 PyTorch 2.6.0，再安装其他依赖。

## 复现实验

按[英文说明](README.md)里的命令顺序执行。训练计划加 `--execute` 后才会启动。请只加载可信来源的模型。

| 任务 | 入口 | 实验范围 |
|---|---|---|
| 主实验 | `scripts/train_study.py generalisation` | 3 个种子，每个取第 30 万步检查点 |
| 泛化 | `scripts/generate_v9_final_blind_protocol.py`、`scripts/evaluate_v9_final_blind.py` | 90 条需求，每个种子 54 个候选池 |
| 进化对比 | `scripts/run_v9_final_baselines.py`、`scripts/run_baseline_centered_ea_control.py` | 3 个物理需求，随机和基准中心初始化 |
| 条件化消融 | `scripts/train_study.py conditioning`、`scripts/evaluate_conditioning.py` | 3 种架构、3 个种子、9 个新需求，每池 500 次 |

模型位于 `models/`，日志和选形结果位于 `results/`。训练会拒绝覆盖已有目录。对中断的评估可在相同代码、输入与检查点下追加 `--resume`。新消融采用独立训练的中性初始化 FiLM、仅偏移与直接拼接策略。主实验 FiLM 保留原始初始化。

同一候选池中的偏好共享气动调用。统计时按方法、种子和物理需求计费。每条轨迹的第一次调用来自重置。收敛标志缺失表示没有相应记录，不能直接归为不收敛。新日志字段只适用于更新后执行的实验。
