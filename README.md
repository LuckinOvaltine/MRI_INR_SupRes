# Arbitrary-scale 3D brain MRI super-resolution

基于 [ArSSR](https://github.com/SMILE-Lab-ShanghaiTech/ArSSR) 的课程研究，比较模拟退化、共享倍率训练与真实采集上的泛化。主线使用同一套实验划分，所有指标先按受试者计算。真实扫描仅用于评价。论文源码由独立的 Overleaf 仓库维护。

| 实验 | 设计 | 主要观察 |
|---|---|---|
| I · IXI 留出 57 人 | 三线性、残差 CNN、单倍率和共享倍率 ArSSR | 共享模型在 ×1.5、×2、×3 三个训练倍率下相对三线性降低前景 MAE 31.1%、25.2%、16.5%。×2 的 CNN 误差最低。 |
| II · 同一批 57 人 | 两个 ×2 专用模型交叉测试空间低通和幅度图频域限带 | 傅里叶输入上匹配模型降低前景误差，整卷 SSIM 仍低于插值。另有 3 名验证者用于未见倍率分析。 |
| III · IXI 验证 9 人 | 官方 HCP–RDN 初始化，仅调解码器（A1）或同时更新末端编码层（B1） | 在模拟各向异性输入上比较区域误差和层间强边缘误差。 |
| IV · 独立采集 | Magdeburg 7 T 单例、Leiden 3 T 四人开发及七人留出 | 七人中 B1 相对 A1 平均区域 MAE 降约 0.84%，仍有脑沟合并。事后加入的三次 B 样条前景误差更低。 |

## 无需数据的快速检查

在仓库根目录用 Python 3.9+ 运行。只需标准库，不读取 MRI 或调用 GPU。

```bash
python scripts/reproduce_ixi.py check
```

- [IXI 分组](configs/ixi-cohort.csv) 包含公开编号、中心、初期预处理标记及实际取样前顺序。581 人按中心分为 467/57/57，实际训练 96 人、选模 9 人。空白表示未参加相应阶段。
- [参考统计](configs/reference-metrics.csv) 仅保留论文主要终点的组均值、样本标准差和人数。不要跨倍率累加人数。D1 为高斯低通与体素覆盖平均，D2 为幅度图傅里叶限带近似。
- [论文快照](configs/checksums.txt) 记录原实验的 SHA-256 和项目相对路径。快速检查核对其中的 28 个脚本和一份分组清单，并区分 Git 换行转换。其他哈希供持有原始文件者核对。重新训练的权重可能不同。
- Git 不分发原始数据、第三方源码、权重、逐例结果、阅图记录或生成图片。请遵守各数据集及上游代码的使用条款。

## 复现 IXI 主实验

使用独立 Linux 工作目录、Bash 和 NVIDIA GPU。训练记录为 Python 3.9.23、PyTorch 2.8.0+cu126、NumPy 1.26.4、SciPy 1.13.1、NiBabel 5.2.1，另需 Matplotlib。配准使用 SimpleITK 和 scikit-image。论文汇总环境使用 Python 3.12、pandas 2.2.2、NumPy 1.26.4、Matplotlib、NiBabel。架构图还需 PyMuPDF 和 Chrome/Chromium。勿以 Python -O 关闭协议断言。

以下命令按顺序执行。**请使用空的 data/runs，勿在历史实验目录重新启动。** 每组脚本写入固定目录，出现校验失败先核对版本和输入。

```bash
set -e
export MRI_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD/scripts:$PWD/test"
export MPLBACKEND=Agg
bash scripts/fetch_arssr.sh
bash scripts/fetch_ixi.sh
python scripts/prepare_ixi.py --first 24
python scripts/freeze_ixi.py
python scripts/reproduce_ixi.py prepare
```

[IXI T1](https://brain-development.org/ixi-dataset/) 归档约 4.84 GB。下载脚本保留压缩包和原始体数据。prepare 校验冻结划分，从公开清单恢复 E1 读取的九人验证名单。生成的兼容文件只包含名单与来源，不代表重跑早期试验。

```bash
# 按实际分配调整 GPU 编号
export CUDA_VISIBLE_DEVICES=0
python scripts/formal_e1.py cnn
python scripts/formal_e1.py arssr
python scripts/formal_e2.py
python scripts/reproduce_ixi.py review
python scripts/formal_e3.py
python scripts/heldout_ixi.py
```

每个模型 6 轮、4,608 步，按验证前景 MAE 最低、并列取最早选模。训练中断可在相应 formal 命令后加 --resume。review 使用两组 E1 的最佳轮和 E2 同输入 ×2 三线性验证记录，生成下游所需的 27 行对照。已有表仅核对，不覆盖。

**资源注意**　heldout_ixi.py 会通过 nvidia-smi 重新选择可用显卡，可能覆盖 CUDA_VISIBLE_DEVICES。仅在可使用其可见设备的主机上运行。它先重放 IXI504 的 12 个条件，随后生成 data/runs/blind_v1/paired.csv（57 × 12 = 684 行）及 summary.json。不得据留出结果继续选模。

## 外部验证及论文图表

下面是原实验的依赖顺序。部分步骤绑定冻结权重、来源哈希或先前输出。缺少原权重时，仍可独立完成上面的 IXI 主实验。请区分重新训练和精确重放。

1. 上游版本为 7e10fe0117efda7091d7ecda45c34a7202439642。fetch_arssr.sh 只附带 ResCNN 权重。另从上游 pre_trained_models 获取 ArSSR_RDN.pkl 放入 data/weights/ArSSR/，按 checksums.txt 校验（前缀 8dcdc8f2ba7c）。加载前确认来源。
2. [Magdeburg](https://zenodo.org/records/5035757) 的 sourcedata.tar 中取 [清单](configs/magdeburg-source.json) 列出的 session 06/07 文件，按清单键名置于 data/raw/Magdeburg_7T/。将 [Leiden v5](https://zenodo.org/records/20281403) 数据 ZIP 原样置于 data/raw/Leiden_3T_64mT/leiden_v5.zip，只用其中的 3 T 配对。以下命令在新目录准备来源清单及 B1 所需的六个历史采样摘要，绝不覆盖已有日志。

```bash
cp -n configs/magdeburg-source.json data/raw/Magdeburg_7T/source.json
cp -n configs/leiden-3t.csv data/raw/Leiden_3T_64mT/t1_3t_inventory.csv
mkdir -p data/runs/leiden_a4_v1
cp -n configs/epoch-sampling.txt data/runs/leiden_a4_v1/run.log
```

3. 按下表顺序在项目根目录用 python 运行各入口，继承上面的 PYTHONPATH。test/ 下为研究实验脚本，会执行推理、训练或写文件。MRI_GPU 指定允许使用的 GPU 编号。历史 Linux 调度用的 .sh 文件依赖实验室环境，可直接使用下列 Python 入口。

| 阶段 | 顺序与条件 |
|---|---|
| HCP 对照 | `test/compare_hcp_encoders.py` → `test/compare_lr_operators.py` → `test/screen_cubic_val9.py` |
| 冻结倍率与微调 | `scripts/compare_fractional_scales.py` 要求原 E2 权重（fccbc5a522c6…）。运行 `MRI_GPU=0 python scripts/rdn_selected_gpu.py` 得到 768 步解码器，再运行 `scripts/confirm_rdn_x2.py` → `scripts/confirm_fractional_decoder.py`。前者依据既往运行记录排除已见病例，换工作目录可能改变辅助验证名单。 |
| 7 T | `test/magdeburg_x2.py register` → `test/refine_magdeburg_rigid.py` → `test/review_magdeburg_x2.py prepare` → `test/magdeburg_x2.py reconstruct` → `test/review_magdeburg_x2.py review`。检查配准后解释单例。 |
| 3 T 与各向异性适配 | `test/leiden_native_dc.py` → `test/anisotropic_study.py` → `test/leiden_b1.py` → `test/leiden_confirm.py` → `test/leiden_bspline.py`。历史适配使用 CPU、8 线程。检查 registration.png 与匿名阅图后再揭盲。B 样条结果仅筛选 cohort=confirmation 的 35 行，勿重复加入原 28 行。 |
| 统计与图件 | `scripts/paper_evidence.py` 从完整结果生成 means.csv、contrasts.csv 和图件。再运行 `scripts/paper_architecture_audit.py`、`scripts/paper_architecture.py`、`scripts/paper_degradation.py`。IXI 插图先运行 `scripts/paper_ixi.py --replay` 再去掉参数绘图。Leiden 对照依次运行 `test/paper_leiden.py --prepare` 和无参数版本。 |

按受试者配对差做 20,000 次百分位 bootstrap（种子 20261208）。区间反映给定权重下受试者间变异。模拟输入与参考同源，独立采集还受配准、强度标定和成像响应影响。单人定性观察和边缘误差均不足以证明解剖结构恢复或临床有效性。
