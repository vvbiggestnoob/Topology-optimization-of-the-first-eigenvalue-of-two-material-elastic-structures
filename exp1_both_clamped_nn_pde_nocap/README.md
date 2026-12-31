# 实验 1 可移植包：左右夹支 + 神经网络反幂 + HJ + PDE 速度延拓（无角点帽）

> 日期：2026-12-19  
> 对应原实验：`experiments/2026-12-13_penalty_k10_cornercap/`  
> 用途：拷贝到另一台电脑直接运行；全部代码和数据都在本文件夹内，不依赖根目录或其他实验。

## 1. 问题设置

- 区域 \([0,L_x]\times[0,L_y]\)，\(L_x=2.5,\ L_y=1.6\)；
- 边界：左右两条竖边夹支 \(u=0\)（\(x=0\) 和 \(x=L_x\)），上下自由；
- 硬材料在内：\(E_{\rm in}=1,\ E_{\rm out}=0.7,\ \rho_{\rm in}=\rho_{\rm out}=1\)；
- 面积目标 \(C=0.20\)，纯面积罚 \(\kappa=10\)，`dt-frac=0.25`，`dt-max=2.0`；
- 水平集 \(100\times64\)，\(h=0.025\)，\(\varepsilon=0.05\)；PDE 重初始化 10 步；
- 内层：100 Adam + 200 L-BFGS；外层反幂最多 10、至少 5，`tol=1e-5`；
- 逐 k 曲率救援保留（`ratio-guard=1e5`, `ratio-jump=20`, `ratio-retry-rel=1e-2`, `reg-retry-alpha=1e-5`）；
- 速度：界面速度 \(V_n=B-\kappa(A-C)\) 后做 PDE 速度延拓
  \[
  \nabla\tilde V_n\cdot\nabla\Phi=0,\qquad \tilde V_n|_\Gamma=V_n|_\Gamma,
  \]
  默认 `--velocity-extension pde`，界面带宽 `--extension-band 2.0`；
- 角点帽默认关闭（`--corner-cap-radius 0`）。

初始设计：`data/initial_resolved.pt`（\(R=0.3\) 初始圆，面积 0.0771，保存的初始 \(\lambda=0.314762315\)）。

## 2. 目录

```text
exp1_both_clamped_nn_pde_nocap/
  README.md
  requirements.txt
  code/
    eigenopt/
      config.py material.py mechanics.py
      networks.py inner_solver.py inverse_power.py
      sensitivity.py level_set_hj.py diagnostics.py quadrature.py
    steps/
      step13_alternating.py   神经网络反幂 + HJ 主程序（含速度延拓）
      step16_fem_loop.py      FEM 驱动参考循环（含速度延拓）
      fem_reference.py        单设计 FEM 校验
  data/
    initial_resolved.pt
  results/figures/
    lambda_area_10.png               NN + PDE 延拓 10 步验证
    lambda_area_compare_1000.png     实验1 FEM 速度延拓 1000 步对照
    final_designs_compare_1000.png   raw / PDE / nearest 终态
    velocity_extension_field_step100.png  延拓前后速度场
    final_step400.png                原实验1归档终态参考
```

## 3. 环境

- Python ≥ 3.10（本机测试 3.14.7）
- torch ≥ 2.0（CPU 版即可）、numpy、scipy、matplotlib

```bash
pip install -r requirements.txt
# CPU 版 torch 可单独安装：
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Windows 上若 `python` 指向 LibreOffice 等其他 Python 而没有 torch，改用 `py` 或完整解释器路径。

## 4. 运行

在本文件夹根目录执行（PowerShell 一行写完）：

```powershell
py code/steps/step13_alternating.py --result data/initial_resolved.pt --steps 400 --target-area 0.20 --area-penalty 10 --area-multiplier-gain 0 --dt-frac 0.25 --dt-max 2.0 --corner-cap-radius 0 --ratio-guard 1e5 --ratio-jump 20 --ratio-retry-rel 1e-2 --reg-retry-alpha 1e-5 --velocity-extension pde --extension-band 2.0 --no-plot-every-outer --out runs/exp1_pde_nocap_400
```

说明：

- `--velocity-extension pde` 是默认值，也可显式写 `none` / `nearest` 做对照；
- `--corner-cap-radius 0` 表示不使用角点保护；
- 输出在 `runs/exp1_pde_nocap_400/`：`history.json`、`step_XX.pt`、`design_XX.png`、`eigen_XX.png`；
- 续跑可用 `--resume --result runs/exp1_pde_nocap_400/step_XXX.pt --start-step XXX+1 ... --out runs/exp1_pde_nocap_400`。

FEM 快速参考（单步约 0.2–0.4 秒）：

```powershell
py code/steps/step16_fem_loop.py --steps 1000 --bc both_clamped --velocity-extension pde --corner-cap-radius 0 --print-every 100 --save-every 25 --out runs/fem_pde_1000
```

## 5. 已有结果说明

- 10 步 NN 验证：\(\lambda: 0.314762 \to 0.315211\)，面积 \(0.0771 \to 0.1054\)，始终 1 个分量，无救援、无角点异常；与归档 raw 前 10 步最大差 \(|\Delta\lambda|=7.2\times10^{-6}\)。
- FEM 1000 步对照（左右夹支）：PDE 延拓无帽终态仍是左右两块贴边，\(\lambda\approx0.3581\)（瞬时）/平台均值 \(0.3577\)，与 raw 结果在振荡幅度内一致；PDE 延拓把拓扑分裂从第 166 步提前到第 150 步，远场 raw 角点热点被消除。
- 详细数学和代码改动见原实验目录 `experiments/2026-12-13_penalty_k10_cornercap/` 下的 `fem_velocity_extension/README.md` 和 `nn_pde_extension/README.md`。
