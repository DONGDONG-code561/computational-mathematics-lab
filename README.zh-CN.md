# 计算数学实验室

用 Python 实现并验证计算数学课程中的数值方法，重点是如何发现浮点误差、判断迭代是否收敛，以及如何设计可复现的算法对照实验。

[English README](README.md) · [方法与复杂度](METHODS.md) · [实验图](results/experiments.png) · [完整指标](results/metrics.json)

## 实验亮点

- **QR 分解的稳定性。** 构造条件数从 $10^2$ 到 $10^{10}$ 的矩阵，分别计算重构误差与正交性误差。条件数约为 $10^8$ 时，经典 Gram–Schmidt 的重构误差仍很小，但正交性误差达到了约 0.025。
- **特征值计算。** 用 Householder 反射化简矩阵，以相似变换误差验证结果。对同一个 8 × 8 对称矩阵，带 Wilkinson 位移的 QR 从 93 步减少到 14 步。幂法同时报告 Rayleigh 商和特征对残差。
- **非线性求根。** 从 −4 出发解 $e^x=\tan(x)$，4 步后残差约为 $1.2\times10^{-13}$。实现会报告导数为零、停滞或达到迭代上限等状态。
- **低秩近似。** 对程序生成的灰度图做截断 SVD。秩 8 的相对重构误差约为 1.23%，存储标量数约为原矩阵的 16.8%。

## 复现

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py --seed 42 --output artifacts
python -m unittest discover -s tests -v
```

实验图和指标写到 `artifacts/`，仓库中的 `results/` 保存参考运行。项目以 MMAT5320 Computational Mathematics 的主题为起点，发布内容为重新实现的 Python 代码、合成实验和测试。
