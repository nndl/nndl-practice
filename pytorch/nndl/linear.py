"""线性算子与最小二乘法求解器。

行向量样本约定：`X ∈ R^{N×D}`，模型 `y = X w + b`。
"""
from __future__ import annotations

import torch

from .op import Op


class Linear(Op):
    """线性算子 `y = X w + b`（参数存放在 `params` 字典里）。

    参数：
    - `input_size`：特征维度 `D`。

    属性：
    - `params['w']`：初始权重 `[D, 1]`；多输出最小二乘拟合后为 `[D, C]`。
    - `params['b']`：初始偏置 `[1]`；多输出拟合后为 `[C]`。
    """

    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size
        self.params = {
            "w": torch.zeros(input_size, 1),
            "b": torch.zeros(1),
        }

    def forward(self, X):
        assert X.shape[1] == self.input_size
        return X @ self.params["w"] + self.params["b"]


def optimizer_lsm(model: Linear, X, y, reg_lambda: float = 0.0):
    """最小二乘法（可带 L2 正则化）求解 Linear 算子的参数。

    解法：对均方误差关于 `b` 求偏导得到 `b* = ȳ - x̄ᵀ w*`；代回再对 `w` 求偏导得到

        w* = (XᵀX + λI)⁻¹ Xᵀ (y - ȳ)

    目标为残差平方和 / (2N) + λ ||w||² / (2N)。
    其中 `X` 已经减去均值，**偏置不参与正则化**。

    `X` 的形状为 `[N, D]`，`y` 为 `[N, C]`；单输出标签也接受 `[N]`，
    内部转成 `[N, 1]`。拟合后模型输出始终为 `[N, C]`。
    结果原地写入 `model.params['w']` 与 `model.params['b']`。
    """
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X 必须是非空的 [N, D] 矩阵")
    if y.ndim == 1:
        y = y.unsqueeze(1)
    if y.ndim != 2 or y.shape[0] != X.shape[0] or y.shape[1] == 0:
        raise ValueError("y 必须为 [N] 或 [N, C]，且样本数与 X 一致")
    D = X.shape[1]
    x_bar = X.mean(dim=0, keepdim=True)
    y_bar = y.mean(dim=0, keepdim=True)
    x_sub = X - x_bar
    if reg_lambda < 0:
        raise ValueError("reg_lambda 必须大于或等于 0")

    y_sub = y - y_bar
    if reg_lambda == 0:
        # 直接解最小二乘问题，重复列、常量列等秩亏输入也能得到最小范数解。
        # 相比先构造 XᵀX 再 solve，lstsq 还避免了条件数被平方。
        if X.device.type == "cpu":
            w = torch.linalg.lstsq(x_sub, y_sub, driver="gelsd").solution
        else:
            # CUDA 的 lstsq 仅支持要求满秩的 gels；伪逆兼容秩亏输入。
            w = torch.linalg.pinv(x_sub) @ y_sub
    else:
        A = x_sub.T @ x_sub + reg_lambda * torch.eye(
            D, dtype=X.dtype, device=X.device
        )
        rhs = x_sub.T @ y_sub
        w = torch.linalg.solve(A, rhs)
    b = y_bar - x_bar @ w
    model.params["w"] = w
    model.params["b"] = b.squeeze(0)
    return model
