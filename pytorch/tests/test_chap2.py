"""核验第2章实际 Notebook 的最小二乘、多项式拟合与 RunnerV1。"""
import math

import pytest
import torch

from nndl.linear import Linear as SharedLinear, optimizer_lsm as shared_lsm
from nndl.runner import RunnerV1
from notebook_utils import load_notebook_definitions


notebook = load_notebook_definitions(
    "chap2机器学习概述/机器学习概述-上.ipynb",
    {"Op", "Linear", "optimizer_lsm", "sin_data", "poly_basis", "fit_predict"},
    {"torch": torch, "math": math},
)


@pytest.fixture(params=["notebook", "shared"])
def solver(request):
    if request.param == "notebook":
        return notebook["Linear"], notebook["optimizer_lsm"]
    return SharedLinear, shared_lsm


def test_poly_M3_fits_sin_better_than_M1():
    torch.manual_seed(0)
    X, y = notebook["sin_data"](50, noise=0.1)
    X, y = X.double(), y.double()
    X_eval = torch.linspace(0, 1, 200, dtype=torch.double).unsqueeze(1)
    y_eval = torch.sin(2 * math.pi * X_eval)
    errors = []
    for degree in (1, 3):
        pred = notebook["fit_predict"](X, y, X_eval, degree)
        errors.append((pred - y_eval).square().mean().item())
    assert errors[1] < errors[0] * 0.5


def test_l2_improves_notebook_M8_example():
    """使用 Notebook 的样本数、噪声、精度和正则系数验证本组教学配置。"""
    torch.manual_seed(0)
    X, y = notebook["sin_data"](15, noise=0.1)
    X, y = X.double(), y.double()
    X_eval = torch.linspace(0, 1, 500, dtype=torch.double).unsqueeze(1)
    y_eval = torch.sin(2 * math.pi * X_eval)
    pred = notebook["fit_predict"](X, y, X_eval, degree=8)
    regularized = notebook["fit_predict"](X, y, X_eval, degree=8, lam=0.0001)
    assert (regularized - y_eval).square().mean() < (pred - y_eval).square().mean()


def test_constant_polynomial_predicts_label_mean():
    X = torch.tensor([[0.1], [0.3], [0.8]], dtype=torch.double)
    y = torch.tensor([[2.0], [4.0], [9.0]], dtype=torch.double)
    pred = notebook["fit_predict"](X, y, X, degree=0)
    torch.testing.assert_close(pred, y.mean().expand_as(y))


@pytest.mark.parametrize("reg_lambda", [0.0, 0.7])
def test_lsm_multioutput_centers_each_target(solver, reg_lambda):
    """每个输出有不同偏置；和增广设计矩阵的独立求解结果一致。"""
    linear, solve = solver
    generator = torch.Generator().manual_seed(4)
    X = torch.randn(40, 3, generator=generator, dtype=torch.double) + 2
    weights = torch.randn(3, 2, generator=generator, dtype=torch.double)
    y = X @ weights + torch.tensor([20.0, -35.0], dtype=torch.double)
    model = solve(linear(3), X, y, reg_lambda=reg_lambda)

    design = torch.cat([X, torch.ones(40, 1, dtype=X.dtype)], dim=1)
    penalty = torch.diag(torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=X.dtype))
    augmented = torch.cat([design, math.sqrt(reg_lambda) * penalty], dim=0)
    targets = torch.cat([y, torch.zeros(4, 2, dtype=y.dtype)], dim=0)
    reference = torch.linalg.lstsq(augmented, targets, driver="gelsd").solution
    assert model.params["w"].shape == (3, 2)
    assert model.params["b"].shape == (2,)
    torch.testing.assert_close(model(X), design @ reference)
    torch.testing.assert_close(model(X).mean(0), y.mean(0))


def test_lsm_accepts_vector_single_output_labels(solver):
    linear, solve = solver
    X = torch.arange(6, dtype=torch.double).unsqueeze(1)
    y = 2 * X[:, 0] + 3
    model = solve(linear(1), X, y)
    assert model(X).shape == (6, 1)
    torch.testing.assert_close(model(X), y.unsqueeze(1))


def test_lsm_rank_deficient_features(solver):
    linear, solve = solver
    x = torch.arange(6, dtype=torch.double)
    X = torch.stack([x, x, torch.ones_like(x)], dim=1)
    y = torch.stack([2 * x + 7, -x - 3], dim=1)
    model = solve(linear(3), X, y)
    torch.testing.assert_close(model(X), y)
    assert torch.isfinite(model.params["w"]).all()


@pytest.mark.parametrize("bad_shape", [(5, 1), (6, 1, 1), (6, 0)])
def test_lsm_rejects_incompatible_labels(solver, bad_shape):
    linear, solve = solver
    with pytest.raises(ValueError, match="y 必须"):
        solve(linear(2), torch.ones(6, 2), torch.zeros(bad_shape))


def test_runnerv1_closed_form_and_save_load(tmp_path):
    torch.manual_seed(0)
    X = torch.linspace(-3, 3, 200, dtype=torch.double).unsqueeze(1)
    y = 2 * X + 1 + 0.1 * torch.randn_like(X)
    runner = RunnerV1(notebook["Linear"](1), notebook["optimizer_lsm"])
    runner.fit(X, y)
    assert abs(runner.model.params["w"].item() - 2) < 0.05
    assert abs(runner.model.params["b"].item() - 1) < 0.05
    expected = runner.predict(X)
    path = tmp_path / "linear.pt"
    runner.save(path)
    restored = RunnerV1(notebook["Linear"](1), notebook["optimizer_lsm"])
    restored.load(path)
    torch.testing.assert_close(restored.predict(X), expected)
    mse = lambda target, pred: (target - pred).square().mean()
    assert restored.evaluate(X, y, mse) == runner.evaluate(X, y, mse)
