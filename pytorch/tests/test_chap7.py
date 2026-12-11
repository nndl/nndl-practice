"""核验第7章 Notebook 中的手写优化器、初始化、规范化和正则化。"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nndl.mlp import LinearLayer
from nndl.op import Op
from nndl.optim import Optimizer
from notebook_utils import load_notebook_definitions


notebook = load_notebook_definitions(
    "chap7网络优化与正则化/网络优化与正则化.ipynb",
    {
        "OptimizedFunction", "train_f", "Adagrad", "RMSprop", "Momentum", "Adam",
        "MLP", "BatchNorm", "LayerNorm", "ReLU", "MLP_3L",
        "BinaryCrossEntropyWithLogits", "BatchGD", "Dropout", "MLP_3L_dropout",
    },
    {
        "torch": torch, "nn": nn, "F": F, "np": np, "Op": Op,
        "Optimizer": Optimizer, "LinearLayer": LinearLayer,
        "logistic": torch.sigmoid,
    },
)


@pytest.mark.parametrize("name", ["Adagrad", "RMSprop", "Momentum", "Adam"])
def test_handwritten_optimizer_matches_torch_multiple_steps(name):
    """多参数、多步和变号梯度同时覆盖状态累计及 Adam 的按步偏差修正。"""
    model = SimpleNamespace(
        params={
            "w": torch.tensor([1.2, -0.3], dtype=torch.double),
            "b": torch.tensor([0.7], dtype=torch.double),
        },
        grads={},
    )
    params = {key: nn.Parameter(value.clone()) for key, value in model.params.items()}
    if name == "Adagrad":
        manual = notebook[name](0.03, model, epsilon=1e-8)
        native = torch.optim.Adagrad(params.values(), lr=0.03, eps=1e-8)
    elif name == "RMSprop":
        manual = notebook[name](0.03, model, beta=0.9, epsilon=1e-8)
        native = torch.optim.RMSprop(params.values(), lr=0.03, alpha=0.9, eps=1e-8)
    elif name == "Momentum":
        manual = notebook[name](0.03, model, rho=0.8)
        native = torch.optim.SGD(params.values(), lr=0.03, momentum=0.8)
    else:
        manual = notebook[name](0.03, model, beta1=0.8, beta2=0.9, epsilon=1e-8)
        native = torch.optim.Adam(params.values(), lr=0.03, betas=(0.8, 0.9), eps=1e-8)

    for grad_w, grad_b in [
        ([0.5, -0.2], [0.4]), ([-0.1, 0.6], [-0.3]),
        ([0.0, 0.0], [0.0]), ([0.8, 0.1], [0.2]),
    ]:
        model.grads = {
            "w": torch.tensor(grad_w, dtype=torch.double),
            "b": torch.tensor(grad_b, dtype=torch.double),
        }
        for key, parameter in params.items():
            parameter.grad = model.grads[key].clone()
        manual.step()
        native.step()
        for key, parameter in params.items():
            torch.testing.assert_close(model.params[key], parameter)


def test_optimizer_trajectory_keeps_start_and_each_snapshot():
    start = torch.tensor([3.0, 4.0])
    original = start.clone()
    model = notebook["OptimizedFunction"](torch.tensor([1.0, 2.0]))
    optimizer = notebook["Momentum"](0.1, model, rho=0.5)
    trajectory, losses = notebook["train_f"](model, optimizer, start, epoch=4)
    torch.testing.assert_close(start, original)
    torch.testing.assert_close(trajectory[0], original)
    assert trajectory.shape == (5, 2)
    assert len(losses) == 5
    assert not torch.equal(trajectory[0], trajectory[-1])
    expected = (trajectory.square() * model.w).sum(1)
    torch.testing.assert_close(torch.tensor(losses), expected)


def test_notebook_initialization_controls_deep_activation_scale():
    """直接构造 Notebook 的 MLP，比较 He 尺度与过小的固定尺度。"""
    def activation_std(init_fn):
        torch.manual_seed(0)
        model = notebook["MLP"]([256] * 9, "normal", init_fn, nn.ReLU)
        with torch.no_grad():
            output = model(torch.randn(64, 256))
        return output.std().item()

    scaled = activation_std(lambda input_size, output_size: math.sqrt(2 / input_size))
    small = activation_std(lambda input_size, output_size: 0.02)
    assert 0.5 < scaled < 3.0
    assert small < scaled * 0.01


@pytest.mark.parametrize("shape", [(6, 3), (2, 3, 4, 5)])
def test_handwritten_batchnorm_matches_torch_outputs_gradients_and_buffers(shape):
    torch.manual_seed(2)
    manual = notebook["BatchNorm"](3, eps=1e-7, momentum=0.9, gamma=1.3, beta=-0.4).double()
    native_cls = nn.BatchNorm1d if len(shape) == 2 else nn.BatchNorm2d
    native = native_cls(3, eps=1e-7, momentum=0.1).double()
    with torch.no_grad():
        native.weight.fill_(1.3)
        native.bias.fill_(-0.4)

    for shift in (5.0, -2.0):
        X = (torch.randn(shape, dtype=torch.double) * 3 + shift).requires_grad_()
        reference_X = X.detach().clone().requires_grad_()
        actual = manual(X)
        expected = native(reference_X)
        torch.testing.assert_close(actual, expected)
        probe = torch.randn_like(actual)
        (actual * probe).sum().backward()
        (expected * probe).sum().backward()
        torch.testing.assert_close(X.grad, reference_X.grad)
        torch.testing.assert_close(manual.gamma.grad.flatten(), native.weight.grad)
        torch.testing.assert_close(manual.beta.grad.flatten(), native.bias.grad)
        torch.testing.assert_close(manual.moving_mean.flatten(), native.running_mean)
        torch.testing.assert_close(manual.moving_variance.flatten(), native.running_var)

    before = {key: value.clone() for key, value in manual.state_dict().items()}
    manual.eval()
    native.eval()
    X_eval = torch.randn(shape, dtype=torch.double)
    torch.testing.assert_close(manual(X_eval), native(X_eval))
    for key, value in manual.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert not manual.moving_mean.requires_grad
    assert not manual.moving_variance.requires_grad

    restored = notebook["BatchNorm"](3, eps=1e-7).double().eval()
    restored.load_state_dict(manual.state_dict())
    torch.testing.assert_close(restored(X_eval), manual(X_eval))


def test_handwritten_batchnorm_rejects_single_training_value():
    with pytest.raises(ValueError, match="more than one"):
        notebook["BatchNorm"](3)(torch.ones(1, 3))


@pytest.mark.parametrize("drop_rate", [0.0, 0.3, 0.9])
def test_handwritten_dropout_reuses_mask_and_preserves_expectation(drop_rate):
    torch.manual_seed(0)
    dropout = notebook["Dropout"](drop_rate)
    X = torch.ones(10000, dtype=torch.double)
    output = dropout(X)
    torch.testing.assert_close(X, torch.ones_like(X))
    expected = dropout.mask.to(X.dtype) / (1 - drop_rate)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(dropout.backward(torch.ones_like(X)), expected)
    assert abs(output.mean().item() - 1) < 0.06


def test_handwritten_dropout_model_bypasses_masks_in_evaluation():
    torch.manual_seed(5)
    base = notebook["MLP_3L"]([2, 5, 4, 1])
    torch.manual_seed(5)
    model = notebook["MLP_3L_dropout"]([2, 5, 4, 1], drop_rate=0.5)
    X = torch.randn(8, 2)
    model(X, "train")
    expected = base(X)
    torch.testing.assert_close(model(X, "dev"), expected)
    torch.testing.assert_close(model(X, "dev"), expected)
    upstream = torch.randn_like(expected)
    base.backward(upstream)
    model.backward(upstream)
    for manual_layer, base_layer in zip(model.layers, base.layers):
        if isinstance(manual_layer, LinearLayer):
            for key in manual_layer.grads:
                torch.testing.assert_close(manual_layer.grads[key], base_layer.grads[key])


def test_handwritten_l2_loss_matches_autograd_with_training_set_denominator():
    """小批量损失按 batch 平均，L2 项按完整训练集 N 缩放，且不惩罚偏置。"""
    torch.manual_seed(9)
    model = notebook["MLP_3L"]([2, 4, 3, 1])
    linear_layers = [layer for layer in model.layers if isinstance(layer, LinearLayer)]
    for layer in linear_layers:
        layer.params = {key: value.double() for key, value in layer.params.items()}
        layer.params["b"].fill_(0.3)
    X = torch.randn(5, 2, dtype=torch.double)
    y = (X[:, :1] > 0).double()
    coefficient, num_train = 0.7, 40
    loss_fn = notebook["BinaryCrossEntropyWithLogits"](model, coefficient, num_train)
    actual = loss_fn(model(X), y)
    loss_fn.backward()

    references = [
        {key: value.clone().requires_grad_() for key, value in layer.params.items()}
        for layer in linear_layers
    ]
    hidden = X
    for index, params in enumerate(references):
        hidden = hidden @ params["W"] + params["b"]
        if index < len(references) - 1:
            hidden = F.relu(hidden)
    expected = F.binary_cross_entropy_with_logits(hidden, y)
    expected = expected + coefficient / (2 * num_train) * sum(
        params["W"].square().sum() for params in references
    )
    expected.backward()
    torch.testing.assert_close(actual, expected)
    for layer, params in zip(linear_layers, references):
        for key in params:
            torch.testing.assert_close(layer.grads[key], params[key].grad)


def test_handwritten_l2_and_matching_weight_decay_have_identical_updates():
    torch.manual_seed(10)
    regularized = notebook["MLP_3L"]([2, 4, 3, 1])
    torch.manual_seed(10)
    decayed = notebook["MLP_3L"]([2, 4, 3, 1])
    X = torch.randn(7, 2)
    y = (X[:, :1] > 0).float()
    coefficient, num_train = 0.7, 40
    reg_loss = notebook["BinaryCrossEntropyWithLogits"](regularized, coefficient, num_train)
    decay_loss = notebook["BinaryCrossEntropyWithLogits"](decayed, 0.0, num_train)
    reg_optimizer = notebook["BatchGD"](0.1, regularized, weight_decay=0.0)
    decay_optimizer = notebook["BatchGD"](0.1, decayed, weight_decay=coefficient / num_train)
    for _ in range(4):
        for model, loss_fn, optimizer in [
            (regularized, reg_loss, reg_optimizer), (decayed, decay_loss, decay_optimizer)
        ]:
            loss_fn(model(X), y)
            loss_fn.backward()
            optimizer.step()
        for reg_layer, decay_layer in zip(regularized.layers, decayed.layers):
            if isinstance(reg_layer, LinearLayer):
                for key in reg_layer.params:
                    torch.testing.assert_close(reg_layer.params[key], decay_layer.params[key])
