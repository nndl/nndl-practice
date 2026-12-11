# PyTorch 实现

这里是《神经网络与深度学习：案例与实践》10个章节的配套代码，使用PyTorch。你可以一边阅读讲解，一边运行代码、查看图表，再修改参数观察结果。

各章入口见[仓库根README的章节目录](../README.md#章节目录)。第一次使用，建议从第1章开始；它不需要下载数据，也不需要独立显卡。

## 安装

下面的命令都在仓库根目录 `nndl-practice` 中执行。请先在终端进入这个文件夹。

### 环境要求

| 需要准备什么 | 建议 |
|---|---|
| Python | 64位，3.11或更高版本；优先使用3.11或3.12 |
| PyTorch | 2.7或更高版本，是运行和训练神经网络的主要工具 |
| torchvision | 0.22或更高版本，需要与所选PyTorch版本匹配；用于图像数据和模型 |
| 电脑 | 入门示例可用CPU。图像、文本模型的训练较慢，可以先用下面的快速模式 |

如果使用其他Python版本，安装前请确认PyTorch等软件支持该版本。所需软件已列在[`requirements.txt`](requirements.txt)中，后面的命令会一起安装。

**1. 为本项目创建一个独立的Python环境。**

这样可以把本书用到的软件与其他项目分开，减少版本冲突。先运行：

```bash
python -m venv .venv
```

然后根据系统启用这个环境：

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
```

macOS或Linux：

```bash
source .venv/bin/activate
```

**2. 安装PyTorch和其他软件。**

下面是Windows/Linux上使用CPU的安装方式：

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r pytorch/requirements.txt
```

macOS用户或希望使用NVIDIA显卡的用户，请在[PyTorch官方安装页](https://pytorch.org/get-started/locally/)选择自己的系统和运行方式，用页面给出的命令替换中间那条安装命令，再安装本项目所需的其他软件。使用NVIDIA显卡时，还需要安装与所选版本兼容的显卡驱动。

如果想采用我们在Windows、Python 3.12、CPU上检查过的一组软件版本，可参照[`requirements-tested.txt`](requirements-tested.txt)中的安装说明。它能帮助对齐主要软件版本，但不保证不同系统得到完全相同的运行环境。

## 跑通一个章节

本项目的`.ipynb`文件叫作Notebook，可以在同一页面中阅读文字、运行代码和查看结果。代码被分成多个小块，称为“单元格”。

在刚才的终端中运行：

```bash
python -m jupyter notebook "pytorch/chap1实践基础/实践基础.ipynb"
```

浏览器打开后，从第一个代码单元格开始，按 **Shift+Enter** 依次运行，也可以使用菜单中的“运行所有单元格”。后面的代码经常要用到前面定义的变量，因此初次学习时请从头按顺序运行。

Notebook背后实际运行代码的Python进程叫作“内核”。它会记住已经运行过的变量；如果改了前面的数据或模型定义，建议选择“重启内核并运行所有单元格”，让后面的结果也随之更新。

后续章节从[章节目录](../README.md#章节目录)进入，先看该章README。第10章下篇需要读取上篇保存的模型，请先完成上篇。

<details>
<summary>可选：不用浏览器，直接在命令行执行第1章</summary>

```bash
python -m jupyter nbconvert --to notebook --execute "pytorch/chap1实践基础/实践基础.ipynb" --output=chap1-executed --output-dir=.outputs --ExecutePreprocessor.timeout=600
```

这条命令从头执行所有单元格，将带有运行结果的Notebook保存为仓库根目录下的`.outputs/chap1-executed.ipynb`，原Notebook保留。最后的`600`表示每个单元格最多等待600秒；运行较长训练时需要增大这个数值。

运行中生成的数据和模型仍按章节代码指定的位置保存。如果希望这些文件也放在单独的工作目录中，可使用下方的“顺序执行检查”脚本。

</details>

## 数据准备

只需准备正在学习的章节所用数据。快速模式仍需要这些数据。

| 章节 | 第一次运行时需要做什么 |
|---|---|
| 第1、3、4章 | 无需单独下载；使用程序生成的数据或软件自带的鸢尾花数据 |
| 第2章下 | 代码会下载加州房价数据，之后复用本地保存的数据 |
| 第5、7章 | 代码会下载手写数字MNIST；第5章还使用CIFAR-10图像。数据保存在`~/.cache/torch_data`，其中`~`是用户主目录 |
| 第6章上 | 代码会生成数字序列，默认写入本章的`datasets/` |
| 第6章下、第8章上 | 先运行下方的IMDB命令，数据写入`pytorch/datasets/imdb/` |
| 第8章下 | 先运行下方的LCQMC、BERT字表命令，文件写入`pytorch/datasets/` |
| 第9章 | 代码会下载Cora、PROTEINS图数据，保存在本章的`data/` |
| 第10章 | 上篇首次运行时下载文本，保存为本章的`tinyshakespeare.txt`；下篇使用上篇保存的模型 |

在仓库根目录执行所需的命令：

```bash
# 第6章下、第8章上
python pytorch/datasets/download.py --only=imdb

# 第8章下
python pytorch/datasets/download.py --only=lcqmc,bert_vocab
```

下载脚本会检查所需文件，发现缺失或损坏时重新准备。下载失败会显示错误并停止；处理好网络问题后可以重新运行。数据来源、训练与测试数据的划分方式见[`datasets/README.md`](datasets/README.md)。

## 快速模式与顺序执行检查

第5—10章有些实验需要训练较长时间。第一次运行时，可以开启快速模式：它会减少样本数、训练轮数或参数更新次数，帮助你先检查数据读取、训练和模型保存等步骤是否能运行。

快速模式的训练量很小，得到的准确率和生成文本不用于复现书中的实验成绩。例如，第7章四组正则化实验各从50,000次更新减少到500次；第10章上篇只更新20次，下篇的两个训练阶段各更新10次。

**在启动Jupyter之前设置开关。**

Windows PowerShell：

```powershell
$env:NNDL_QUICK_RUN = '1'
python -m jupyter notebook
```

macOS或Linux：

```bash
export NNDL_QUICK_RUN=1
python -m jupyter notebook
```

如果Jupyter已经在运行，请先在启动它的终端按Ctrl+C停止服务，再设置开关并重新启动。打开Notebook后，重启内核，从头运行。

快速模式生成的文件单独保存：

- 第5—9章：各章的`.outputs/quick/`。
- 第10章：本章的`models/quick/`。上下篇要使用相同模式，才能读取对应模型。
- 默认模式下，第5—9章仍使用章节代码中指定的原路径；第10章的模型直接保存在该章目录下。

准备运行默认实验时，先停止Jupyter，再关闭开关并重新启动。PowerShell使用`Remove-Item Env:NNDL_QUICK_RUN`，macOS/Linux使用`unset NNDL_QUICK_RUN`。关闭后恢复各Notebook的默认设置；部分章节还提供`full_run`等选项，更大规模的实验请按章内说明开启。

**可选：让脚本自动从头检查Notebook。**

```bash
# 先检查无需下载数据的第1章
python pytorch/scripts/smoke_notebooks.py --chapters 1

# 准备好数据后，检查全部章节
python pytorch/scripts/smoke_notebooks.py --chapters all
```

脚本会启用快速模式，为每份Notebook启动新的内核，并在单独的工作副本中顺序运行。结果保存在仓库的`.outputs/smoke/`下，包括带输出的Notebook、工作副本和记录成功或失败的`summary.json`。选择部分章节、调整等待时间等用法见[脚本说明](scripts/README.md)。

## 遇到问题

| 现象 | 先检查什么 |
|---|---|
| 提示找不到已经安装的模块 | Notebook可能用了另一个Python环境；按下方方法选择内核 |
| 提示找不到`nndl` | 按本页命令打开仓库中的Notebook，不要只把单个`.ipynb`文件移到其他目录 |
| 提示缺少IMDB、LCQMC或字表 | 先完成上面的数据准备，再从头运行Notebook |
| 第10章下篇找不到模型 | 先完成上篇，并确认上下篇都使用快速模式，或都使用默认模式 |
| 训练很久没有结束 | 先检查代码单元格是否仍在运行；初次使用可切换到快速模式，数据首次下载也可能耗时 |
| PowerShell不允许启用`.venv` | 可以在后续命令中用`.venv\Scripts\python.exe`替换开头的`python`，直接使用项目环境 |

如果安装的软件与Notebook的内核不一致，在已启用项目环境的终端运行：

```bash
python -m ipykernel install --user --name nndl-practice --display-name "Python (nndl-practice)"
```

然后在Notebook的内核菜单中选择 **Python (nndl-practice)**，重新运行。

## 跑测试

如果修改了代码，可以运行项目附带的检查，帮助发现计算结果、梯度、模型保存和数据读取等方面的问题：

```bash
python -m pytest pytorch/tests/ -v
```

测试代码放在[`tests/`](tests/)中。数据准备相关的测试使用本地小文件，不需要联网。复现书中的训练结果仍需按各Notebook的设置完成实验。

## 代码组织

| 位置 | 用途 |
|---|---|
| `chap1…/`至`chap10…/` | 按章阅读的Notebook和使用说明 |
| `nndl/` | 多个章节会重复用到的函数、模型和训练代码 |
| `datasets/` | 部分数据的下载脚本和存放位置 |
| `tests/` | 检查代码是否符合预期 |
| `scripts/` | 从头执行Notebook并保存检查结果 |

### 共享工具包 `nndl/`

章节第一次介绍一种方法时，通常会直接写出实现，方便逐行理解。后面的章节需要再次使用时，就从[`nndl/`](nndl/)中导入，例如`from nndl import RunnerV3`。初学时按章节顺序阅读即可，暂时不必逐个看完这个目录。

<details>
<summary>需要查找或修改公共代码时：模块与接口说明</summary>

| 模块 | 主要内容 | 首次出现 |
|---|---|---|
| `op` | 算子基类`Op` | 第1章 |
| `linear`、`optim` | `Linear`、`optimizer_lsm`、`SimpleBatchGD` | 第2章 |
| `activation`、`classify`、`loss`、`metric` | `logistic`/`softmax`、`Model_LR`/`Model_SR`、交叉熵与均方误差、`accuracy` | 第3章 |
| `runner` | `RunnerV1`、`RunnerV2`、`RunnerV3`，逐步加入训练和模型选择功能 | 第1、3、4章 |
| `cnn` | `LeNet5`、`PlainBlock`、`ResBlock`、`Net` | 第5章 |
| `rnn` | `MySRN`、`MyLSTMModel` | 第6章 |
| `attention` | `AdditiveAttention`、`scaled_dot_attention`、`MultiHeadAttention`、`SinusoidalPE`、`TransformerBlock` | 第8章 |
| `text` | 词表、IMDB文本处理和批次补齐 | 第6、8章 |
| `llm` | NanoGPT、LoRA、文本采样和完整模型KV缓存 | 第10章 |
| `data` | Moon1000、Multi1000、DigitSum、Sentiment等数据生成方法 | 多章共用 |

`RunnerV3`的接口约定：

- `evaluate()`和`predict()`会关闭梯度计算，使用评价模式；结束后恢复调用前的模式。
- 训练损失和指标按样本数加权汇总；空数据会给出明确错误。
- 学习率历史记录该回合实际使用的学习率。
- `ReduceLROnPlateau`根据验证指标调整学习率，其`mode`要与`higher_is_better`一致；普通调度器每回合调用一次。
- 如果要在每次参数更新后调整学习率，使用章节中的自定义训练循环。进一步说明见[PyTorch调度器文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)。

</details>

## 与 Paddle 版的对应

两版的前8章主题对应，可以分别学习。PyTorch版的具体代码、实验设置和结果以本仓库为准。第9章图神经网络和第10章大语言模型与智能体为PyTorch版新增内容。

第一版印刷书的PaddlePaddle代码保留在[practice-in-paddle](https://github.com/nndl/practice-in-paddle)。
