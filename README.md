# 神经网络与深度学习：案例与实践（第二版）

邱锡鹏著 · **边学原理，边写代码，用 PyTorch 亲手训练神经网络**

[本书介绍](https://nndl.ai/nndl-practice/) · [下载 PDF](https://github.com/nndl/nndl-practice/releases/download/book-pdf/nndl-practice.pdf) · [快速开始](#快速开始) · [章节目录](#章节目录) · [勘误与建议](https://github.com/nndl/nndl-practice/issues)

<table>
  <tr>
    <td width="30%" align="center" valign="top">
      <img src="assets/covers/nndl-practice-cover.webp" alt="《神经网络与深度学习：案例与实践（第二版）》封面" width="160">
    </td>
    <td width="70%" valign="top">
      <h3>第二版 · PyTorch 配套代码</h3>
      <p>一个模型是怎样从数据中学会预测的？这本书从简单的房价预测和分类任务开始，带你一步步写出、训练和评价神经网络，再尝试图像识别、文本分类和语言模型。</p>
      <p>这里是全书 10 章的配套代码。每章都有可以边读边运行的 Notebook：先看一个小例子，再动手实现算法，最后把它用到具体任务中。</p>
      <p><strong>适合读者：</strong>有 Python 基础，想通过动手练习学习深度学习的学生与工程师。需要了解更多原理时，可以搭配理论书阅读。</p>
      <p><strong>当前状态：</strong>第二版正在准备出版，书稿 PDF 和配套代码会继续更新。</p>
    </td>
  </tr>
</table>

## 快速开始

先从第 1 章开始：它不需要下载数据，也不需要显卡。准备好 64 位 Python 3.11 或更新版本；下面的命令会安装 PyTorch 和运行代码所需的其他软件包。

**第一步：下载代码，创建本书专用的 Python 环境。** 这个环境用来存放本书需要的软件包，减少与其他项目互相影响。

```bash
git clone https://github.com/nndl/nndl-practice.git
cd nndl-practice
python -m venv .venv
```

进入这个环境，按自己的系统选择一条命令：

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

**第二步：安装 PyTorch 和其他软件包。** Windows / Linux 用户可以先装 CPU 版本：

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

macOS 用户或希望使用 NVIDIA 显卡的用户，请在 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应系统的命令。随后安装其余软件包：

```bash
python -m pip install -r pytorch/requirements.txt
```

**第三步：打开第 1 章。** 后续命令都在下载得到的 `nndl-practice` 目录中运行：

```bash
python -m jupyter notebook "pytorch/chap1实践基础/实践基础.ipynb"
```

Notebook 是把讲解、代码和运行结果放在一起的编程笔记，文件名以 `.ipynb` 结尾。打开后，从第一段代码开始，按 **Shift + Enter** 逐段运行；后面的代码通常会用到前面定义的变量。

第 5—10 章训练时间较长，可以先用 [快速模式](pytorch/README.md#快速模式与顺序执行检查) 跑通流程，再尝试完整实验。第 6、8 章还需要提前下载文本数据，具体命令见 [数据准备说明](pytorch/README.md#数据准备)。安装或运行遇到问题时，可查阅 [详细使用说明](pytorch/README.md)。

## 先从哪里开始

| 你的目标 | 建议路径 |
|---|---|
| 第一次使用 PyTorch | 第 1 章 → 第 2 章 → 第 4 章 |
| 系统学习深度学习实践 | 按第 1—10 章顺序学习 |
| 计算机视觉 | 第 1 章 → 第 4 章 → 第 5 章 → 第 7 章 |
| 序列建模与 Transformer | 第 1 章 → 第 4 章 → 第 6 章 → 第 8 章 |
| 大语言模型与智能体 | 第 8 章 → 第 10 章；基础薄弱时先补第 1、4 章 |
| 图神经网络 | 第 1 章 → 第 4 章 → 第 9 章 |

## 章节目录

| 章 | 主题与代码入口 | 你会动手做什么 |
|---|---|---|
| 1 | [实践基础](pytorch/chap1实践基础/) | 创建和计算张量，让 PyTorch 自动求梯度，训练一个小网络 |
| 2 | [机器学习概述](pytorch/chap2机器学习概述/) | 拟合曲线、预测房价，观察模型在新数据上的表现 |
| 3 | [线性模型](pytorch/chap3线性模型/) | 从零实现二分类和多分类，用测量数据判断花的种类 |
| 4 | [前馈神经网络](pytorch/chap4前馈神经网络/) | 搭建多层网络，对照手算梯度与自动求导，完成分类任务 |
| 5 | [卷积神经网络](pytorch/chap5卷积神经网络/) | 实现卷积和汇聚，用 LeNet、残差网络识别图像 |
| 6 | [循环神经网络](pytorch/chap6循环神经网络/) | 用 SRN、LSTM 处理数字序列，判断影评的情感 |
| 7 | [网络优化与正则化](pytorch/chap7网络优化与正则化/) | 比较学习率、初始化和优化器，尝试减少过拟合 |
| 8 | [注意力机制](pytorch/chap8注意力机制/) | 给文本分类模型加入注意力，用 Transformer 判断两个句子是否意思相近 |
| 9 | [图神经网络](pytorch/chap9图神经网络/) | 在节点和边组成的数据上学习，完成节点分类、链接预测和图分类 |
| 10 | [大语言模型与智能体](pytorch/chap10大语言模型与智能体/) | 训练小型语言模型、尝试微调，再用模拟例子了解工具调用和检索问答 |

点击章名即可找到对应的 Notebook 和运行说明。有上、下篇的章节，按上篇、下篇的顺序学习。

## 从 Notebook 到可复用代码

学习时，你会多次用到训练、评价和保存模型的代码。本书把这些重复步骤逐渐整理成 `Runner`，让后面的实验更容易编写：

| 代码 | 帮你完成的事情 |
|---|---|
| `RunnerV1` | 求出线性模型的参数，做预测并保存结果 |
| `RunnerV2` | 反复更新参数，用验证数据挑选表现更好的模型 |
| `RunnerV3` | 分批读取数据、训练模型，记录损失和评价结果 |

三个版本的功能是逐步增加的，可以沿着下面的顺序理解：

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 24, "rankSpacing": 24}}}%%
flowchart LR
    V1["RunnerV1<br/>第1章末—第2章<br/>求解器直接求参数<br/>预测、评价与保存"]
    V2["RunnerV2<br/>第3章<br/>全量训练，手写梯度<br/>验证集挑选最佳模型"]
    V3["RunnerV3<br/>第4章起<br/>分批训练，自动求导<br/>可选 GPU、调度与早停"]

    V1 -->|加入<br/>训练循环| V2
    V2 -->|分批训练<br/>自动求导| V3

    classDef basic fill:#FFF2D9,stroke:#C9953D,color:#333;
    classDef training fill:#E7F2ED,stroke:#5C987D,color:#333;
    classDef advanced fill:#E8EFFA,stroke:#6488BA,color:#333;
    class V1 basic;
    class V2 training;
    class V3 advanced;
```

图中的箭头表示功能演进；代码中的三个类各自独立实现，没有继承关系。`RunnerV2` 会完成指定的训练轮次，`RunnerV3` 还可以设置提前停止：如果验证结果连续多次没有改善，就结束训练。

算法第一次出现时，Notebook 会展示它的实现。后面的章节可以从 [`pytorch/nndl/`](pytorch/nndl/) 导入已经写好的代码，继续完成新实验。看到 `from nndl import ...` 时，就可以在这个目录中找到对应实现。

### RunnerV3 内部怎样训练？

下面展示共享代码中 [`RunnerV3.fit()`](pytorch/nndl/runner.py) 的主要流程。一轮训练（epoch）会把训练数据完整读一遍；数据分成多个小批次（batch），每处理一批就更新一次模型参数。

图中①包含一整轮的批次循环，底部“回到①”表示开始下一轮训练。

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 24, "rankSpacing": 24}}}%%
flowchart TD
    Train["① 分批训练 · train_loader<br/>取一批 → 前向 → 计算损失<br/>反向传播 → 更新参数<br/>遍历完本轮，记录损失"]
    Train -->|有验证集| Validation
    Train -->|无验证集| Schedule["③ 按需调整学习率"]
    Validation --> Schedule
    Schedule --> Stop{"轮数已满<br/>或触发早停？"}
    Stop -->|否| Next([下一轮，回到①])
    Stop -->|是| Finish([训练结束])

    subgraph Validation["② 验证与保存"]
        direction LR
        Validate["遍历 dev_loader<br/>只评价，不更新参数<br/>记录验证损失和指标"]
        Best["改善：更新最佳记录<br/>计数归零<br/>有 best_path 才保存<br/>未改善：计数加一"]
        Validate --> Best
    end

    classDef training fill:#E7F2ED,stroke:#5C987D,color:#333;
    classDef validation fill:#E8EFFA,stroke:#6488BA,color:#333;
    classDef checkpoint fill:#FFF2D9,stroke:#C9953D,color:#333;
    class Train training;
    class Validate validation;
    class Best checkpoint;
    style Validation fill:#F8FAFC,stroke:#CBD5E1,color:#333;
```

- **训练负责更新参数，验证负责检查效果。** 验证数据不会参与梯度计算；未提供 `metric_fn` 时，就用验证损失衡量效果，越小越好。
- **保存最佳模型需要同时提供 `dev_loader` 和 `best_path`。** 每当验证指标变好，就把当前模型权重保存到该路径。没有验证集时，只训练和记录训练损失。
- **提前停止需要设置 `patience`。** 连续这么多轮验证指标没有改善，就结束训练；没有验证集时，提前停止不生效。
- **训练结束后，内存中保留最后一轮的模型。** 如果训练时保存了最佳模型，之后可用 `runner.load(best_path)` 加载，再调用 `evaluate()` 或 `predict()`。

## 测试与复现

如果想检查软件是否装好、关键计算是否符合预期，可以运行仓库自带的测试。这一步是可选的，也可以直接开始阅读 Notebook。

```bash
python -m pytest pytorch/tests/ -v
```

只检查某一章时，指定它的测试文件即可，例如第 8 章：

```bash
python -m pytest pytorch/tests/test_chap8.py -v
```

如果想让程序自动把第 1 章从头运行一遍：

```bash
python pytorch/scripts/smoke_notebooks.py --chapters 1
```

把 `--chapters 1` 改成 `--chapters all`，就会依次运行全部章节。脚本会复制一份代码来运行，并为长训练章节开启快速模式，结果保存在 `.outputs/smoke/` 中。这种方式适合先检查运行流程；要比较模型效果，请按各章设置运行完整实验。更多用法见 [运行检查说明](pytorch/scripts/README.md)。

## 版本关系

| 内容 | 位置 | 说明 |
|---|---|---|
| 第二版 PyTorch 实现 | [`pytorch/`](pytorch/) | 当前学习请从这里开始，共 10 章 |
| 第一版 PaddlePaddle 实现 | [nndl/practice-in-paddle](https://github.com/nndl/practice-in-paddle) | 对应 2022 年出版的第一版，共 8 章 |
| 理论书第一版编程练习 | [`legacy/`](legacy/) | 原 `nndl/exercise` 内容，使用 NumPy 与早期 PyTorch，作为历史归档保留 |

本仓库由 `nndl/exercise` 更名而来，旧链接会由 GitHub 自动跳转到当前地址。

## 代码与书稿

仓库与书稿采用相同的十章结构。出版前两边都会继续修订，因此个别代码、输出或页码可能短期不同步；遇到差异时，请同时注明书稿日期、章节、Notebook 名称和具体单元格，便于核对。

## 勘误与建议

欢迎通过 [GitHub Issues](https://github.com/nndl/nndl-practice/issues) 提交代码问题、书稿勘误和改进建议。提交前请先搜索是否已有相同问题，并尽量提供：

- 章节与 Notebook 名称；
- Python、PyTorch 与操作系统版本；
- 运行到哪一步出错，以及完整的报错信息；
- 书稿问题对应的 PDF 页码及下载日期。

[查看已有反馈](https://github.com/nndl/nndl-practice/issues) · [提交新反馈](https://github.com/nndl/nndl-practice/issues/new)

## 系列资源

- [“神经网络与深度学习”系列主站](https://nndl.ai/)
- [理论书第二版与通识版](https://github.com/nndl/nndl)
- [《大模型与智能体》](https://github.com/nndl/llm-beginner)
- [第一版 PaddlePaddle 配套代码](https://github.com/nndl/practice-in-paddle)

<details>
<summary>仓库维护说明</summary>

- [`_meta.yml`](_meta.yml) 是主站书目卡片的数据源。
- 主站构建时由 [`nndl.github.io/scripts/aggregate-books.py`](https://github.com/nndl/nndl.github.io/blob/main/scripts/aggregate-books.py) 汇总各书元数据。

</details>
