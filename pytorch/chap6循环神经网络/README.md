# 第6章 循环神经网络

| Notebook | 当前实验 |
|---|---|
| [上篇](循环神经网络-上.ipynb) | 手写SRN与LSTM、框架参数映射、延迟求和任务、时间梯度与梯度截断 |
| [下篇](循环神经网络-下.ipynb) | 真实IMDB影评分类：训练词表、变长批次、双向LSTM、平均汇聚与单句预测 |

上篇使用本地生成的数据。下篇运行前，在仓库根目录准备IMDB：

```bash
python pytorch/datasets/download.py --only=imdb
```

随后从各Notebook所在目录顺序运行。数据格式与下载来源见[数据说明](../datasets/README.md)。

## 实验条件

上篇要求网络读完整个序列后预测前两个数字的和，训练/验证/测试为300/500/500条，嵌入和隐状态为32维，训练200回合。默认先做长度10、种子0的对照，最后可开启36组重复实验。

下篇默认从IMDB抽取5,000/1,000/1,000条，使用64维表示，最长128个词元，训练5回合。训练与预测使用相同的分词、词表、未知词和截断规则；第8章在这一基线上比较注意力汇聚。

## 实现要点

- 手写SRN参数映射到 `nn.RNN` 时检查矩阵转置；LSTM还需检查门顺序和两份偏置。
- 梯度截断放在 `backward()` 之后、优化器更新之前，用于控制梯度范数。
- 变长序列先截断再补齐；`pack_padded_sequence` 接收CPU上的长度，跳过补齐位置。汇聚时同样排除补齐部分。
- 双向LSTM使用整段影评中的前后文，适用于全文已可见的分类场景；不要将该输入条件套到在线预测。
- 验证集用于选择模型，测试集用于最终评价；不能用训练准确率替代泛化表现。

## 测试

从仓库根目录运行：

```bash
python -m pytest pytorch/tests/test_chap6.py pytorch/tests/test_chap6_inputs.py pytorch/tests/test_text.py -q
```

## 快速运行

启动Jupyter前设置 `NNDL_QUICK_RUN=1`（PowerShell：`$env:NNDL_QUICK_RUN = '1'`；Bash：`export NNDL_QUICK_RUN=1`），然后在新内核中从头执行。上篇各长度生成100/100/100条数据，SRN/LSTM及梯度截断各训练2轮；额外运行2个长度、2个种子的小型比较。下篇抽取128/64/64条IMDB影评，最长64个词元，训练2轮。

快速模式用于检查执行流程，其损失、准确率和曲线不能用于复现书中实验结论。生成的检查点和其他产物存放在本章 `.outputs/quick/`；已有完整实验检查点不会被覆盖。数据下载缓存仍共用，首次运行仍需准备数据。恢复默认配置时，先停止Jupyter服务，取消环境变量后重新启动，再从头运行Notebook（PowerShell：`Remove-Item Env:NNDL_QUICK_RUN`；Bash：`unset NNDL_QUICK_RUN`）。
