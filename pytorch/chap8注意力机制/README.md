# 第8章 注意力机制

从各Notebook所在目录依次运行。先在PyTorch根目录执行：

```bash
python datasets/download.py --only=imdb,lcqmc,bert_vocab
```

- 上：真实IMDB上的BiLSTM加性、点积、多头自注意力。默认5,000/1,000/1,000条，64维，长度128，5回合；共同初始参数和批次顺序与第6章对齐。
- 下：字符Jaccard基线与从零训练的LCQMC Transformer；默认10,000/2,000/2,000条，1层、64维、4头、5回合。随后核验RoPE、MoE、SDPA及规范化位置。
- 每组模型保存独立的验证集最佳快照。表中成绩仅对应书稿记录的短程配置，不代表全量训练效果。
- 保留训练/验证/测试边界；字符词表复用BERT字表，不加载其预训练权重，也不等同于BERT分词。
- 注意力热图展示汇聚分配，不能直接作因果解释。掩码、位置偏移及框架接口对齐均有可运行检查。

## 快速运行

启动Jupyter前设置 `NNDL_QUICK_RUN=1`（PowerShell：`$env:NNDL_QUICK_RUN = '1'`；Bash：`export NNDL_QUICK_RUN=1`），然后在新内核中从头执行。上下篇均抽取128/64/64条训练/验证/测试样本，各训练2轮；IMDB最长64个词元，与第6章快速模式对齐。保留三种注意力、LCQMC基线及后续机制核验。

快速模式用于检查执行流程，其损失、准确率和曲线不能用于复现书中实验结论。生成的检查点和其他产物存放在本章 `.outputs/quick/`；已有完整实验检查点不会被覆盖。数据下载缓存仍共用，首次运行仍需准备数据。恢复默认配置时，先停止Jupyter服务，取消环境变量后重新启动，再从头运行Notebook（PowerShell：`Remove-Item Env:NNDL_QUICK_RUN`；Bash：`unset NNDL_QUICK_RUN`）。
