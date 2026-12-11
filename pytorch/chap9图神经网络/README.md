# 第9章 图神经网络

[图神经网络.ipynb](图神经网络.ipynb)从Karate Club的节点分类出发，依次学习GCN、GraphSAGE、GAT、GIN，再扩展到链接预测、随机图回归、Cora节点分类和PROTEINS图分类。

基础部分依赖PyTorch、NumPy、NetworkX、Matplotlib和scikit-learn；Cora与PROTEINS实验还需要torch-geometric。依赖已列入[requirements.txt](../requirements.txt)。从本目录顺序运行，PyG首次下载数据后缓存在本章的 `data/` 中。

## 实验条件

- Karate Club：34个节点，以2个节点标签训练，评价其余32个节点；各模型运行5个种子、每个200回合。
- 链接预测：训练/验证/测试正边分为48/15/15条，按验证AUC选择快照；检查传消息的图和监督边之间的边界。
- 随机图回归：训练50回合，用于理解图级读出，不是分子数据集。
- Cora：采用公开标签划分，各模型训练200回合，只用验证标签选择回合。
- PROTEINS：按图分层划分，训练100回合；包含批图读出、验证选择、最终测试、混淆矩阵和ROC。

Notebook默认执行以上教学配置。运行时间随设备变化，修改回合数后应同时注明实验预算。

## 实现要点

- 检查邻接矩阵与边表的方向约定，以及自环、度归一化和偏置的放置。
- GraphSAGE的均值聚合示例与邻居采样是两件事；本章稠密实现没有因此自动获得大图采样能力。
- GAT的邻居掩码决定每个节点可关注的位置；GIN通过求和保留邻居重复次数的信息，配合MLP完成更新。
- 节点分类逐节点输出；图分类或回归需要按图汇聚，组批时不能混合不同图的节点。
- 切换PyG实现时逐项对照算子约定、图划分和实验设置，不能仅替换类名就认定实验等价。

## 测试

从仓库根目录运行：

```bash
python -m pytest pytorch/tests/test_chap9.py -q
```

## 快速运行

启动Jupyter前设置 `NNDL_QUICK_RUN=1`（PowerShell：`$env:NNDL_QUICK_RUN = '1'`；Bash：`export NNDL_QUICK_RUN=1`），然后在新内核中从头执行。Karate Club和Cora每模型训练5轮，Karate Club比较2个种子；链接预测5轮，随机图回归2轮。PROTEINS在原分层划分内部再抽取64/32/32张图并训练2轮，仍运行真实下载、验证选择、测试、混淆矩阵和ROC。Cora保留全图训练，t-SNE仅展示固定抽取的256个节点。

快速模式用于检查执行流程，其损失、准确率和曲线不能用于复现书中实验结论。生成的检查点和其他产物存放在本章 `.outputs/quick/`；已有完整实验检查点不会被覆盖。数据下载缓存仍共用，首次运行仍需准备数据。恢复默认配置时，先停止Jupyter服务，取消环境变量后重新启动，再从头运行Notebook（PowerShell：`Remove-Item Env:NNDL_QUICK_RUN`；Bash：`unset NNDL_QUICK_RUN`）。
