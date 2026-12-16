# ToolOpEx-S

ToolOpEx-S 研究单次工具调用中的参数生成。给定一项工具及用户请求，模型连续生成完整的 JSON 参数对象。当前阶段要检验两个问题。字段条件专家能否比共享 LoRA 更好地处理未见工具？显式的操作监督能否帮助模型把已有能力组合起来？

## 从哪里开始

- [第一阶段执行协议](docs/TOOLOPEX_V2_PHASE1_PROTOCOL_ZH.md)定义任务、比较方法、数据隔离和机制检验。
- [截至 006 的审查材料](docs/TOOLOPEX_V2_PHASE1_REVIEW_005_ZH.md)列出十个候选的校准结果、逐题修复和损害。[长期记录](docs/RESEARCH_CONTINUITY_ZH.md)解释各次方法调整。
- [核心实现](repo/opex_v2)包含输入序列化、因果路由、训练、生成与评分。[工程脚本](tools/opex_v2)负责语料、验收、运行和登记。[测试](tests/opex_v2)覆盖前缀状态、蓝图、路由和重启等行为。

## 当前证据

截至 2026-12-16，Augmented 配方首轮已完成 10/30 个候选。只比较了一个种子的受约束校准生成。显式与隐式分支的分数差随学习率变号。尚未完成跨种子选点、独立确认与功能归因。欢迎在 Issues 中提出反例或可复核的改动，尽量附上面板、样本 ID、模型条件和期望行为。

## 公开范围

[自制训练集](data/TOOLOPEX_V2/v1/synthetic/TRAIN)含 16,000 条记录。[自制评测面板](data/TOOLOPEX_V2/v1/evaluation)公开了题目、标签和来源分组，包括 CONFIRM。该名称表示原实验指定的留出分区。**题目与答案现已公开**，后续使用时请说明是否接触过该分区，不要将其并入训练或调参数据。协议与历史文档中关于封存的描述记录了研究当时的执行安排。

[运行记录](output)保留可分享的逐题预测、统计、失败回执和候选登记。历史实验与 V2 分开编号。原始 xLAM 和 BFCL 数据、原生 TEST、可还原第三方输入的 token、部分工具定义和原始提示未随仓库分发。服务器、用户标识及部分日志字段已脱敏。原始权重、训练检查点、压缩包和本机依赖未上传。请从各自来源取得外部依赖。

部分历史证据链接和冻结哈希指向完整本地原档。公开副本不足以直接重放全部训练或通过原档的字节级校验。远端运行脚本中的主机和端口为占位符，使用前请在本机配置，勿提交凭据。

## 本地检查

以下命令从仓库根目录执行，使用 Python 3.11 和已安装 pytest、tokenizers 的环境。涉及原模型 tokenizer 的用例在资源缺失时会跳过。

```sh
python -m pytest -q tests/opex_v2/test_corpus.py tests/opex_v2/test_blueprints.py tests/opex_v2/test_prefix.py
```

完整模型实验使用 Llama-3.2-3B-Instruct。训练环境、修订和资源记录见 [P0 环境](output/V2_P0_20261213/ENV_SYSTEM.json)与[实验合同](data/TOOLOPEX_V2/v1/contracts)。
