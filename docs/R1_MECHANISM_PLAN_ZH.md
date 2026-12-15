# R1：接口与专家作用诊断计划

2026-12-07正式授权后建立。没有性能准入门；下列检查用于保证实验处理变量真实有效。

## 独立实现与来源

新入口 `repo/opex/`，保留 `repo/operation_pyramid/` 的历史源码不改。通过直接装配模型、恢复原state_dict和复用核心items/objective/scoring，解除对旧父包部署工具的依赖。新远端目录为独立ToolOpEx_Codex_20261207；旧数据及权重只读引用并计算摘要。

调度仅一个project-wide文件锁下的supervisor，最多两个GPU worker队列；每队列显式单卡CUDA_VISIBLE_DEVICES。子进程阻塞wait，退出后原子写EXIT.json；订阅器用inotify和进程/文件锁退出事件等待，无定期GPU/日志查询。服务器Python无os.pidfd_open，文件锁通路已在pilot验收。R2起将运行源码复制到run/CODE，不受后续开发覆盖。

## 小检

CPU小模型：完整teacher/cache逐token对齐、与旧teacher对齐、专家干预改变logits、scale=0等于共享字段路径、masked前缀等于无前缀、最终copy混合分布受许可mask约束、原Q/V主干真正冻结。4项pytest已通过。

真实3B pilot：S20270211_shared FINAL，GPU1，4条固定DEV覆盖样本；A/shared_fields/soft/gold_legacy四格。前2条teacher/cache与旧teacher对比，第1条旧A生成完整文本重放，第1条各损失×模块梯度矩阵。记录BF16数值误差；旧teacher接口和A重放应保持一致，缓存误差单独报告。

DEV子集按query_id SHA256排序、六操作类round-robin选取，旨在覆盖机制，不能当作自然分布准确率估计。构建与选择只用DEV诊断数据，不读取TEST模型成绩。

## 正式诊断候选

小检通过后，四种子×两臂的现有FINAL检查点，在同一固定诊断面板上比较：A（无前缀）、共享字段状态、soft、predicted-hard、gold-legacy、gold-router、强制infer/inclusion/transform；必要时增加尺度0.25及零/masked前缀。原始分数、后置Oracle删除分数、值token NLL、路由实际gates、完整生成文本及成本同时保存。

强制专家会改变全体字段残差，属于请求级干预，不能直接当作单字段独立因果效应；后续按结果再做单字段替换与完整Oracle字段计划。以共享字段状态为专家增量基线，无前缀A作为另一接口对照。训练原标签与router标签分别命名，不暗中统一历史权重的训练含义。

## 新发现与验证边界

旧LoRA以普通Python列表保存原投影层，`trainable_parameters`遍历会漏冻结这些原Q/V权重。原权重不在优化器列表，因此这是多余梯度及状态管理风险，不代表旧实验更新了全部主干。新install先冻结整个模型再包装；CPU测试确认原投影requires_grad=False。旧checkpoint仍可原样恢复，实际输出一致性由pilot验证。

当前新engine是可训练的共同前向与诊断解码入口，尚未宣称完成Stage A/B新训练器、标签清理或评分v2。历史评分用明确legacy口径报告；不静默重定义既有成绩。
