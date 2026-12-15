# 冻结基座常量训练的反向数值复现边界

R32完整训练后，严格重现pilot前两步的审计失败。六对源代码、训练首批query、学习率、首批每例前向损失相同，gain匹配；但首梯度norm有小幅差异，第二步损失随之变化。未将断言简单放宽，完整差异保存在R32_SCOPE_TRAIN_20261208/INITIAL_UPDATE_DIVERGENCE.json。

R32_BACKWARD_REPEAT_20261208使用同一零残差、相同8条TRAIN首批、每次重设seed、不做optimizer，在GPU0/1各重复default和math路径4次。两卡默认SDPA均前向loss精确不变，但后三次反向gradient相对首次数值L2差2.14%–2.94%、19–30个坐标符号变化；math四次逐值一致。dropout=0。该干预支持默认attention反向数值非确定性这一来源，未精确区分默认选择的CUDA子后端。math前向loss0.126768，与默认0.124098也不同，因此不能把切换math看作完全保留原数值模型。

PyTorch 2.9的[确定性API](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html)提供可用时切换确定性实现、否则报错的机制；[复现说明](https://docs.pytorch.org/docs/2.9/notes/randomness.html)也说明仅固定seed不能消除所有平台/算子差异。本研究依据实际重复结果判断，不仅凭文档承诺。接续R32_DETERMINISTIC_REPEAT在CUDA初始化前设置CUBLAS_WORKSPACE_CONFIG=:4096:8并开启torch.use_deterministic_algorithms(True)，再在两卡重复default/math反向，检查是否保留默认前向且消除变化。

此前保存权重的推理全文回放仍是独立验证的事实。此前“不同训练顺序种子”的差异同时包含未受seed控制的反向数值噪声，不能称仅由顺序引起，也不能声称同seed训练权重逐值可复现。R32原36模型保留作为此设置下的重复实验，暂未选择LR或评新DEV；确定性对照用于明确结论的可复现范围，不删除负结果或按DEV选配置。

R32_DETERMINISTIC_REPEAT结果：两卡default/math各4次反向均逐值一致，完整gradient跨GPU也相等；default前向损失仍0.12409786085117958，保留原默认路径的首批前向数值。default确定性梯度norm467.2336730957031，math475.1652526855469。验收并不保证跨软件/硬件版本的通用逐值复现，只说明当前环境中的控制有效。

在查看新36模型CALIB成绩/选择LR和评DEV之前，决定用确定性设置重做完全相同的R32矩阵；数据、gain、顺序、两LR、三seed、最终CALIB选法不变。先R32_SCOPE_DET_PILOT六条件2步，再R32_SCOPE_DET全36条件。原结果保留，不覆盖。确定性full/pilot前两步将要求逐值相等，不能沿用近似容差。
