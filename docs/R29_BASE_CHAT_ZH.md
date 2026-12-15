# R29：原始3B、旧LoRA与聊天模板

当前“冻结基座”始终包含S20270211_shared旧LoRA；R28硬提示退化不能代表原始Llama-3.2-3B-Instruct能力。补2×2：裸3B/旧LoRA × raw任务文本/模型自带chat模板。全部无前缀、无专家残差、无copy mixture、无新训练。旧LoRA/raw主结果复用既有no_prefix缓存，每面板实际重放8个完整字段输出；另三条件新生成。

裸3B通过将全部q/v LoRA的B矩阵置零实现，底层原始权重不变；必须先在安装任何模块前保存原模型首提示next-token logits，再恢复旧checkpoint后关LoRA验证数值完全一致。恢复旧LoRA时拷贝保存的B，不能重新初始化或残留部分分支。A非零不影响B=0通路；实际一致性验收仍必需。

chat将同一原任务文本作为唯一user message，调用缓存tokenizer自带apply_chat_template(add_generation_prompt=True)，不另加系统劝导或R28文字提示。模板自带知识截止与日期头，date_string固定为07 Dec 2026保证复现；原任务内容不改，新增角色token/模板上下文是处理变量，token开销保存。

本地模型配置明确eos=[128001,128008,128009]，tokenizer eos为eot_id(128009)。旧引擎默认单128009停止保持不变，新增模式显式传模型配置停止集合，末结束token记录；不改变解码为采样，仍greedy。该差异会影响裸raw的自然终止，单独记录。模型配置/模板原文在output/R0_ENVIRONMENT/BASE_CHAT_CONTRACT.json。

五面板沿用R28：fresh192/schema84/native64/composition144/binding144，原字段计划和输出上限。原生预测计划来自旧基线，是值生成控制，不代表裸3B端到端完整调用系统；Oracle只诊断。严格单键组装为主，同时给固定JSON提取器的格式容错敏感性（仅提取单一目标键，不根据答案修复/填值），避免把chat围栏/解释误说成值能力缺失。保留原始输出与解析原因。

先CPU验证多停止token兼容性与LoRA开关，再各真实worker验收裸模型logits、旧字段重放。最多GPU0/1、一次核验后事件等待。全部条件报告，不按DEV择优模型或模板；结果指导下一轮基座匹配研究，不终审操作专家假说。
