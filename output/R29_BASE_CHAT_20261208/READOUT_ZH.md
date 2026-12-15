# 原始3B、旧LoRA与聊天模板对照

全部无前缀、无copy mixture。lora_raw复用旧缓存，其余使用官方多EOS停止集合；结束token另报，不能忽略这个解码边界差异。
裸模型关闭全部LoRA B后与安装模块前首提示next-token logits完全相同；各面板8条旧无前缀全文重放。

|面板/计划|模式|严格正确|提取后正确|可严格组装|截断字段|输入token倍率|
|---|---|---:|---:|---:|---:|---:|
|fresh/target|lora_raw|143/192|143|174|0|1.000|
|fresh/target|bare_raw|0/192|137|0|171|1.000|
|fresh/target|bare_chat|75/192|139|85|0|1.207|
|fresh/target|lora_chat|136/192|136|173|0|1.207|
|schema/target|lora_raw|75/84|75|84|0|1.000|
|schema/target|bare_raw|0/84|73|0|76|1.000|
|schema/target|bare_chat|31/84|68|42|0|1.169|
|schema/target|lora_chat|78/84|78|84|0|1.169|
|native/predicted|lora_raw|54/64|54|64|0|1.000|
|native/predicted|bare_raw|0/64|41|0|41|1.000|
|native/predicted|bare_chat|25/64|42|33|0|1.197|
|native/predicted|lora_chat|51/64|51|64|0|1.197|
|native/oracle|lora_raw|58/64|58|64|0|1.000|
|native/oracle|bare_raw|0/64|44|0|40|1.000|
|native/oracle|bare_chat|27/64|45|32|0|1.196|
|native/oracle|lora_chat|55/64|55|64|0|1.196|
|composition/target|lora_raw|85/144|85|132|0|1.000|
|composition/target|bare_raw|0/144|72|0|274|1.000|
|composition/target|bare_chat|77/144|77|131|0|1.219|
|composition/target|lora_chat|82/144|82|126|0|1.219|
|binding/target|lora_raw|68/144|68|108|0|1.000|
|binding/target|bare_raw|0/144|64|0|283|1.000|
|binding/target|bare_chat|69/144|69|111|0|1.312|
|binding/target|lora_chat|73/144|73|117|0|1.312|

## 新需求面板

|模式|严格正例/96|严格负例/96|严格成对/96|提取正例/96|提取负例/96|提取成对/96|
|---|---:|---:|---:|---:|---:|---:|
|lora_raw|47|96|47|47|96|47|
|bare_raw|0|0|0|48|89|43|
|bare_chat|17|58|17|43|96|43|
|lora_chat|40|96|40|40|96|40|

native固定旧预测键计划是值生成对照，不代表裸模型端到端系统；Oracle仅诊断。严格与固定提取分数分开报告，字段变化、停止token和成本见ANALYSIS.json。所有结果为开发证据。
