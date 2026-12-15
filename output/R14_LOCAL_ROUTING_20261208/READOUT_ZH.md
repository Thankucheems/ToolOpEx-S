# 局部接口预测路由读出

Oracle逐字段全文与R12重放；两分类头预测与R7/R9一致。type_rule仅用schema类型，无复制bank。

|面板|路线|路由字段正确/288|JSON正确/144|结构可组装/144|相对已训练共享修复/损害|
|---|---|---:|---:|---:|---:|
|composition|oracle|288|117|135|12/7|
|composition|bag|246|118|138|12/6|
|composition|contextual|244|108|138|12/16|
|composition|type_rule|240|118|138|12/6|
|binding|oracle|288|135|144|27/3|
|binding|bag|144|99|141|18/30|
|binding|contextual|215|134|144|26/3|
|binding|type_rule|144|132|144|24/3|

类别命中与最终效用分别报告。type_rule只适用于该语料的number/string类型相关性；接近Oracle不证明操作意图识别成功。
contextual需要额外3B表示前向，bag和类型规则成本较低；提取秒数见ANALYSIS.json。开发面板重复组件，非确认实验。
