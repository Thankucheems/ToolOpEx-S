# 局部接口的强共享与内容控制

dense的all/target复用R10封存输出，other_experts_off为本轮新干预；常量模型由R11 CALIB选择。

|面板|适配器|前缀条件|正确/144|可组装/144|字段正确/288|
|---|---|---|---:|---:|---:|
|composition|dense|all_planned|68|131|202|
|composition|dense|other_experts_off|95|135|235|
|composition|dense|target_planned|112|135|253|
|composition|semantic|all_planned|90|138|226|
|composition|semantic|other_experts_off|92|117|231|
|composition|semantic|target_planned|117|135|258|
|composition|shared|all_planned|58|110|188|
|composition|shared|other_experts_off|99|144|239|
|composition|shared|target_planned|112|144|254|
|composition|shuffled|all_planned|67|136|196|
|composition|shuffled|other_experts_off|99|134|237|
|composition|shuffled|target_planned|104|135|242|
|binding|dense|all_planned|94|127|238|
|binding|dense|other_experts_off|113|131|257|
|binding|dense|target_planned|111|126|255|
|binding|semantic|all_planned|104|141|248|
|binding|semantic|other_experts_off|66|72|196|
|binding|semantic|target_planned|135|144|279|
|binding|shared|all_planned|51|144|192|
|binding|shared|other_experts_off|87|142|230|
|binding|shared|target_planned|111|142|254|
|binding|shuffled|all_planned|51|143|183|
|binding|shuffled|other_experts_off|89|138|233|
|binding|shuffled|target_planned|94|137|238|

other_experts_off保留全部共享字段状态、token数量和位置，只删除非目标残差；target同时移除非目标token。
生成达上限次数见ANALYSIS.json；例如语义常量binding的other_off有72个value_0复制字段发生重复文本并达128 token上限。
语义常量9216参数、共享常量3072参数，尚非等参数比较；重复DEV面板与单训练顺序仅提供探索证据。
