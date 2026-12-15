# 字段局部接口开发读出

严格单键完整JSON组装；任何字段结构失败均使整题失败。各题两次生成，非同推理成本。

|面板|条件|正确/144|结构可组装/144|字段值正确/288|联合生成参考|
|---|---|---:|---:|---:|---:|
|composition|all_planned|68|131|202|107|
|composition|target_planned|112|135|253|107|
|composition|all_shared|73|132|209|77|
|composition|target_shared|87|129|225|77|
|composition|no_prefix|85|132|222|83|
|binding|all_planned|94|127|238|91|
|binding|target_planned|111|126|255|91|
|binding|all_shared|78|124|222|57|
|binding|target_shared|67|107|211|57|
|binding|no_prefix|68|108|212|44|

“联合参考”来自R5/R9封存输出；局部接口改变任务分解、输出范围和生成次数，其总收益不能全归于专家。
target删除其他前缀也改变位置/长度；冻结接口没有专门训练。未修复表达式、额外键、缺键或说明文本。
