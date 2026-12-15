# R4_INPUT_MATCHED_20261208 匹配训练读出

固定共有模型，只训练三个专家；Oracle原语路由、单字段受控语料。
family_id是名字/字段身份组，不代表语义领域OOD；DEV用于探索。

## schema

|模式|n|类型严格|数值语义|
|---|---:|---:|---:|
|initial_shared|144|95|95|
|planned|144|136|136|
|shared|144|95|95|
|swapped|144|104|104|
|no_prefix|144|97|97|

相对初始共享路径修复42、损害1。冻结对照输出无变化。

## evidence

|模式|n|类型严格|数值语义|
|---|---:|---:|---:|
|initial_shared|144|95|95|
|planned|144|138|138|
|shared|144|95|95|
|swapped|144|82|82|
|no_prefix|144|97|97|

相对初始共享路径修复45、损害2。冻结对照输出无变化。

两臂初始完整输出与训练顺序一致。最终配对：{"both_correct": 134, "evidence_only": 4, "both_wrong": 4, "schema_only": 2}
