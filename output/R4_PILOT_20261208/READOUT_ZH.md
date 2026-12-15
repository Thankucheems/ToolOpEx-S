# R4_PILOT_20261208 匹配训练读出

固定共有模型，只训练三个专家；Oracle原语路由、单字段受控语料。
family_id是名字/字段身份组，不代表语义领域OOD；DEV用于探索。

## schema

|模式|n|类型严格|数值语义|
|---|---:|---:|---:|
|initial_shared|12|9|9|
|planned|12|10|10|
|shared|12|9|9|
|swapped|12|9|9|
|no_prefix|12|9|9|

相对初始共享路径修复1、损害0。冻结对照输出无变化。

## evidence

|模式|n|类型严格|数值语义|
|---|---:|---:|---:|
|initial_shared|12|9|9|
|planned|12|5|5|
|shared|12|9|9|
|swapped|12|6|6|
|no_prefix|12|9|9|

相对初始共享路径修复1、损害5。冻结对照输出无变化。

两臂初始完整输出与训练顺序一致。最终配对：{"schema_only": 5, "both_correct": 5, "both_wrong": 2}
