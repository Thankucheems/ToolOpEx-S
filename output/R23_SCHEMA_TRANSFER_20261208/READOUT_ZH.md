# 新真实schema上的合成操作值迁移

84题，13个新family，24个复用操作输入组；目标字段已给定，不是完整调用或API成功率。

|模型/种子|模式|正确/84|严格单键结构/84|截断|对冻结共享修复/损害|
|---|---|---:|---:|---:|---:|
|pair_semantic_20261208|planned|84|84|0|11/0|
|pair_semantic_20261208|type_route|84|84|0|11/0|
|pair_semantic_20261208|shared|73|82|0|0/0|
|pair_semantic_20261208|no_prefix|75|84|0|2/0|
|pair_semantic_20261209|planned|83|84|0|10/0|
|pair_semantic_20261209|type_route|83|84|0|10/0|
|pair_semantic_20261210|planned|82|84|0|9/0|
|pair_semantic_20261210|type_route|82|84|0|9/0|
|pair_shared_20261208|planned|76|84|0|7/4|
|pair_shared_20261209|planned|80|84|0|8/1|
|pair_shared_20261210|planned|75|84|0|6/4|
|pair_type_20261208|planned|80|84|0|8/1|
|pair_type_20261209|planned|80|84|0|8/1|
|pair_type_20261210|planned|78|84|0|6/1|
|joint_shared_20261208|planned|76|84|0|6/3|
|joint_shared_20261209|planned|80|84|0|8/1|
|joint_shared_20261210|planned|80|84|0|9/2|

copy/add/subtract/date/lowercase各16，percent仅4且来自一个family；分操作/分family计数见ANALYSIS.json，不能把总数当均衡六类独立样本。
semantic planned使用Oracle操作组；type_route只读目标schema类型。所有模型由此前CALIB合同确定，不按此probe挑选。
