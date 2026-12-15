# R1_PILOT_20261207 配对诊断

DEV操作覆盖面板，不估计总体成绩；表中配对变化相对同checkpoint的shared_fields。

## S20270211_shared

|模式|n|旧semantic|v2 raw严格|v2 P1语义|修复/损害|输出变化|平均NLL|
|---|---:|---:|---:|---:|---:|---:|---:|
|A|4|3|3|3|0/0|1|0.1700|
|shared_fields|4|3|3|3|0/0|0|0.2142|
|soft|4|3|3|3|0/0|1|0.2221|
|gold_legacy|4|3|3|3|0/0|1|0.2370|

逐字段差异及query_id见ANALYSIS_V2.json；value NLL沿用历史token scope，可能包含逗号/边界token，不等同纯值语义。
