# R4_GROUPING_20261208 对照读出

参照：R4_INPUT_MATCHED_20261208/evidence。固定初始输出/训练顺序/底座；受控Oracle路由任务。

## shared

可训练参数：9437184。

|模式|正确/总数|
|---|---:|
|planned|136/144|
|shared|95/144|
|swapped|95/144|
|no_prefix|97/144|

相对参照配对：{"both_correct": 134, "both_wrong": 4, "reference_only": 4, "new_only": 2}

## shuffled

可训练参数：28311552。

|模式|正确/总数|
|---|---:|
|planned|138/144|
|shared|95/144|
|swapped|113/144|
|no_prefix|97/144|

相对参照配对：{"both_correct": 134, "new_only": 4, "reference_only": 4, "both_wrong": 2}
