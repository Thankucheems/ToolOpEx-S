# 冻结候选的新成对需求探针

8新schema family、96对、192题；模型在构造请求前冻结，非TEST，目标字段已给定。正负依赖，路由/专家种子不增加独立样本数。

首锚32次实际路由生成与缓存路径全文一致；数据SHA d90079824cf2406888aca6d4ffa225a76b51ca9493c18910c115c0542f9116ef。

|路由头|分类正确/192|启用字段|负例误启用/96|正例漏启用/96|
|---|---:|---:|---:|---:|
|contextual_20261208|138|138|48|6|
|contextual_20261209|133|143|53|6|
|contextual_20261210|136|140|50|6|

|模型/模式|总正确/192|正例/96|负例/96|双题均对/96|结构/192|对共享修复/损害|
|---|---:|---:|---:|---:|---:|---:|
|frozen_shared|134|38|96|38|169|—|
|no_prefix|143|47|96|47|174|—|
|pair_semantic_20261208/type_adapted|170|74|96|74|192|39/3|
|pair_semantic_20261208/contextual_20261208|166|70|96|70|188|35/3|
|pair_semantic_20261208/contextual_20261209|166|70|96|70|188|35/3|
|pair_semantic_20261208/contextual_20261210|166|70|96|70|188|35/3|
|pair_semantic_20261209/type_adapted|168|75|93|72|192|39/5|
|pair_semantic_20261209/contextual_20261208|164|71|93|68|188|35/5|
|pair_semantic_20261209/contextual_20261209|164|71|93|68|188|35/5|
|pair_semantic_20261209/contextual_20261210|164|71|93|68|188|35/5|
|pair_semantic_20261210/type_adapted|174|78|96|78|192|41/1|
|pair_semantic_20261210/contextual_20261208|170|74|96|74|188|37/1|
|pair_semantic_20261210/contextual_20261209|170|74|96|74|188|37/1|
|pair_semantic_20261210/contextual_20261210|170|74|96|74|188|37/1|
|pair_shared_20261208/type_adapted|167|71|96|71|192|37/4|
|pair_shared_20261208/contextual_20261208|163|67|96|67|188|33/4|
|pair_shared_20261208/contextual_20261209|163|67|96|67|188|33/4|
|pair_shared_20261208/contextual_20261210|163|67|96|67|188|33/4|
|pair_shared_20261209/type_adapted|168|72|96|72|185|38/4|
|pair_shared_20261209/contextual_20261208|164|68|96|68|181|34/4|
|pair_shared_20261209/contextual_20261209|164|68|96|68|181|34/4|
|pair_shared_20261209/contextual_20261210|164|68|96|68|181|34/4|
|pair_shared_20261210/type_adapted|166|70|96|70|192|37/5|
|pair_shared_20261210/contextual_20261208|162|66|96|66|188|33/5|
|pair_shared_20261210/contextual_20261209|162|66|96|66|188|33/5|
|pair_shared_20261210/contextual_20261210|162|66|96|66|188|33/5|
|pair_type_20261208/type_adapted|156|60|96|60|189|28/6|
|pair_type_20261208/contextual_20261208|155|59|96|59|186|25/4|
|pair_type_20261208/contextual_20261209|155|59|96|59|186|25/4|
|pair_type_20261208/contextual_20261210|155|59|96|59|186|25/4|
|pair_type_20261209/type_adapted|162|66|96|66|192|33/5|
|pair_type_20261209/contextual_20261208|158|62|96|62|188|29/5|
|pair_type_20261209/contextual_20261209|158|62|96|62|188|29/5|
|pair_type_20261209/contextual_20261210|158|62|96|62|188|29/5|
|pair_type_20261210/type_adapted|153|57|96|57|192|25/6|
|pair_type_20261210/contextual_20261208|150|54|96|54|188|22/6|
|pair_type_20261210/contextual_20261209|150|54|96|54|188|22/6|
|pair_type_20261210/contextual_20261210|150|54|96|54|188|22/6|

分profile、direct/distractor、正负、family及配对修复/损害见ANALYSIS.json。日期/百分比不在本轮范围，不能从本轮扩展相应泛化主张。
