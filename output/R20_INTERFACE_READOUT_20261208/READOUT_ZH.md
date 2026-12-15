# 匹配接口训练：全部种子读出

所有分母144；未选最佳模型。A=单字段加目标指令，B=双字段上下文目标单前缀训练。

|接口|种子|组|single普通接口|局部composition|局部binding|
|---|---|---|---:|---:|---:|
|target_single|20261208|semantic|66|48|30|
|target_single|20261208|semantic+类型路线|—|42|1|
|target_single|20261208|shared|122|88|75|
|target_single|20261208|type|139|105|59|
|target_pair|20261208|semantic|139|133|122|
|target_pair|20261208|semantic+类型路线|—|135|122|
|target_pair|20261208|shared|105|127|67|
|target_pair|20261208|type|41|80|13|
|target_single|20261209|semantic|104|58|47|
|target_single|20261209|semantic+类型路线|—|54|1|
|target_single|20261209|shared|135|71|50|
|target_single|20261209|type|94|62|98|
|target_pair|20261209|semantic|123|128|134|
|target_pair|20261209|semantic+类型路线|—|129|126|
|target_pair|20261209|shared|135|123|105|
|target_pair|20261209|type|137|133|105|
|target_single|20261210|semantic|138|64|55|
|target_single|20261210|semantic+类型路线|—|52|13|
|target_single|20261210|shared|130|83|59|
|target_single|20261210|type|139|95|88|
|target_pair|20261210|semantic|136|128|128|
|target_pair|20261210|semantic+类型路线|—|129|128|
|target_pair|20261210|shared|134|125|85|
|target_pair|20261210|type|136|135|119|

B已见过双字段组合训练，不能称从单字段零样本组合；相同监督目标数不意味着相同输入token量。
CALIB采用各自训练接口，表内single故意保留普通完整调用接口；所有局部对照与R17一致。
冻结控制只对首个锚模型全文重放，其余模型核验同一基座来源，仅生成改变的学习路径，减少重复计算。
结果仍来自既有开发面板，训练种子不增加独立样本，原生迁移须另行检查。
