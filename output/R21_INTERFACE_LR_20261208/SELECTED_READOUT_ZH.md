# 跨种子CALIB选择后接口读出

所有分母144；每接口/分组三个种子共用同一所选学习率，不选种子。

|接口|种子|组|LR|single|局部组合|局部角色交换|
|---|---|---|---:|---:|---:|---:|
|target_single|20261208|semantic|3e-06|137|85|103|
|target_single|20261208|semantic+类型路线|3e-06|—|78|74|
|target_single|20261209|semantic|3e-06|134|95|111|
|target_single|20261209|semantic+类型路线|3e-06|—|86|82|
|target_single|20261210|semantic|3e-06|133|92|95|
|target_single|20261210|semantic+类型路线|3e-06|—|84|54|
|target_single|20261208|shared|3e-06|134|60|52|
|target_single|20261209|shared|3e-06|126|82|112|
|target_single|20261210|shared|3e-06|136|107|90|
|target_single|20261208|type|3e-06|128|87|43|
|target_single|20261209|type|3e-06|134|77|14|
|target_single|20261210|type|3e-06|138|77|83|
|target_pair|20261208|semantic|3e-05|139|133|122|
|target_pair|20261208|semantic+类型路线|3e-05|—|135|122|
|target_pair|20261209|semantic|3e-05|123|128|134|
|target_pair|20261209|semantic+类型路线|3e-05|—|129|126|
|target_pair|20261210|semantic|3e-05|136|128|128|
|target_pair|20261210|semantic+类型路线|3e-05|—|129|128|
|target_pair|20261208|shared|3e-05|105|127|67|
|target_pair|20261209|shared|3e-05|135|123|105|
|target_pair|20261210|shared|3e-05|134|125|85|
|target_pair|20261208|type|3e-06|135|127|109|
|target_pair|20261209|type|3e-06|132|130|112|
|target_pair|20261210|type|3e-06|133|131|108|

新增所选模型之外复用R20，不重复评估旧权重。只有CALIB参与学习率选择，DEV仍是反复使用的开发面板，不是确认TEST。
两档学习率敏感性不证明达到最优训练；B见过双字段训练，且不同接口输入token量不同。
