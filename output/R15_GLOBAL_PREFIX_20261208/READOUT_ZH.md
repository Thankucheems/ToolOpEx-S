# 单个全局前缀对照

同一冻结共享常量，无金标路由或字段计划；全部完整调用生成。

|面板|模式|严格正确|数值语义正确|P1语义正确|合法JSON|上限截断|相对原逐字段共享修复/损害|
|---|---|---:|---:|---:|---:|---:|---:|
|native|no_prefix|54|54|54|64|0|1/1|
|native|field_shared|54|55|55|64|0|0/0|
|native|field_adapted|38|39|39|61|3|2/18|
|native|global_shared|54|54|54|64|0|1/1|
|native|global_adapted|47|48|48|63|0|1/8|
|native|global_constant|48|49|49|63|0|1/7|
|native|global_zero|48|48|48|64|0|2/8|
|composition|no_prefix|83|83|83|108|0|13/7|
|composition|field_shared|77|77|77|118|0|0/0|
|composition|field_adapted|104|104|104|144|0|34/7|
|composition|global_shared|82|82|82|109|0|14/9|
|composition|global_adapted|115|115|115|144|0|43/5|
|composition|global_constant|115|115|115|144|0|43/5|
|composition|global_zero|52|52|52|113|0|8/33|
|binding|no_prefix|44|44|44|86|0|2/15|
|binding|field_shared|57|57|57|99|0|0/0|
|binding|field_adapted|116|116|116|144|0|66/7|
|binding|global_shared|44|44|44|87|0|2/15|
|binding|global_adapted|122|122|122|144|0|71/6|
|binding|global_constant|123|123|123|144|0|71/5|
|binding|global_zero|31|31|31|69|0|2/28|

native分母64，其余144；都是既有开发面板。仅比较预定控制，不按最大格重新选择权重。
global_shared也改变共享状态聚合/长度/位置，纯常量与零token进一步分离内容效应；并非仅删除重复常量的单变量干预。
