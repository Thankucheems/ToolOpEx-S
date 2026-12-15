# 固定自然语言提示强基线

两版事先固定措辞×有无共享目标前缀；无新训练或专家残差。各面板8个旧共享字段全文重放。
这是见到R27之后提出的开发对照，没有挑最佳提示替代全部结果。

|面板/计划|模式|正确|原共享|有效JSON|截断字段|对共享修复/损害|输入token倍率|
|---|---|---:|---:|---:|---:|---:|---:|
|fresh/target|generic_shared|124/192|134|160|0|3/13|1.441|
|fresh/target|generic_none|130/192|134|164|0|8/12|1.435|
|fresh/target|typed_shared|114/192|134|160|0|2/22|1.408|
|fresh/target|typed_none|112/192|134|162|0|5/27|1.403|
|schema/target|generic_shared|66/84|73|80|0|0/7|1.360|
|schema/target|generic_none|68/84|73|81|0|1/6|1.355|
|schema/target|typed_shared|60/84|73|73|0|0/13|1.329|
|schema/target|typed_none|62/84|73|75|0|0/11|1.324|
|native/predicted|generic_shared|47/64|54|64|0|0/7|1.420|
|native/predicted|generic_none|47/64|54|64|0|0/7|1.415|
|native/predicted|typed_shared|40/64|54|64|0|1/15|1.357|
|native/predicted|typed_none|42/64|54|64|0|1/13|1.351|
|native/oracle|generic_shared|51/64|58|64|0|0/7|1.418|
|native/oracle|generic_none|51/64|58|64|0|0/7|1.413|
|native/oracle|typed_shared|42/64|58|63|0|1/17|1.356|
|native/oracle|typed_none|44/64|58|63|0|1/15|1.350|
|composition/target|generic_shared|72/144|87|125|0|2/17|1.466|
|composition/target|generic_none|67/144|87|126|1|2/22|1.460|
|composition/target|typed_shared|71/144|87|131|0|4/20|1.423|
|composition/target|typed_none|68/144|87|130|0|3/22|1.417|
|binding/target|generic_shared|57/144|67|94|0|2/12|1.663|
|binding/target|generic_none|58/144|67|93|0|2/11|1.654|
|binding/target|typed_shared|54/144|67|91|0|1/14|1.574|
|binding/target|typed_none|58/144|67|94|0|3/12|1.566|

## R27正负分层

|模式|正例/96|负例/96|双题均对/96|直接/96|干扰/96|
|---|---:|---:|---:|---:|---:|
|generic_shared|28|96|28|61|63|
|generic_none|34|96|34|65|65|
|typed_shared|26|88|22|56|58|
|typed_none|30|82|22|58|54|

字段级损害（包括原先已错调用中的新增错误）、逐题变化及token总数见ANALYSIS.json。Oracle键计划不作部署成绩；多个生成调用/额外输入token的成本不能省略。
