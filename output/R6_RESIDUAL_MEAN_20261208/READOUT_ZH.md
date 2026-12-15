# TRAIN均值残差干预

full/mean/centered/shared；冻结权重，仅TRAIN拟合各bank均值。

|适配器|面板|full|mean|centered|shared|mean相对full修复/损害|
|---|---|---:|---:|---:|---:|---:|
|schema|single|136/144|137/144|99/144|95/144|1/0|
|schema|composition|92/144|94/144|58/144|77/144|3/1|
|evidence|single|138/144|137/144|102/144|95/144|0/1|
|evidence|composition|107/144|108/144|75/144|77/144|1/0|
|shared|single|136/144|136/144|97/144|95/144|0/0|
|shared|composition|80/144|79/144|80/144|77/144|3/4|
|shuffled|single|138/144|137/144|96/144|95/144|0/1|
|shuffled|composition|96/144|97/144|85/144|77/144|2/1|

full/shared已与R4/R5完整文本逐字校验。均值分量能量比例和配对query_id见ANALYSIS.json。
mean仍使用金标bank与读取请求的共享路径；centered同时减少能量并造成训练分布偏移。不能仅据消融分数断言专家是否独立计算。
组合144题重复使用60组件/20源组，以上为开发描述计数，不计算独立样本显著性。
