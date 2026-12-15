# R9：保持token集合不变，交换字段的操作角色

结果前的机制探针设计。R7路由是在普通单字段样本训练，组合时每个请求包含多个操作。旧evidence attention没有位置；给定同一字段schema与相同请求token多重集，字段表示在浮点误差内相同。这可能使不同字段各执行什么操作无法仅靠bag表示识别。

构造72对/144题，取DEV的24个数值操作数组，每组copy分别配add、subtract、percent。两个字段都为number，schema完全一致。两版本只交换请求中的value_0与value_1归属，语句位置、操作数和其他词不变，金标操作及值随之交换。示例：版本A“Set value_0 to the unchanged number 711. Set value_1 to the sum of 711 and 162.”，版本B只交换两个字段名。必须在服务器用真实tokenizer核验请求token多重集完全相同，并记录bag特征数值误差与成对预测不变性；本地空白词袋检查不能代替此验收。

冻结R7由CALIB选出的两个分类头及R4语义evidence专家，不重训、不按本面板选checkpoint。对比Oracle/bag/contextual路由生成与shared/no_prefix完整输出。报告字段路由准确率、两字段全正确、完整JSON、成对两个版本均正确以及配对修复/损害。若bag预测对每个字段在两版本间相同，则其copy/arithmetic路由字段准确率上限为50%（若预测到formatting可更低）；这是本构造下的可辨识性界限，不是所有任务的通用上限。整个3B仍能读顺序，不意味着最终JSON也一定不变。

R7本身有格式操作与string类型的相关性，这里均为number，去掉用schema类型区分格式组的捷径。新措辞会产生分布变化，所以contextual失败可能包含措辞泛化；Oracle执行和已有组件成绩是必要对照。重复DEV操作数，只是诊断，不是独立确认或TEST。
