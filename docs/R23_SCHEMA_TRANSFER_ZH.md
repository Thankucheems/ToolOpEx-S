# R23：新工具schema中的可导出操作值

动机：已有受控family只是随机身份，原生64题又混合缺失实体ID、默认政策和自由检索串歧义。需要独立的新开发探针，检查操作提示是否能跨到真实工具schema上下文，同时让每个目标值从请求中明确导出。

只读原native DEV的工具schema，排除旧64题所有family；不导出源请求/答案，不触及TEST。该probe明确叫“真实schema上的合成操作请求”，不是自然用户任务或API执行成功率。只给目标字段生成单键值，存在性计划不计入本探针能力主张；完整schema保留，以检验真实描述、类型写法、默认值和其他字段的干扰。

实际清单有184个family、227个schema版本（原64题涉及的47个family均排除）；同family可能schema不同，按完整schema哈希保留版本，选用每family按哈希排序第一版并核读。可用浮点字段仅一个family，故在任何推理前修订覆盖为13个family、84题：copy/add/subtract共用4个计数字段，各16题；date_iso与lowercase分别4个字段、各16题；percent只用bacterial_growth.time，4题，将“某百分比的一分钟”转换为分钟数。原计划24互异family/96题不再使用。

84条请求已逐条核读（data/SCHEMA_TRANSFER_V1/REVIEW.md），答案经独立算术、日期、字符变换验证。数值输入为(13,3)/(24,7)/(31,9)/(42,12)，未出现在原受控操作数中；日期和词组也与旧TRAIN/CALIB/DEV分离。四个schema复用输入以检查schema敏感性，因此仅24个操作输入组，不能视84独立题；百分比只有一个family，必须单独限定。计数为正且不超过54，所选schema没有更小显式上限；不声称满足未记录的线上API限制。保留完整schema，无修订字段描述或默认值。

候选模型由R21 CALIB规则决定，不按本probe选模型。比较原无前缀/目标共享基线、所选B的semantic/shared/type三组全部种子，semantic另跑schema类型路线；再加原R16普通单字段训练shared三个种子作接口迁移对照。共12模型，首锚运行冻结基线。真实schema目标类型明确为int/float/str（可带optional），解析失败则拒绝；其他未选择字段不路由。Oracle组只做受控语义条件对照，不能作自动路线成绩。

数据已冻结，DEV_SCHEMA_TRANSFER.jsonl SHA 5b6be301b46a2e5aa019e896c1c5d343ca62817e28472c6809fcb9f707f36598；尚无模型评估。新探针仍为开发证据，不代替最终冻结TEST或原生完整调用。R21/R22运行期间不增加额外GPU任务。
