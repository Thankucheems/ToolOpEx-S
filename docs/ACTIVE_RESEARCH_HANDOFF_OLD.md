# ToolOpEx-Codex 当前研究交接

**2026-12-13 · V2 接手准备完成，等待用户授权。** 旧目标已清除，新目标尚未创建。已核对侧会话完整五轮问答、[第一阶段协议 v1.0](TOOLOPEX_V2_PHASE1_PROTOCOL_ZH.md)和[旧研究收束](RESEARCH_REVIEW_20261209_ZH.md)，已设[独立工程入口](../repo/opex_v2/README.md)。本次未运行 P0、生成语料、启动实验或访问 TEST 题目。分支 `codex/takeover-20261207`，基点 `38e32ae`，默认本地工作。

## 授权后的起点

1. 根据用户最新要求和 V2 协议另写并创建新目标。第一阶段研究神经模型内部跨工具分工，比较常规 LoRA、共享容量对照和显式引导 / 隐式学习。第二阶段才开放局部程序值操作。R32 的 18 个模型只留作历史证据，跳过旧读出。
2. 从 V2 P0 开始，先核实原始模型、tokenizer 和自然 TRAIN 来源，冻结操作、分区、因果路由、评分、对照、随机性与资源约定。产出 PROTOCOL.json、SPLIT_PLAN.json、OPERATORS.json 和环境、源码摘要。协议中的建议值待 P0 登记。先划分再写生成器。
3. P1 以纯净 B0、同一前缀解析规则、最小双字段跟踪和离线蓝图闭环为先。P2/P3 预计试产 400 条并全量盲审，试料仅入 TRAIN 或弃用。只在语料设计完成后委派语料任务。之后按协议 P4–P8 推进。
4. 所有任务合计最多两张物理 GPU，优先 0/1，统一登记与互斥。每批核验一次真实启动后静默等待完成事件，断连按身份和回执恢复。旧部署器和评分器的兼容性问题见工程入口。

## 恢复时先看

- [长期研究记录](RESEARCH_CONTINUITY_ZH.md)：关键假说、证据、结果与决策。
- [接手审计](CODEX_TAKEOVER_AUDIT_ZH.md)、[历史脉络](RESEARCH_HISTORY_ZH.md)、[外部意见归档](EXTERNAL_SURVEY3_FEEDBACK_ZH.md)。
- 每批output下PLAN、LAUNCH、STARTUP、COMPLETION及recovered是状态事实来源；不能仅凭旧聊天重交。

## 旧版历史记录（截至 2026-12-09，以下待办和运行状态均已失效）

**2026-12-09收束更新（优先于下述历史运行记录）：** 本地已有R32_SCOPE_DET_20261208完成回执，supervisor及36任务均exit0，记录仅使用GPU0/1。恢复网络后成功recover，压缩包SHA256为dbb169babbbb43693e5bd0bb55af420a70e2be20540d4e0085deb734c0eaf86d。`audit_scope_training.py --deterministic`通过：36模型均720步，共同gain/对应seed顺序一致，六条件full/pilot前两步loss、梯度norm、LR逐值相等。已生成AUDIT.json和不可覆盖的SELECTION.json，18模型保留全部三seed。旧事件等待已被完成回执取代，不需重订阅或提交。没有启动新作业；后续DEV评估器仍未实现，TEST未评估。恢复时先讨论研究主张和下一步范围，不自动沿旧计划批量提交，也不要重跑会覆盖选择文件的审计脚本。

**最新R32审计差异：** 全量36任务全部exit0、回收hash725a9bcee9bc3d44f88444615da5a829c45b9e28ea3f08599d3cf53ce95362fd，事件21790/cell g2:55已关闭。但`audit_scope_training.py`在pilot/full前两步梯度逐值比较失败，尚未创建SELECTION.json，尚未查看/选择CALIB新结果或生成DEV。六条件首批loss完全相同、ORDER一致、相关源码hash完全一致，首批梯度norm有约0.015%–0.58%差异，第二步loss也变化。证据INITIAL_UPDATE_DIVERGENCE.json。不能直接放宽断言或宣布可复现。

R32_BACKWARD_REPEAT已exit0/回收：同模型同首批、每次重设seed、不更新，默认SDPA前向loss固定但反向gradient相对L2变化2.14%–2.94%，math四次逐值相同。R32_DETERMINISTIC_REPEAT随后也exit0/回收：CUDA初始化前CUBLAS_WORKSPACE_CONFIG=:4096:8＋torch.use_deterministic_algorithms(True)，两卡default/math全部4次gradient逐值相同且跨GPU相同；default前向loss保持原0.12409786085117958。原因明确为默认反向数值非确定性，先前训练种子差异还混有此噪声；保存权重推理全文重放事实仍成立。详见docs/BACKWARD_NUMERICS_ZH.md和两个诊断run。

**当前运行确定性全量：** R32_SCOPE_DET_PILOT六条件已全部exit0、回收并audit通过，共同gain/ORDER/唯一目标bank/teacher-cache验收保持，峰值6.98GiB。R32_SCOPE_DET_20261208全36条件已提交且一次启动核验：supervisor1849808/start_ticks257003234，统一GPU0/1，事件session38462；静默等待退出，禁止进度轮询或重复submit。完整结束recover并运行`python tools/audit_scope_training.py --deterministic`，前两步与新pilot要求逐值相等，之后冻结18个CALIB所选模型到SELECTION.json。数据/gain/ORDER/LR/种子/最终CALIB选择合同不变，旧36结果保留；33项CPU检查通过。所选模型DEV读出尚未实现，需覆盖fresh/schema/native固定键/composition/binding并保留三seed。

R32_SCOPE_TRAIN_PILOT已全部exit0、回收、audit通过；18个接口检查覆盖位置0–4，只有目标bank梯度，teacher/cache RMS1.31%–2.31%、argmax全同；六条件gain和位置ORDER一致，峰值6.93GiB。共同gain shared2465.921735127767，type数值2466.8715898725723/文本2464.0220256381563。pilot仅正确性验收，不作效果门。事件81519已关闭。

设计docs/R32_SCOPE_TRAINING_ZH.md。data/SCOPE_TRAIN_V1由既有TRAIN/CALIB构造，A原操作重复/B保留需求/C真实TRAIN schema反事实，各2880条；共同CORE1728和CALIB288。manifest 35d3423d97a38d7f1357fcd761cad3169614a039ba98f208f99369abae95159c，远端datasets/scope_train_v1_35d3423d97a3。33项CPU检查通过，校准必须严格单键JSON，禁止用提取分代替。repo/opex/train_scope.py、tools/build_scope_training.py、deploy_scope_training.py、plan_scope_training.py、audit_scope_training.py已实现。全量复用pilot A同分组gain，各数据固定；三数据×两分组×两LR×三seed，每模型720步。结束audit再按三seed最终CALIB总分选共同LR，保留18模型，选完才生成DEV；不能按DEV或种子择优。

**重启恢复：** 已重新订阅既有R29，收到同一supervisor502283/start_ticks250943999的完成回执，全部五任务exit0，未重复提交。旧本地会话作废，新watch session48241正常结束；已回收、校验、分析。继续遵守合计最多两张物理GPU。

R30_UTILITY_LABELS_20261208已全部exit0并回收分析，事件62393/cell g2:25关闭；12672输出和136条pilot重放全部验收。CALIB共享228/288，semantic253/254/254，修复43/41/43、损害18/15/17，Oracle271/269/271。UTILITY.jsonl/AUDIT.json可追踪。

R31_UTILITY_ROUTER_20261208九头已拟合、缓存读出和真实验收完毕。CALIB265–267，但native预测49–54、fresh149–167，多数低于R26需求路由；不要挑单头当结论。R31_UTILITY_LIVE exit0，168条全文一致、44独立字段特征，效用误差最大5.07e-7、峰值6.35GiB，事件20723关闭。SUBTYPE_AUDIT.json补CALIB需求头263/264/264；效用首专家通过避免api_numeric13损害且保留3/4修复提高到267，但原生金标字段119→111。当前失败不能归咎于缓存回放；后续R32直接检查训练覆盖。

R30功能pilot四路exit0已回收校验，每split17个subtype首条，136次生成，全部金标输入不变、严格计分/hash通过。30项CPU检查通过。实现repo/opex/utility_labels.py、tools/plan_utility_labels.py、tools/analyze_utility_labels.py。全量每路TRAIN2880/CALIB288，逐条重放pilot34文本；共享输出单独一次，三个semantic专家各一次，最终-1/0/+1监督保存在UTILITY.jsonl。pilot计数仅验收，不作效果证明。

R29已完成并分析：40条旧文本重放、5裸模型logits一致。lora_raw/bare_raw/bare_chat/lora_chat：fresh严格143/0/75/136，提取143/137/139/136；schema严格75/0/31/78，提取75/73/68/78；native预测严格54/0/25/51，提取54/41/42/51；composition严格85/0/77/82，提取85/72/77/82；binding严格68/0/69/73，提取68/64/69/73。bare_raw大量继续解释及截断；所有正常结束均128009。原始模型标准chat未解释掉旧专家收益，但不能排除其他提示优化。完整数据output/R29_BASE_CHAT_20261208/ANALYSIS.json。

R28已全部退出0、回收并分析：generic_shared/generic_none/typed_shared/typed_none为fresh124/130/114/112（原共享134、无前缀143）、schema66/68/60/62（原共享73）、native预测47/47/40/42（原共享54）、composition72/67/71/68（原共享87）、binding57/58/54/58（原共享67）。40旧字段重放一致，输入token增32%–66%。仅两版固定提示无效，不能推及所有文字提示。R29补原始3B/旧LoRA×raw/chat模板基线，三新条件使用官方EOS集合，旧lora_raw复用缓存；严格及固定JSON提取分开报告。

R28固定generic/typed两版自然语言指令，各共享目标前缀/无前缀，共四条件，无训练或专家残差。五面板fresh192/schema84/native64/composition144/binding144；各面板先重放8旧共享字段，native512其他128输出token。脚本repo/opex/text_baseline.py内固定英文提示，文档R28_TEXT_BASELINE_ZH.md；报告正负成对、字段损害、token倍率，不挑最好提示或种子。原始9源码未改；最近全套25 CPU检查通过，随后新增评估器均编译检查并以真实旧文本重放验收。

R27已退出0、回收分析完成，32次实际路由与缓存全文一致。冻结共享134/192、无前缀143；semantic类型170/168/174，门控166/164/170；shared类型167/168/166，type156/162/153。语义48算术正例全对（共享23、无前缀28），文本正例26/27/30；负例96/93/96。门控仍误启用48–53负例，漏6正例，导致4个算术修复丢失。完整分层/pair成功率见R27/ANALYSIS.json。旧事件38360关闭。

R27冻结候选在output/R27_FRESH_DEMAND_DESIGN_20261208/FROZEN_MODELS.json（注意设计目录与运行目录分开），全部R21所选B九模型＋R26三个contextual头，构造新请求前冻结。新data/FRESH_DEMAND_V1 8新family/96对/192题，整数加减及原值保留、文本小写及原样保留；一半有引用/否定/操作词干扰。原生TRAIN/旧64/R23 family全排除；8schema与模板/代表性样例核读，全部答案/配对/来源/去重验收。data SHA d90079824cf2406888aca6d4ffa225a76b51ca9493c18910c115c0542f9116ef，manifest b3549f4bad3b7446c856ef075aaf04800fcdfce00a2a80a40800e075dce9d387。首锚生成共享/无前缀并加载冻结头，另外32次实际路由生成与缓存策略比较；其它模型生成类型路径，全9×3精确回放。日期/百分比不在本轮范围，不是TEST或完整API调用。

R26已退出0、回收分析：上下文schema分类72/84（36算术全识别，错4copy漏8date），schema语义84/83/82，binding122/134/128，composition135/128/128，三个头同分。原生语义53/54/54，shared/type54全；启用32–33预测字段而非R25的2。补NATIVE_FIELD_AUDIT：首语义模型预测计划119→117（qualities、amount），Oracle124→121（另currentpage）；第二种子Oracle仍损害currentpage，不能只报完整调用分数掩盖局部损害。R25字段审计无新增损害。R26事件67502已关闭。

R26从原生OPERATIONS_TRAIN抽取2192 family/2469 schema版本，确认与原生DEV family无交集；选24训练/8校准完整schema，全量核读，新增576/96条同字段正负需求配对，合计2880/288，旧scope DEV192逐字保留。新增对子集正负共享schema和操作数，日期/小数可同答案不同需求；不读原生自然请求/答案拟合。manifest 6ab93238a8088c38ebdb52a415d112d33e1952266a8bfa25fd88701b13838224，data/DEMAND_SCOPE_V2，完整合同docs/R26_SCHEMA_DEMAND_ZH.md。原训练集真实文件名是OPERATIONS_TRAIN.jsonl（首次猜TRAIN.jsonl失败后已修正，未改服务器）。

R25_DEMAND_ROUTER_20261208已完成退出0、回收并运行tools/analyze_demand_router.py，旧事件58192关闭。

R25上下文头CALIB192/192三次，scope DEV187/186/187；native所有9专家×3头组合预测54/64、Oracle58/64，与冻结共享相同。schema语义82/81/80（冻结73），composition约126–134、binding101–118（冻结67）。但native预测127字段仅启用2，schema36算术全部漏检，日期多数漏检；保留主要小写转换收益，不能称需求迁移成功。bag仍误启用原生、binding全回退。详情R25/ANALYSIS.json/READOUT_ZH.md，精确回放全组合；FEATURES时间/成本保存。下一步用原生TRAIN schema做同字段正负需求反事实，避免结果字段/API输入外观捷径；不按原生DEV逐题写规则。

R25需求三分类0共享回退/1算术/2日期小写，bag/contextual×三个顺序，各自CALIB macro-F1选epoch。数据DEMAND_SCOPE_V1R1 2304/192/192，新增原样字符串与由API执行计算的输入参数负例，所有字段/工具命名统一，初稿V1未部署。manifest e6ed7682963cf75309fc6b4071a54a2bb52d6ecac6887fd47ea3de1cf4bf92bc；全量派生答案和split源组隔离见AUDIT。25项CPU检查通过。新路由只与schema类型兼容时启用，否则共享；不读原生金标拟合。下游R21所选B九模型×六路由头完整交叉，用R23/R24/R20/R22字段文本精确回放，不重生成值；设计docs/R25_DEMAND_ROUTING_ZH.md。

R24已退出0并分析：旧384组装/405字段全文重放，17个不支持类型fallback全文重放。预测键计划semantic47/50/49、shared49/51/49、type51/53/50（/64），冻结shared54；Oracle50/54/52、52/54/52、54/56/53，冻结58。全部相对同计划冻结共享0修复，所有输出可组装无截断。损害包含不必要小写、国家/字段角色、输入本金、页码、域名和分隔符；类型兼容不足以代表操作需求。详见R24/ANALYSIS.json前后字段文本。事件42485已关闭。

R23已完成退出0并分析：B semantic84/83/82（/84），type_route同分；冻结shared73/no_prefix75；B shared76/80/75，B type80/80/78，旧joint shared76/80/80。相对冻结shared语义修复11/10/9、损害0。适配模型copy/add/sub/date均16/16，差异主要lowercase；不能声称算术迁移优势。首种子对冻结基线11修复为2减法表达式非法JSON＋9小写转换。84题/13family/24输入组，真实schema合成请求、目标已知，不是自然完整调用。详见output/R23_SCHEMA_TRANSFER_20261208/READOUT_ZH.md。

R21选择与R22读出完成：SELECTION.json不可覆盖。A三组和B type选3e-6，B semantic/shared保留3e-5；按三个种子CALIB总分，每组三种子共用LR，不单挑种子。R22补12新模型、另6复用R20；SELECTED_READOUT_ZH.md在R21根目录。B type局部composition127/130/131、binding109/112/108，修复高LR首种子80/13；B semantic133/128/128、122/134/128；B shared127/123/125、67/105/85。B semantic类型路线135/129/129、122/126/128。A仍不稳定。ROLE_BREAKDOWN.json给逐操作/字段结构计数：Oracle copy全对，类型路线只中间种子错8复制字段；type训练的剩余差异包含减法/百分比，不能只归路由。

图表已生成并view_image核读：R21/fixed_high_interface_seeds与calib_selected_interface_seeds各PNG/PDF，FIGURE_DATA.json含来源hash。固定高LR和CALIB选择后分开，原joint保持3e-5。不能把新调参收益混同接口效应。

下一候选尚未实现：冻结复制bank为零、仅训练算术/格式两个向量，与三bank语义的类型路线及直接type两bank比较，分离训练目标隔离和推理路线需求。需要说明有效可训练监督少了复制项、全局梯度裁剪有耦合，不可直接当等监督结构证明。先完成R25需求路由与共享回退，再决定是否实施。

R19两条件：A单字段加target指令，B双字段上下文目标单前缀；三分组×三顺序。双字段数据local_train_v1_0ce3d5d7d2f2（manifest 0ce3d5d7d2f23e28fd69fc34b31225bb9b7583b027bc39c9ae4ff79b8f884c39），TRAIN864对1728目标、CALIB72对144目标，原答案/query_id顺序保持，每目标恰一次、split源组隔离、未读取DEV构造。21项CPU测试通过。

R19 pilot六格已全部完成：位置0/1只有目标bank梯度，teacher/cache RMS1.33–1.67%、argmax全同，峰值6.77GiB；目标ORDER与R8前两步一致，原单字段gain完全重放。不能把两步pilot作效果结论。见output/R19_INTERFACE_PILOT_20261208/AUDIT.json。

R18已正常完成并分析：predicted键计划no_prefix/shared54/54、常量45（0修复/9损害）；Oracle键计划58/58、常量48（0/10）。固定键和单前缀后原生值生成仍受损；Oracle不得作部署分。无截断，常量各一题结构失败。旧事件54647已关闭。原生标签边界见NATIVE_PANEL_LABEL_NOTES_ZH.md。

R17九模型读出已完成并回收，tools/analyze_replication.py全部重放通过。semantic三个种子的single135/140/136，composition117/114/93，binding135/100/116；shared139/137/137、112/89/103、111/76/84；type141/139/133、118/114/102、106/107/30。semantic+类型路线binding132/50/99。因此局部语义相对共享的binding优势跨三次保留，但composition不稳定，类型路线近Oracle只在首种子成立。全部种子保留，不重选。

R16全部训练完成；FROZEN_MODELS.json不可覆盖、不要重跑analyze_type_training.py；R17 PLAN中保存全部九模型远端路径/hash。最新结果详见各run READOUT和长期记录。

R15已完成并分析，事件session59838已关闭：三个面板全部退出0，912条旧控制全文重放。composition全局共享适配115（逐字段104），binding122（逐字段116），纯常量115/123；原生全局适配47/64、纯常量48，仍低于共享54。详情output/R15_GLOBAL_PREFIX_20261208/READOUT_ZH.md。R17局部专家成绩应同时提示R15更强且一次生成的共享参考，不混淆接口成本。

## 当前证据摘要

1. 原实现推理遗漏前缀；3个实际残差分支只读schema；存在性头字段排序不随请求改变；Stage B联合训练LoRA+Composer；旧六类Macro-F1复算约.287–.308。Oracle后置删键不能当部署成绩。新repo/opex已独立恢复工程与严格评分。
2. R4受控单字段schema/evidence为136/138，训练后共享136、打乱138（/144）。R5组合语义107、共享80、打乱96，但受重复组件和一次训练顺序限制。
3. R6语义专家TRAIN均值能量99.953%–99.983%；用常量均值几乎保留成绩，当前收益更接近条件提示适配，不能声称残差独立计算。机制边界见PROMPT_ADAPTATION_BOUNDARY_ZH.md。
4. R8/R11从零训练常量与CALIB-only学习率选择：semantic/shared/shuffled单字段135/139/136，组合109/104/99。打乱失败经低学习率恢复，不能作结构性反证；SELECTION.json不可覆盖。
5. R9同词袋角色交换：bag成对预测全部不变，字段分类50%；contextual可识别一部分。联合生成的Oracle路由不等于最高效用。
6. R10/R12局部目标字段接口必须只放目标前缀才稳定；常量语义composition117、binding135，训练后共享112/111，打乱104/94。保留所有位置、只关其他专家的干预并不单调：语义binding复制value_0出现72/72截断异常。位置/长度与内容应分开解释。
7. R13原生64题完整调用：pureLM共享54，重复常量38，按字段数除n为51；16单字段仍15正确，损害主要多字段；128旧控制全文重放。尚无原生迁移收益。
8. R14局部Oracle/bag/contextual/type_rule在composition为117/118/108/118，binding为135/99/134/132。类型规则number→算术、string→格式，没有copy bank，却几乎替代Oracle效用；细粒度操作分类不是已证必要机制。576个Oracle字段文本与R12全文重放。

所有数字均为开发诊断；受控family是名义身份，不是真实领域OOD。composition144来自60组件/20源组，binding144来自24源组；不能当独立144题，不能把训练种子乘样本数作独立观测。TEST未评估。

## 操作约束

工作目录固定D:\Project\PaperMaker\Tool-Use Agent Research\ToolOpEx-Codex。远端独立根/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207；旧根TokMem_OP8_composable_20261110只读。SSH <SERVER_USER>@<SERVER_HOST>:<SERVER_PORT>，Python /opt/anaconda3/bin/python。

本任务所有进程合计最多两张物理GPU，统一supervisor锁及显式CUDA_VISIBLE_DEVICES；允许显存足够共卡，不影响其他研究进程。每批一次真实启动核验；之后tools/remote_control.py watch --name <run>阻塞事件等待，完成recover。长连接断开先核对PID/start_ticks与回执，不重复提交。不要为单次完成建自动化。语料子Agent授权仅限设计确定后的批量生成。
