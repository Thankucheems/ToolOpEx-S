# R15：单个全局共享提示，避免按字段重复注入

结果前设计。R13原生面板中单字段16题仍15正确，损害主要在多字段；按字段数衰减残差虽减害却未改善。这支持进一步区分“固定适配内容”和“把同一向量按字段重复注入”的影响，不直接跳到需要Oracle计划的方案。

冻结R11所选共享常量，三个面板：原64条native覆盖集、composition144、binding144。全部直接生成完整调用，不加目标字段指令，不用金标路线/字段计划/后置删键。七格：no_prefix、原逐字段shared、原逐字段adapted、一个全局mean(states)、一个全局mean(states)+常量、一个纯常量token、一个全局零token。global平均先在FP32计算再转模型dtype；只有前缀数/内容变化，原schema/request原样保留。

单字段时global_shared/global_adapted必须与对应逐字段格逐字相同。native的前三格与R13完整输出重放，composition前三格与R8共享常量重放，binding的no_prefix/field_shared与R9重放；binding的field_adapted是新基线。零token格用于检查加一个位置/空token的影响，不能与无前缀混称。

记录raw/P1、合法性、字段误差、token上限和成本；三个面板都是开发诊断，固定同一共享权重，不按结果搜索新向量。即便单全局提示改善，也只是共享适配接口的证据，不是语义操作专家的独有收益。可作为后续专家方法必须超过的更强低成本基线。
