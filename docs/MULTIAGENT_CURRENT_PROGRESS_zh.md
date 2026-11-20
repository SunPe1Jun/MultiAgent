# MultiAgent 当前代码与实验进度

> **2026-11-19 独立实验线：56 帧 Frame-First 定位**：完成固定种子抽取的 200 条跨场景实验，每条最多输入 56 张时间排序 RGB 帧，逐 mention 首轮定位并对未定位/框外点重试。重试后 Point@100 F1=0.1622（91 TP），首轮为0.1319（74 TP）；同200条历史 Experiment 2 Qwen3-VL-8B 为0.2294（100 TP）。这项新方法未替换原 `run_v3` 或 HEAT_CROP。GT 仅用于选择可评价样本及冻结预测后的投影评分；Point@100 是点集合匹配指标，不代表 mention 身份正确。代码、协议、结果和限制见 [56帧实验报告](FRAME_FIRST_GROUNDING_56FRAMES_20261119_zh.md)，原始机器汇总保留在本地 `.local-sync/frame_first_grounding_200_20261119/summary.json`。

> **当前 2D 实验请先读 [2026-11-16 进展与最佳方法](PROJECTED2D_PROGRESS_20261116_zh.md)**：HEAT_CROP 在旧 32 条上 Joint@100=0.2222；保留全图与局部 RGB，最新时间箱热图用于脚本选区，foveation 关闭；逐 mention 时序改动尚未与该配置合并验证。Scene 1 的 800 条只完成 API 输入/event JSON 重建，全量推理尚未启动。下文历史“最新”字样按其日期理解，不代表已经完成全量实验。

> **2026-11-16 版本保存与实际断点**：当前更新保存到独立分支 `archive/multiagent-progress-20261116`，保留原 `main`/`edbf5e8`，11 月 9 日冻结源码/响应/评分也保存到 [仓库快照](../artifacts/projected2d_progress_20261109/README.md)。用户要求的 Scene 1 范围是 800 条：11 月 10 日已重建全部 API 输入及 event JSON，但全量面板/热图/推理尚未完成；4 条子集重跑不代表这项全量实验。恢复与版本选择请先读 [版本交接](REPOSITORY_SNAPSHOT_20261116_zh.md)。

> **2026-11-09 进度存档**：正式文档为 [实验档案](EXPERIMENT_ARCHIVE_20261109_zh.md)，源码/配置/冻结响应与评分快照为 [.local-sync/archives/20261109_projected2d_visual_progress](../.local-sync/archives/20261109_projected2d_visual_progress/README.md)。恢复上下文先读该档案及快照`RESUME_STATE.json`；本次只做存档，不新增模型实验。

> **2026-11-09 当前主线（最终核验）**：恢复原 Experiment 2 wrapper 的全图＋gaze crop、expected_count、8B BF16/768 token、原P面板与evaluator。同32条：旧预测Point/Joint@100=0.2121/0.1970；当前原wrapper重跑=0.1926/0.1630；最佳历史热图crop=0.2519/0.2222、Exact=6/30。原图保持，热图只用于源分辨率局部选区。9条/27面板精确回退；实际改变输入23条Joint=.2286，native=.1524、旧预测=.1748。固定22%与镜像均.2074，历史热图只多1个TP、未确认独立收益；foveation两强度均.1926，单图高清dev10=.0377。早期固定22%确认组误调HEAT_CROP，已撤回控制结论并按显式bbox重跑；纠正固定组Exact=5/30。318次本轮调用、286次干预请求实际tensor重建通过；准备辅助脚本事后修改的锁漂移逐run披露。权威记录 [最终报告](../.local-sync/2d_original_visual_results32_20261109/FINAL_VERIFIED_REPORT.json)，详见 [原基线视觉迭代](PROJECTED2D_ORIGINAL_BASELINE_VISUAL_ITERATION_20261109_zh.md)。以下保留历史轮次，最新执行口径以本条为准。

> **历史诊断：逐referent时间选帧审计**：在改动过的逐mention主图协议下做的P1偏好与时序覆盖诊断，不能作为当前原wrapper主线性能证据。代码损失、输入顺序和旧diagnostic结果保存在 [选帧审计](REFERENT_FRAME_SELECTION_AUDIT_20261109_zh.md)。

> **历史诊断：逐mention主图与gaze区域角标**：属于偏离原发布视觉/输出协议的阶段性尝试，不代表当前热图crop主线。主图失败、区域角标以及十条比较记录保留在各自报告中，仅作过程档案。

> **2026-11-09 最新：恢复 2D 热图 + foveation 方法路径，尚未取得优化**：用户指出既有有意义工作是时序对齐及GT投影改善，区域角标不等于目标视觉方法。现将每个原P面板前2秒gaze时长热图接到完整主图foveation，在固定逐mention与原2D evaluator下做10条开发交互配对：RGB/真实热图foveation/镜像热图foveation的Joint@100 F1为0.0784/0.0000/0.0784，Exact均0/10，24对有效单点无换帧；30帧均有支持，20次新增调用、10条精确复用，processor重建30/30通过。结果尚未实现2D性能优化；焦点高保真场很小、原始源图细节/时序依据待进一步受控检查。该任务与原发布GT expected_count/gaze crop协议不同，不是原始wrapper的单因素比较。详见 [2D热图Foveation恢复](PROJECTED2D_HEATMAP_FOVEATION_RECOVERY_20261109_zh.md)。

> **历史阶段：同10条旧预测回放与主图/角标协议比较**：该10条数值及报告保留用于追责和诊断；输入条件不等同原发布 wrapper，不代表当前主线。最新原协议paired-image视觉处理以本页首条及 [完整报告](PROJECTED2D_ORIGINAL_BASELINE_VISUAL_ITERATION_20261109_zh.md) 为准。

> **2026-11-09 最新：同一 2D 主图上的 gaze 区域像素提示**：复用已有短时 gaze 路由区域，用四个角标在每帧完整 RGB 主图上呈现关注范围，内部像素保持；该 40% 固定窗口是展示范围，不是校准后的注视边界或目标框。10 个旧交互、29 mention，真实/镜像/无标记三条件各10次：Joint@100 F1 0.1154/0.1154/0.0769，Exact 均0/10；真实相对无标记25对中0个换帧、25个坐标变化，镜像2个换帧。未确认真实 gaze 的独立收益，区域表达需继续验证。60张角标图内部未改，最多0.32%像素被修改；30/30调用processor重建一致，31项相关测试通过。详见 [主图区域像素提示](PROJECTED2D_GAZE_REGION_PRESENTATION_20261109_zh.md)。

> **2026-11-09 最新自查：P1 偏好是退化现象，不能当成原因**：适配 2D 时丢掉了已有当前表达高亮、动作语境和主/上下文帧结构，仅保留全交互软范围与三个评价面板交集；77 个 mention 中 67 个提示覆盖全部面板、2 个无面板覆盖，也未恢复原 gaze 弱线索说明或等价注意辅助。本轮 60 次诊断：23 对正反序选择有 6 对变帧、4 对跟随输入首张；修正逐帧检查 JSON 后 29/29 返回完整帧号，但仍 20/23 点选 P1。复用逐 referent 原全交互帧后，scene2/482 后两个表达分别选 13.664/16.540s；10 个点仍有 7 个选各自池子首张，不视为修复成功。60/60 processor/vision 精确核验，旧主图64条冻结记录未变。新增 V 帧无原 P 标签，不混报原2D指标。当前继续完整RGB主图、逐referent任务、原P面板配对评价；不恢复GT数量、不强制分帧、不把命令当已执行动作。本条覆盖下方历史“先恢复原wrapper”的后续路线。详见 [选帧退化自查](REFERENT_FRAME_SELECTION_AUDIT_20261109_zh.md)。

> **2026-11-09 最新结果：保留referent任务，撤掉四宫格**：用户认可逐mention任务修改，只要求调整图像呈现。已实现每个时刻一张完整RGB主图，帧号/时间以相邻文字提供，目标坐标直接在主图上定义；原32条、95面板、mention与软时间提示保持。已完成512/768两个主图分辨率配对：Point@100=0.1000/0.1167、Joint@100=0.0333/0.0500、Exact=0/30；62次有效调用均通过processor与vision核验。主图仍明显偏P1，且与旧四宫格不只是布局一个因素变化。暂未添加热图或脚本gaze重点，不能判断gaze增益。原始expected_count仅作历史参考，不作为必须回退项。详见 [主图调整](PROJECTED2D_MAIN_IMAGE_20261109_zh.md)。

> **2026-11-09 最新核对：原始2D基线没有下降，是助手没有维持基线协议**：用户记得的@100约0.2–0.3正确。原始8B全量Point/Joint@100=0.2350/0.2013；同32条原始冻结预测=0.2121/0.1970，Joint Exact=5/30。原evaluator、同manifest重放864项计数全一致。本轮FULL=0.0787/0.0630、Exact=0/30，不能称原始基线：已改paired gaze crop为四宫格重复全图、先缩512再裁细节、删除expected_count并加逐mention/软时间任务、改提示与坐标契约及部件语义。选P1点从13/66变为56/61。主要落差不能用样本或原GT代理疑点解释；各改动贡献尚未隔离。本轮四组只保留为修改协议的开发结果，撤回原基线增量解释。下一步先按原wrapper恢复视觉/提示/数量/坐标/模型对照，再单独加入源分辨率区域路由；既有referent和时间处理作为独立因素保留，不同时改任务。无需新增人工GT作为推进前提。本次0新增模型调用。详见 [基线核对](PROJECTED2D_BASELINE_AUDIT_20261109_zh.md)，机器记录 `.local-sync/projected2d_baseline_audit_20261109/audit.json`。

> **2026-11-09 最新完成：Projected-2D RGB区域辅助（明确当前任务）**：用户要求本轮视觉辅助属于2D setting，不能用3D anchor-ID集合或“仅语言候选”替代。已完成原32条/四条件真实2D重跑：205/205发布投影字段一致、95/95源帧精确复现、380/380输入逐像素重建；热图只在脚本内分配RGB重点区域，模型输出2D点，原Experiment 2 evaluator评分。先修复源图/复合图坐标混用，再做32条v2：FULL/UNIFORM/GAZE/MIRROR的Joint@100 F1为6.30%/3.10%/4.55%/4.62%，Exact@100均0/30可评价事件（32事件均保留），GAZE相对FULL差−1.75点、95%配对区间[−7.20,3.33]，未确认独立收益。124有效逻辑视觉记录/97真实调用，254/254点变换可逆。每组保守显式共指合并1处，Exact未改善。详见 [32条结果](PROJECTED2D_V2_RESULTS_20261109_zh.md)、[源面板/输入协议](PROJECTED2D_ROUTED_RGB_20261109_zh.md)、[坐标契约复核](PROJECTED2D_COMPOSITE_CONTRACT_20261109_zh.md)。

> **2026-11-09 最新完成：复用referent/软时间阶段的2D聚焦检查**：从32条按地址及多mention规则取8条开发样本，逐mention调用、按软阶段重排但保留全部原面板，并把真实panel ID/时间写进图片标题。76/76真实调用及输入消费核验，61/61有效点变换通过；96图只有标题改变。P1/P2/P3点分布由未标识聚焦版52/3/0变成15/35/11，说明帧号关联需要显式图像标识。标识版GAZE Temporal=60.61%、Joint@100=6.06%，FULL Joint=6.25%，Exact均0/8；额外逐mention调用未带来严格空间/集合改善，不能归因于单一时间因素。所有数据已评分/非独立留出，原投影代理与时钟未绝对校准。详见 [标识版最终结果](PROJECTED2D_LABELLED_FOCUS_20261109_zh.md)。35项相关测试：34通过、1因缺旧manifest跳过。运行结果和查看器：`.local-sync/projected2d_routed_composite_v2_20261109/`、`.local-sync/projected2d_mention_focus8_labelled_20261109/` 的 `index.html` / `RESULTS.md` / `summary.json` / `exact_set_analysis.json`。全部模型进程已结束；此处旧后续建议由本页顶部基线核对覆盖：先恢复原wrapper对照，再进行区域路由单因素比较；当前已评分样本只作开发复现。

> **2026-11-09 扩大32交互运行（任务设置更正：不适用于当前 projected-2D）**：此前误把RGB上的2D点→3D场景anchor ID集合解码/评分，当成用户当前2D setting，并将基于场景anchor类别唯一匹配的输出称“仅语言基线”。实际使用世界坐标anchor表、相机姿态投影及anchor集合evaluator，不是Experiment 2的2D panel point/Temporal-Point@K-Joint@K协议。该run的59.18%语言先验、四组Exact/F1及“gaze无独立收益”均撤回为当前2D结论；冻结数据仅保留为独立RGB→3D-anchor-set诊断，原响应/分数不改。错误原因、有效协议要求和冻结哈希见 [任务设置更正](../.local-sync/referent_rgb_expansion32_20261109_repaired/TASK_SETTING_CORRECTION.json) 及 [归档记录](REFERENT_RGB_EXPANSION32_20261109_zh.md)。当前2D实验的有效对照应是原Experiment 2面板上的RGB视觉条件，模型输出panel_id与point_uv，再用原Temporal / Point@K / Joint@K evaluator评分；热图或gaze组织区域只能作为配对处理条件。“仅语言候选”不属于这项2D实验。此前32条既有输出不能改算成2D结果。

> **2026-11-09 此前独立RGB→3D ID-set诊断（不用于当前2D结论）**：按用户要求，热图只在脚本内部辅助分配重点 RGB 区域，模型收到完整 RGB + 三个真实 RGB 细节窗口，不收到新增热图或 gaze 分数。相对本地历史地址的新 8 交互，5 有支持/3 RGB 回退；32 条件、23 次不同视觉输入、32/32 vision/schema 通过、27/32 mention 覆盖完整，均 11,088 视觉 token。最终原 evaluator Micro-F1：FULL_RGB 50.00%、固定区域44.44%、真实gaze引导55.17%、镜像gaze引导57.14%；Exact 分别0/8、1/8、0/8、0/8。真实相对全帧 +5.17点，配对Micro-F1区间[-4.60,20.81]；唯一新增正确dining_chair也由镜像恢复，真实另增错误desk，不确认正确gaze独立收益。384输入完整RGB精确一致，149真实窗口全部区别于固定窗口，148区别于镜像；38测试通过。先冻预测后读GT，未按结果改提示/参数/decoder。初版简化parser漏actor而中断且无视觉响应；后续使用原parser，pronoun parent结构错误只保留原文span/actor校验并存档，不修复实例身份。报告 [脚本组织 RGB 证据](GAZE_RGB_ROUTING_20261109_zh.md)，运行/查看器 `.local-sync/gaze_rgb_routing_20261109_mention_first/`。实现保留独立入口，默认 agent 未替换；下一步先做更大新交互与视觉点/ID分层验证，不在这8条已评分交互上调参。

> **2026-11-08 V4 坐标契约审计（当前最新断点）**：不读取GT、不调用模型，对冻结 V4 的输入、源码锁和响应哈希做了只读核查。384/384复合输入图为1344×1400，左上672×672区域与对应源RGB逐像素一致，坐标换算与独立重算一致；32/32响应和视觉编码器消费记录通过，76/76模型点在RGB子面板范围内，70/70 decoder输入点的局部坐标重算一致。未发现坐标变换偏差，V4坐标无需重跑；这不验证点是否落在对象、anchor可见性或同类实例身份。既有V4/V4.1事后评分未修改；不在这8条旧交互上继续调阈值或decoder。下一步冻结真正未见的完整交互，再按原流程先冻结预测、后用原evaluator评分。报告 [V4坐标契约审计](FULL_GROUNDING_V4_COORDINATE_AUDIT_20261108_zh.md)，可复核脚本 `tools/audit_full_grounding_v4_coordinates.py`。

> **2026-11-08 V4.1 location mention 迭代**：针对scene2/411与scene4_room2/149完成8条件小试，保持V4全画面输入/候选/预算不变。对`over there`、`near the small table`等无独立对象身份的关系短语改用`unresolved/non_concrete_reference`，8/8 schema与mention coverage通过，0个ID遗漏/重复；具体table仍可grounded。最终Exact均0/2，Micro-F1为0.2000/0.2500/0.2222/0.2222，旧样本不作热图结论。协议瓶颈已降低，下一瓶颈回到视觉点区分同类实例和scene-ID decoder；V4原始32条件继续保留回退。报告 [V4.1位置mention小试](FULL_GROUNDING_V41_LOCATION_20261108_zh.md)。

> **2026-11-08 V4 mention accounting 迭代（当前最新断点）**：在11月6日同一批8条完整交互、同一全画面输入和四条件上完成32条件/29次唯一本地8B调用。新增稳定mention_id、每mention一行和grounded/unresolved统一合约；26/32条件mention覆盖完整，0个mention ID遗漏或重复，剩余6个失败集中在`over there`/`near the small table`等关系位置短语被写成`category: location`。完整集合Micro-F1：RGB 0.3704、真实热图0.2857、空间镜像0.3077、时间反转0.3571；Exact均1/8，仍是旧交互回归，未作热图收益结论。V4原始响应保留，默认流程未替换。下一步先做V4.1位置短语策略，再进入未见交互。每次模型响应后的大tensor/RGB trace已清理，仅保留response/audit/trace.json；2026-11-08清理释放约88.29 GiB，回退基线哈希核验通过。报告 [V4完整指代小试](FULL_GROUNDING_V4_PILOT_20261108_zh.md)，保留记录 [存储清理](STORAGE_RETENTION_20261108_zh.md)。

> **2026-11-06 完整画面 foveation 小试（最新断点）**：按完整指代目标实现 gaze-history 多焦点变清晰，完整画幅/候选/原指令保留，不以referent选焦点、不裁剪；低clock/pose支持逐帧精确回退。24旧交互渲染审计288帧：142帧有效foveation、146帧RGB精确回退；热图三面板跨条件逐像素相同，输入尺寸/token固定。直接ID接口96条件结果均为空（4条schema无效），只能记录为接口地板。随后固定8个既有交互，类别+完整RGB位置→同一全场景几何decoder→原referent ID评价；32结果/29次不同模型调用，全部vision/schema通过。RGB与foveation micro-F1 0.320→0.333，但TP/召回保持4/20，Exact均0/8，逐交互F1没有变化；微小总体增量仅来自一个错误chair预测消失。热图与热图+foveation均0.320；一个误报消失、另一个误报出现，净效应为零。当前未观察到指代收益；样本为反复使用的旧交互，不能推断无效或泛化。完整报告 [完整画面 Foveation 小试](FOVEATION_FULL_FIELD_PILOT_20261106_zh.md)，对照查看器 `.local-sync/full_interaction_foveation_grounding_20261106/index.html`；原ID接口诊断 `.local-sync/full_interaction_foveation_20261106/index.html`。下一步应优先冻结未见交互并核查视觉点到scene ID的解码覆盖，再系统扫清晰孔径/外围保真度，不将热图读取准确率替代最终指代评价。

> **2026-11-06 恢复完整交互指代热图对照（最新断点）**：响应用户指出GT条件A/B和局部放大偏离完整指代目标，已改为12帧全画幅RGB序列＋完整场景候选＋早/中/近视觉热图。24旧交互首轮96条件结果、63个不同输入；真实热图Exact=无图=2/24，Micro-F1 37.14%/34.29%，差2.86点、交互配对区间[0,8.60]，空间镜像/时间反转同样接近，未确认真实热图信息带来收益。直接anchor-ID输出9次均空，停止且未作GT子集评分。接着拆分模型视觉点选择与全场景候选几何ID对应。8交互自适应接口回归：32条件/29输入＋8语言mention调用；真实/无图Micro-F1 30.77%/40.00%，Exact各1/8，空间镜像38.46%、时间反转26.09%；真实-无图区间[-21.08,0]。第二轮只有一条RGB全回退且无热图的交互，成绩差异仍属小样本旧数据回归，不作泛化结论。12/32视觉点行有效进入候选decoder，另有未覆盖mention；按类别/相机支持/距离阈值分别拒绝。GT只在每轮预测冻结后评分；用户交互referent十字只在推理后用于复核。全帧输入重建1152张、PTS/vision/decoder反事实核验；两轮查看器QuickJS检查通过；48个定向测试通过。Qwen 5.3视频RoPE时间组兼容补丁已测。报告 [完整交互指代与热图](FULL_INTERACTION_REFERRING_20261106_zh.md)，首轮 `.local-sync/full_interaction_referring_20261106/grounding_v2/index.html`，接口回归 `.local-sync/full_interaction_referring_20261106/grounding_v3/index.html`，哈希/核验 `round_summary.json`。所有交互已见、无独立留出，默认agent未替换。需在新交互冻结同一完整任务对照后才能判断收益。

> **用户纠正实验目标（2026-11-06）**：本轮采用referent中心预选A/B配对和局部放大只属辅助诊断，未验证完整指代能力。该范围已由本页最新断点覆盖；旧468次结果与manifest保留。


> **2026-11-06 用户纠正实验目标（当前优先，覆盖下方配对扩展建议）**：用户需要验证模型结合全局视觉与注意线索进行指代选取的能力，质疑GT条件A/B配对与局部放大替代完整任务。核对代码：原始候选框/mask来自当前帧的指令类别条件检测/分割；最新真实14配对则读取referent中心审计，先选弱目标提案再选同类干扰物，提示也限制到该类别与两候选。这是GT条件的受限诊断，不能作为完整指代选取的验证。最新局部板把整帧缩到320方图，主要显示预算给A/B细节与图形注意；选择局部是助手为降低读图难度做的实验调整，不是用户要求。将读取正反/空图作为主线，已偏离完整指代目标。后续主实验恢复原始指令、覆盖交互的整帧RGB/视频、真实注意视觉线索，在同一全局输入/预算/候选空间上比较有无热图，模型自行逐mention选择最终对象集合；GT仅用于输出后的原评价器与当前referent事后审计，不用于挑选候选、裁剪目标或限定二选一。既有referent GT可做最终集合评价，像素标注用于定位排错，不作为推进完整任务的必要前提。局部放大/读图配对仅保留为辅助诊断或单独消融，不能替代主评价；须记录实际整帧分辨率/视觉token，不把保留视野称作原始全像素无损。当前轮仅核对与纠正进度记录，尚未运行恢复后的完整指代对照；冻结468次输入/结果保持原样。


> **2026-11-06 热图可靠性配对控制与局部呈现（最新断点）**：新增脚本注入正反/空图机制控制与真实/无图/同类热量错换对照，RGB/候选/编号跨条件固定；312次冻结主试＋156次自适应局部回归，共468次本地8B，全部1024视觉token、vision/schema核验。局部RGB与图形注意同裁剪，图像性质保留，不传注意文本分数；正反都对20/24、空图24/24，前者仍未达预定90%。真实14配对来自6旧交互、标注条件筛选、中心落mask仅弱标签：局部版无图18/28、真实22/28、错图15/28；按交互聚类增益区间[0,44.44]百分点，不确认收益。3改善集中2交互，scene5/tank配对存在油罐/军用车辆混义；去掉该例的事后敏感性分析，改善全来自同一room2交互。5/14例配对gaze支持<10ms；250ms显示门控仅事后缓存策略诊断，不认证可靠性、未替换默认。53针对测试、468输入字节重现/请求/两查看器逻辑核验通过；无人工像素GT、无未见验证、无真实时间消融/最终评价。入口 `.local-sync/attention_reliability_20261106/summary.html`，报告 [热图收益可靠性](ATTENTION_RELIABILITY_20261106_zh.md)。下一步先核验对象/同类语义与mention时间，再冻结新交互真实/无/错关联/错时间对照。


> **2026-11-06 对象注意自动调研与三轮迭代（最新断点）**：调研SoM、Grounding DINO、SAM2、2026-04 gaze＋SoM交互预测论文，新增可见物体层，不把heat替换成文本分数。13旧交互39原生帧301检测/分割提案；207主三条件＋47同类对象热量交换，共254本地8B调用，均1024视觉token、schema/vision核验通过。加原始/对象热图各7/39帧确定选择改变；交换热量4/47页改变，无可靠准确率收益。mask承接25.23%质量、中心28.05%；0.25s窗口26.64%、2s25.23%，sigma0.5°也仅27.12%，缺口不限于长历史/宽核。4交互186帧36中段种子SAM2双向离线轨迹，原生注视累计；首末独立重检测42/72兼容，不当身份GT。35帧105个未承接gaze点提示区域备选全部保留、22个>25%画幅，无新增语义调用。推理后仅复用当前referent中心审计，91可投影中心26同类框覆盖，无图保留匹配21、两热图各19；是未标定/可见性未知的弱代理，不能称对象准确率。1021遥测记录无对象/Collider ID字段，仅几何hitPoint；建议采集端稳定ID＋实例mask。47针对测试通过，无最终evaluator、无未见验证、不自动删候选。入口 `.local-sync/object_attention_research_20261106/index.html`；重点 `study/tracks/index.html`。报告 [调研](OBJECT_ATTENTION_AUTORESEARCH_20261106_zh.md)／[工程实验](OBJECT_ATTENTION_EXPERIMENT_20261106_zh.md)。


> **2026-11-06 连续关注区域与指令筛选迭代（最新断点）**：复核旧4例双面峰，其中scene2/71晚段、scene4_room1/72晚段是同一热区跨面，不能称两个独立热点；另8个早晚时间段的多个半峰分量峰位于同一面，粗方向会合并。新增完整球面90%质量包络连通区域，跨经度/极点、不设top-k；13旧交互39段115区域，114条原生RGB，1画外失败保留，最大PTS差35.16ms，完整质量/残差保留。按时段匹配36代表点，8°方向时长覆盖67.98%→71.26%，不是物体准确率。六候选页15完成含5 schema失败后停止，另1请求中断；放大单区域39条×3条件117/117合规、本地8B每次1024视觉token/vision全核验，真实热图相对无图/反转各仅2/39相关性变化，检查部分21条完全不变，无可确认语义收益。无图仍共享gaze裁剪/源时间/原视频绿色标记，不是gaze-free。总132完成，42针对测试通过；未加载对象GT、不投影anchor、不自动删候选、无最终评价。全部115区域查看 `.local-sync/attention_regions_20261106/region_memory.html`，单区域对照 `single_region/index.html`，未标注表 `annotation_template.json`。报告 [连续关注区域与指令筛选](ATTENTION_REGIONS_AND_SCREENING_20261106_zh.md)。


> **2026-11-06 透视窗口与视觉筛选回接完成（最新断点）**：修复六面预览水平网格[0,2]→[-1,1]，旧104次经纬展开图模型结果不受预览修复影响。完整六面保留球面质量，RGB每窗口单一真实来源，标签/显示顺序打乱。13旧交互预分6开发7检查；308/308本地8B调用、1024视觉token/次、vision/schema全部核验。真热图联合/分组逐段均23/26时间段、早晚10/13；仅4例真正跨方向，联合真2/4/反转0/4，逐段真1/4/反转1/4，不能声称时间理解。交错逐段无图0/12，弃用；分组逐段拒答20/26。追加最多2方向回归保留最强峰24/26、27候选含1个半峰规则外候选、无图26/26空；但4例应保留双方向全部漏至少一个，top2不是top1准确率。按模型选择回接79条精确PTS原生RGB，最大误差22.05ms，未跑语义/对象/最终referent模型；来源可用率不是选对率。33针对测试、4查看器JS逻辑、哈希/时间/质量检查通过。报告 [透视注意筛选与RGB回接](PERSPECTIVE_ATTENTION_ROUTING_20261106_zh.md)；产物 `.local-sync/perspective_attention_20261106/`，优先看 `phase_layout_v2/index.html`、`multi_region/index.html`、`routed_visual_evidence.html`。没有独立未见验证，默认流程未替换。

> **2026-11-06 固定方向热图与头动视域试验已完成（最新断点）**：用户澄清热图应作为视觉注意重点帮助筛选，不能仅替换成文本分数；且累计视域大于单帧。新增固定参考球面方向密度、独立相机覆盖、带源索引的真实RGB角度图集和六面透视显示。24交互中13条/142帧时钟受支持，11条RGB回退；不加载GT、不投影anchor。头动演示可拖动相机视野白框并回查RGB来源，热图为整段离线数据，非实时前缀。13×4条件×2布局共104/104本地8B请求，1024视觉token/次、vision核验全部通过；热图只以图像输入。初版真实早/晚区域同时正确11/13、无图拒答3/13；改版10/13、拒答13/13。两版同批迭代无新留出；时间转移有信息的仅4例，反转各2/4正确，未证明时间/最终指代收益。27项针对性测试和3查看器JS逻辑通过。方向图未处理平移视差、遮挡和对象身份，图集不是三维全景重建。详见 [固定方向热图与视觉筛选](SPHERICAL_ATTENTION_20261106_zh.md)；产物 `.local-sync/spherical_attention_20261106/`，优先看 `head_motion_demo.html`。

> **2026-11-05 热图构造/呈现/使用扩展已完成（最新断点）**：实现按秒守恒的旧/中/新密度、支持/显示分离、多热点、质量等值轮廓、聚光、热图自适应尺度；模型仍每次只识别一个RGB局部类别。30旧帧只作回归，另3新交互9帧预先冻结；呈现234次+固定三段历史54次，共288/288本地8B请求、420视觉token/次、vision核验全部通过。轮廓/聚光/自适应尺度/原生历史均未显示稳定识别提升，不替换默认流程。新增按注视变化分段的原生历史缓存，保留当前投影画外证据：39查询中9个受影响，66条观测—查询配对、重叠窗口累计约7.24秒支持被保留，非去重时长、非识别收益。额外34张分段预览未跑模型；无跨帧对象ID或最终GT评价。18项针对性测试与四个查看器JS逻辑检查通过。报告 [热图新形式与历史记忆](HEATMAP_FORMS_AND_MEMORY_20261105_zh.md)；产物 `.local-sync/heatmap_forms_v2_20261105/`，看 `index.html`、`temporal_memory.html`、`offscreen_attention_memory.html`。标签仍为助手视觉复核，非人工GT。

> **2026-11-05 脚本组织区域实验已完成（最新断点）**：按用户“图像处理交给脚本、减少模型判断、热图待商榷”的约束，完成 10 交互×3帧、8呈现的本地8B对照，共240/240次；每次420视觉token、vision消费全部核验。先冻结助手区域复核标签，再做两轮开发、冻结参数后测试留出交互。18%局部裁剪开发11/15、留出9/15；RGB为7/15、6/15；修正foveation为6/15、7/15；历史热图叠加为6/15、4/15。标签不是人工GT，非最终指代准确率；快速头动收益未证实。新增空间清晰孔径、可恢复实验入口与脚本数值时序证据；30帧×3历史段共76张局部预览，无新增模型调用/对象身份合并。7项针对性测试通过，默认完整流程未替换。详见 [脚本组织区域语义实验](SCRIPTED_REGION_SEMANTICS_20261105_zh.md)；产物 `.local-sync/scripted_region_semantics_20261105/`，可看 `index.html` 与 `temporal_viewer.html`。

> **用户最新约束与分工草案（2026-11-05，覆盖此前优先级建议）**：用户明确：图像处理交给脚本、减少模型判断、热图作用待商榷。以下为据此拟定的分工草案：不把读热图坐标、识别时间颜色、反推foveation中心当作主任务。脚本负责统一时钟/姿态、有效性检查、gaze数值汇总、图像裁剪/增强及带时间索引的证据组织；模型集中识别对应RGB内容、比较对象并结合语言mention，语义身份/跨帧对象对应仍属需验证部分。热图的作用尚未决定：可以是脚本内部的空间/时间权重，也可以是可选模型视觉输入，需按真实任务收益对照；不预设必须叠加、必须让模型解释颜色。保留头动/时序研究动机，不以单一热点折叠整段交互。此前颜色读取2×2仅是可选调试，不再作为主线必经步骤。该约束确认阶段仅更新实验约定；随后脚本组织区域实验的实现与模型调用见上方最新断点。

> **2026-11-05 热图时序初试已完成**：固定5交互×12帧×7条件，35/35本地8B请求，实际均2520视觉token，真实vision输入追踪全部通过。即时/累计热图和即时foveation中心命中均0/56；分时热图4/56（11帧重复固定坐标），组合图5/56且出现手部混淆；三种时间颜色条件旧/新同时命中均0/24。独立醒目合成颜色两组在12帧提示中也不输出旧/新坐标；单帧简化提示可定位两色，误差约13px。当前优先拆解cue读取与跨帧关联；帧数/提示是混杂因素，未证明最终指代收益。详见 [初试设计与结果](HEATMAP_TEMPORAL_PILOT_20261105_zh.md)。

> **2026-11-05 扩展样本验证**：固定24交互（新增21条）、8子场景各3条、每交互12帧，24/24完成；288帧、684条仅referent投影范围核对通过。候选时钟8条通过，另5条使用有RGB支持的原时钟，11条回退RGB。21条可作同交互低/高运动比较的样本中，20条快速转动背景残差更高；没有人工像素GT，不报告定位准确率。详见 [扩展24交互报告](PROJECTION_EXPANSION24_20261105_zh.md)。

> **2026-11-05 最新工程进度**：审计、projected-2D 图像准备与独立 PTS 诊断重投影共用同一注意时钟/姿态选择；审计仅保留当前交互的标注 referent 投影，拟合结束后才加载 GT。三个固定交互/12张真实帧的跨入口核对通过；135项测试中134通过、1跳过。详见 [时钟统一与 referent 投影验证](TIME_ALIGNMENT_REFERENT_AUDIT_20261105_zh.md)。此项尚无模型性能提升结论。

> 当前视觉模块完整审阅见 [2026-10-22 视觉全过程报告](VISUAL_END_TO_END_REPORT_20261022_zh.md)。下文 2026-10-21 gaze pilot 是历史三帧完整系统实验，不代表最新密集视频或热图/空间图集输入。其指标以保存的 `pilot20_corrected/summary.json` 为准；早期文档表格曾记录不一致数值。

## 2026-11-03 当前状态摘要

最新代码、运行和限制的完整记录见 [视觉与几何实验进度（2026-10-22 至 2026-11-03）](VISUAL_GEOMETRY_PROGRESS_20261103_zh.md)。

- **默认完整流程仍在**：Referential → scene-local 候选 → 时间帧 → RGB/gaze/Hand → Visual → Coordinator → 原 evaluator。
- **新视觉模块未接回最终评价**：密集视频、heatmap/foveation 配对、视觉组织 probe 都停在 Visual，不能报告最终 Any-hit/Exact/F1。
- **已跑通但未证明有效**：8B 100 条密集视频 Visual（仅 2 个 mention 有正向候选证据）、8B INT8 projected-2D pilot20（几何为 PROVISIONAL）、PTS 姿态诊断（13/20 validated）。
- **未完成**：30B 密集视频 64/100；30B projected-2D 仅准备 100 样本/609 行 manifest；cue validation 在第一个条件后中断。
- **已验证链路**：heatmap/foveation 图片确实进入视觉编码器；单帧热图粗象限 3/3；但视频 cue probe 的 cue 报告为 0/96，foveation 非零焦点检测 0/3。
- **不能声称**：任何视觉线索已稳定提升最终指代性能；旧 H_local 的 +0.011 Micro-F1 是小样本、低有效 gaze 覆盖，且 Coordinator 同时收到数值 gaze。

## 研究设想

实验大方向保持不变：从原始指令中提取所有 mention，再结合每条 mention 对应时间窗口内的 RGB、gaze、手势和场景候选信息，选择具体对象集合。系统输出原 anchor ID 集合，并沿用 TriModal-Referring 的评估函数。

**热图的核心动机**：不同于静态场景，第一视角交互视频同时存在头部运动与跨帧时序变化；同一注视对象会因相机转动在图像上移动，逐帧原始 gaze 数值也难直接表达“这段时间注意力落在哪里、如何转移”。因此希望把经时间/相机姿态对应的 gaze 轨迹呈现在各自 RGB 坐标中，并保留短时历史，降低模型同时从头动与时间变化中重建注意轨迹的负担，帮助其结合动作阶段和语言 mention 辨认 referent。热图是弱的时空注意证据，不是目标标签；“能读到热点”与“头动下的几何已校准”及“最终指代得到改善”是三个独立验证目标。目前对齐诊断显示快速转动时敏感度和背景残差更高，故该动机尚未被结果证实，时钟不可靠时仍应回退 RGB。

## 当前实现

1. `agents.py` / `mention_mapping.py`：指令纯文本解析；保留原文 span、角色、关系、数量和共指；场景内候选映射；部件沿用父对象；显式实例 ID 单独处理；嵌套父对象去重。
2. `asr.py` / `preprocess.py`：ASR 只作为辅助时间；事件基础帧不会被 ASR 删除；offset 超过视频时长 30% 时回退全视频并记录原因。
3. `visualize.py` / `vision_reasoning.py`：真实 RGB、二维 gaze heatmap、Hand RGB cue、候选投影提示和逐 mention Visual；最终使用 closed-set coordinator。
4. `temporal_focus.py`：可选局部时间窗口实验。主窗口无有效证据时扩展到事件窗口，尚未替代默认策略。
5. `evaluate.py` / `run.py`：复用原场景 GT 和评估口径，同时计算 Any-hit、Exact-set、micro precision/recall/F1。

## 2026-10-21 Gaze 呈现试运行

沿用 `python -m MultiAgent.run_v3`，新增 `--visual-study temporal`，比较同一 20 条固定 pilot、每例相同 3 帧的五组：R、H_inst、H_local、F_inst、F_local。8B Referential、候选映射、direct event plan、Hand 原 RGB 观察及 Coordinator 提示/规则/图片均冻结；只改变 Visual 收到的 RGB 呈现，最终集合仍走原 evaluator。

| 组别 | Any-hit | Exact-set | Micro-P | Micro-R | Micro-F1 |
|---|---:|---:|---:|---:|---:|
| R | 0.750 | 0.200 | 0.677 | 0.438 | 0.532 |
| H_inst | 0.750 | 0.200 | 0.724 | 0.438 | 0.545 |
| H_local | 0.800 | 0.200 | 0.759 | 0.458 | 0.571 |
| F_inst | 0.750 | 0.200 | 0.808 | 0.438 | 0.568 |
| F_local | 0.650 | 0.200 | 0.731 | 0.396 | 0.514 |

H_local 在该 pilot 的 Any-hit 与 Micro-F1 最高，但五组 Exact-set 相同；时钟保护拒绝 13/20 例的 gaze/video 对齐，只有 7/20 例至少一帧生成有效投影热图，其余明确保留 RGB 并纳入评价。因此不把结果解释为稳定提升。Coordinator 在 100 个组别事件中有 53 个最终集合不同于 Visual 融合前集合；42 个 Coordinator 空选择沿用既有 pipeline 输出。错误、漏选、额外对象和同类实例候选混淆均在逐样本报告中。

运行、输入图、固定样本、模型原始请求/响应缓存、几何检查和逐样本预测位于 [`pilot20_corrected`](../runs/visual_evidence_8b_20261021/pilot20_corrected/RESULTS.md)；详细边界与命令见 [`AUDIT.md`](../runs/visual_evidence_8b_20261021/pilot20_corrected/AUDIT.md)。几何仅做 frustum 投影；没有同步深度、可重放 mesh 或动态对象变换，遮挡与历史点的对象身份都未验证。本轮不构建全景或空间图集，也不声称 foveation 加速推理。

## 关键结果

### unified V3 20 条样本

- Any-hit：17/20 = 85.00%
- Exact-set：7/20 = 35.00%
- Micro-F1：61.90%

### 跨场景 smoke 16 条样本

- scene1：Any-hit 50%、Exact-set 0%
- scene2：Any-hit 100%、Exact-set 0%
- scene3：Any-hit 100%、Exact-set 100%
- scene4 四房间合计：Any-hit 100%、Exact-set 62.5%
- scene5：Any-hit 50%、Exact-set 50%
- 合计：Any-hit 87.5%、Exact-set 50%、Micro-F1 67.53%

49 个 mention 中 46 个进入候选池；40 个 GT 对象全部在候选池中。因此 smoke 中的主要错误是后续实例辨别、漏选和额外对象，而不是 GT 对象完全无法映射。

## 最近的局部时间实验

`--mention-focus` 只用于验证时间隔离，不是当前默认配置。四条冻结输入对照：

| 指标 | 默认 | mention focus |
|---|---:|---:|
| Any-hit | 100% | 100% |
| Exact-set | 50% | 50% |
| Micro-F1 | 66.67% | 64% |

它修正了重复 chair 的串时，但没有改善具体实例编号，说明当前更需要核查投影与同类对象身份，而不是继续增加防御性规则。

## 当前优先级

- 保持核心流程简单：mention 解析、场景映射、时间对应、RGB 多模态判断、集合合并。
- 修正模块应是一次针对同类候选的多模态复核，不依赖 GT 规则，也不默认两个相同词组必须指向不同对象。
- 时间局部化保留为开关；如果不能提高 Exact-set，不替换默认流程。
