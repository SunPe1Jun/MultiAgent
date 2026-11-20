# Frame-First 56 帧指代定位实验（2026-11-19）

## 进度

实验状态为完成。使用固定随机种子 `20261119`，从此前实验排除的可评价交互中抽取 200 条，覆盖 scene1、scene2、scene3、scene5 各 40 条，以及 scene4 四个房间各 10 条。每条事件最多抽取 56 张时间排序 RGB 帧，分辨率为 448×448。系统先按语音时间线或整段事件上下文组织 mention 的候选帧，执行逐 mention 首轮定位，并对未返回点或点落在检测框外的 mention 执行重试。

## 结果

| 阶段 | Point TP | FP | FN | Precision | Recall | Point@100 F1 |
|---|---:|---:|---:|---:|---:|---:|
| 首轮 | 74 | 593 | 381 | 0.1109 | 0.1626 | 0.1319 |
| 重试后 | 91 | 576 | 364 | 0.1364 | 0.2000 | 0.1622 |
| 同 200 条历史 Experiment 2 Qwen3-VL-8B | 100 | 331 | 341 | 0.2320 | 0.2268 | 0.2294 |

重试覆盖 207 个 mention，其中 115 个从无有效点变为有效点。首轮有效点状态为 460 point、83 no_box、123 point_outside_box、1 invalid_box；重试后为 575 point、56 no_box、35 point_outside_box、1 invalid_box。200 条均至少有 3 张时钟/相机姿态同步可用的候选帧。时钟拟合状态为 107 `VALIDATED_CANDIDATE`、93 `CLOCK_UNCERTAIN`，不确定时回退到 metadata/telemetry 起点偏移且不外推。

模型共选择 926 个帧 ID。多 mention 事件中所有 mention 复用同一帧的事件数从 35 降至 24。精确坐标重合对数为 60→61，审计未发现不同标注目标共享完全相同坐标的重合对。

## 评价边界

Point@100 使用所选源帧上的 3D anchor 投影代理坐标，以 100 源图像像素为阈值，按点集合评分。它不是 mention 到 anchor 身份的逐项准确率，也不能证明语义目标身份正确。GT 用于选取有可评价标注的样本，并在模型输出冻结后生成投影 GT 评分；GT 位置、身份和数量未进入模型输入。

与历史 Experiment 2 的同事件比较使用既有预测及其记录，不是同输入、同帧条件的配对消融。56 帧方法的重试分数高于自身首轮，但低于该历史结果。实验尚未验证增加帧数本身带来性能收益，也没有独立留出集上的结果。

## 代码与数据

独立入口为 `tools/run_200_frame_first_grounding.py`，阶段为 `prepare`、`transcribe`、`align`、`infer`、`score`。运行依赖本仓库的 MultiAgent/TriModal/V3dMD 数据与模型/API 环境，以及 `tools/run_speech_panel_retry.py`、`tools/run_dynamic_occurrence_grounding.py`、`tools/run_synced_panel_grounding.py`、`tools/audit_synced_panel_grounding.py`。

原始运行日志、逐事件输入与响应、图像及预测评分明细保存在本机 `.local-sync/frame_first_grounding_200_20261119/`，未纳入 Git。机器汇总 `summary.json` 是指标来源。报告只摘要结果，避免把原始响应或本地数据路径随代码发布。

该方法作为新增研究入口保存。原始 `run_v3`、HEAT_CROP 及动态面板方法和历史结果继续保留，默认流程未切换。
