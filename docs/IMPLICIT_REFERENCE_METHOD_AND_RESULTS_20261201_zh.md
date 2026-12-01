# 隐式指代多帧定位方法与 100 条样本结果

## 提交内容

本次提交整理当前采用的 56 帧多模态定位链路。主入口是 `tools/run_implicit_holdout_100.py`，它调用逐指代的语言路由、时间窗口筛选、先行词复核、动作角色复核和官方 Point@100 评估。

实现依赖的工具文件和 `MultiAgent` 模块按导入闭包一并提交。已有工作区中与其他实验相关的文件没有纳入本次提交。

## 当前方法

每条记录固定使用 56 个均匀采样的视频时刻。每个指代表达单独解析，ASR 为其提供词级或邻近词级的粗时间范围。语音对齐不可用时，方法保留 utterance 级时间证据，避免把转录口胡直接当成样本错误。

每个指代都独立生成候选时段。候选预算为 8 帧，包含均匀覆盖帧、ASR 时间相容度高的帧和模型在 56 帧视频上提出的相关帧。帧评分沿用当前公式

```text
frame_score = visual_score
            + 0.18 * log((speech_mass + 0.001) / (uniform_mass + 0.001))
            + 0.20 * log((gaze_overlap + 0.001) / (0.12 + 0.001))
```

其中 gaze overlap 来自候选点或候选区域与该帧 gaze 热图的相容度。每个指代只在自己的候选帧集合中复核，最终再从该集合中选一个定位点。不同指代可以得到不同的候选帧集合。

路由按指代类型分支处理。

| 路由 | 当前处理 |
| --- | --- |
| ordinary | 沿用 56 帧基线定位 |
| pronoun | 读取先行词定位，在候选帧中寻找同一实体，并分别计算 identity、gaze 和 action-role 复核结果 |
| destination | 使用 here 或 there 的时间相容度和 gaze 时序，复核可行的目标位置 |
| modifier | 从实体头名词候选框开始，结合整帧视觉、gaze 区域质量和修饰语复核 |
| unresolved_pronoun | 当前路由中的保留类别，主要包含 this cargo、that person 一类带指示限定词的名词短语，后续应独立处理 |

评估同时保留 `action_role_original_gaze` 控制项。它使用动作角色判断，但恢复原始 gaze 评分，用来区分动作角色复核和 gaze 权重变化的收益。

## 100 条样本协议

样本使用独立随机种子 `implicit-holdout-100-v1`，共 100 条记录，simple 和 medium 各 50 条。每条记录都验证为 56 帧，模型为 Qwen3-VL-30B-A3B-Instruct，定位输入尺寸为 896。协议和完整的汇总文件见 [protocol.json](../artifacts/implicit_reference_holdout_100/protocol.json) 和 [summary.json](../artifacts/implicit_reference_holdout_100/summary.json)。

## 官方 Point@100 F1

| 方法 | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 124 | 168 | 92 | 42.47% | 57.41% | 48.82% |
| implicit_previous | 129 | 163 | 87 | 44.18% | 59.72% | 50.79% |
| implicit_action_role | 128 | 164 | 88 | 43.84% | 59.26% | 50.39% |
| action_role_original_gaze | 129 | 163 | 87 | 44.18% | 59.72% | 50.79% |

`implicit_previous` 相对 baseline 增加 5 个 TP，减少 5 个 FP，F1 提升 1.97 个百分点。按事件键使用 `scene,row_index` 去重后，100 个事件中 10 个事件增加 1 个 TP，5 个事件减少 1 个 TP，其余 85 个事件不变。收益主要来自 scene2，8 个事件改善、2 个事件回退，净增加 6 个 TP。

按难度统计如下。

| 方法 | simple F1 | medium F1 |
| --- | ---: | ---: |
| baseline | 50.00% | 48.03% |
| implicit_previous | 50.00% | 51.32% |
| implicit_action_role | 50.00% | 50.66% |
| action_role_original_gaze | 50.00% | 51.32% |

## 人工指代审计

人工审计覆盖 27 个代词回指、12 个 destination 和 3 个修饰语实体。结果是命中目标自身的比例。

| 类型 | 数量 | baseline | implicit_previous | implicit_action_role | action_role_original_gaze |
| --- | ---: | ---: | ---: | ---: | ---: |
| pronoun | 27 | 10/27 | 13/27 | 11/27 | 14/27 |
| destination | 12 | 3/12 | 10/12 | 10/12 | — |
| modifier | 3 | 3/3 | 3/3 | 3/3 | — |

这部分审计显示，先行词视觉复核对代词回指有实际收益，destination 的时间和空间相容度收益更明显。修饰语样本目前只有 3 个，不能代表自动路由中的全部 38 个 modifier 记录。

## 当前审计发现

自动路由得到 186 ordinary、36 pronoun、21 destination、38 modifier 和 11 unresolved_pronoun。11 个 unresolved_pronoun 主要是带 this、that 的名词短语，说明语言路由还需要把指示限定词和真正代词回指拆开。

本批样本中 90 条记录至少有一个有效 gaze 热图，10 条没有 active heat。时钟审计得到 21 条 motion_supported，9 条仍 unresolved。代码会保留原始 gaze 和恢复后的 gaze，避免在时钟不确定时丢弃对应时段。

本次 100 条对照没有把 SAM 掩膜或大模型 gaze crop 候选作为独立条件重新跑一遍，也没有把 56 帧联合视频终定位作为官方主结果。它们仍保留在同一工作区的历史实验脚本中，当前提交的主结果只对应上述三种路由和一个动作角色控制项。这样可以把本次方法收益归因到指代路由、时间窗和候选点复核。

## 运行方式

在已有准备好的 56 帧数据、ASR 模型和实验目录下，可以先按协议重新计算得分。

```bash
python -m tools.run_implicit_holdout_100 \
  --out /path/to/implicit_reference_holdout_100 \
  --score-only
```

重新生成缺失的推理结果时去掉 `--score-only`。运行依赖现有实验数据目录和本地 Qwen3-VL 权重，本次提交包含方法代码和审计产物，没有把视频、gaze 原始数据或模型权重复制进仓库。

## 结果文件

- [protocol.json](../artifacts/implicit_reference_holdout_100/protocol.json)
- [summary.json](../artifacts/implicit_reference_holdout_100/summary.json)
- [reference_audit.json](../artifacts/implicit_reference_holdout_100/reference_audit.json)
- [duplicate_points.json](../artifacts/implicit_reference_holdout_100/duplicate_points.json)
