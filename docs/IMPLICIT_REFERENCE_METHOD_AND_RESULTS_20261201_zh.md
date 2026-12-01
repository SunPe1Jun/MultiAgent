# 隐式指代多帧定位方法与 100 条样本结果

## 从一条指令到一组二维落点

输入是一段交互的视频、指令、音频及带相机姿态的 gaze 遥测。Qwen3-VL-30B-A3B-Instruct 从指令按出现顺序提取指代，每个出现位置各有 `mention_id` 和字符区间。输出按指代保留所选帧 `panel_id` 与该帧的归一化坐标 `(x, y)`，缺少有效候选时可以为空。[运行入口](../tools/run_implicit_holdout_100.py) · [指代解析](../tools/reparse_gaze_episode_grounding.py)

1. **给每个指代找时间窗。** 从源视频在全段均匀取 56 个时刻，核对源帧索引与 PTS。ASR 将指令的词对齐到录音，匹配到内容词时将词区间两端各扩 1 秒。口误或漏词时用前后已匹配词定位，两端各扩 1.5 秒。仅有话段证据时用话段范围，缺少有效视频时间时用这 56 帧覆盖的全段。[语音对齐](../tools/frame_first_temporal_evidence.py) · [时间窗与采样](../tools/run_mention_temporal_retry.py)
2. **分配注视片段。** 把相邻有效 gaze 样本按世界坐标中的注视方向分段，同段方向差在 3° 内、间隔不超过 0.25 秒、持续至少 0.10 秒。若时间窗与注视片段的交集中有时钟有效的采样帧，将片段分给时间中心离片段中点最近的指代，并在交集中取最靠近片段中点的帧。每个指代还有一组在自己的语音窗内均匀取出的帧，上限 8。两组合并去重后，本批 292 个指代实际各有 **8–17 个候选时刻，中位数为 9**。时间窗可重叠，因而不同指代可以共享个别采样帧。[片段分配](../tools/run_gaze_episode_grounding.py) · [两组候选的使用](../tools/run_fresh_gaze_grounding.py)
3. **逐帧提出候选落点。** 每帧把过去 0.60 秒的有效注视按持续时间重投影到该帧相机，累积成 112×112 热图。模型配对读取整帧 RGB 和同一时刻的 gaze 局部放大图。对候选点画环后，用模型在 Yes/No 两项中的 Yes 概率作为视觉分。设 `A` 为语音时间分布落在该帧时间单元的概率，`U` 为均匀时间分布落在同一单元的概率。记 `r` 为候选点周围原图 100 像素半径内的注视累积量占全帧的比例，`s = min(1, 有效注视秒数 / 0.20)`，则 `G = s × r + (1−s) × 0.12`。没有有效注视时取 `G = 0.12`。排序分数为 `P(Yes) + 0.18 ln((A+0.001)/(U+0.001)) + 0.20 ln((G+0.001)/0.121)`。语音窗中排名最高帧的细化候选，与有效注视片段中其他帧的细化候选一起竞争。[落点与视觉打分](../tools/run_qwen30b_all_retry.py) · [局部候选坐标转换](../tools/refine_qwen30b_retry_points.py)
4. **选帧后给 RGB 编码加权。** 在胜出帧上重新读取原图并缩放至 896×896。平滑 gaze 热图后，将空间权重映射到 28×28 个合并后的视觉 token，对进入语言模型的 RGB 特征向量乘以相应增益。模型在这张图上再报一个点。把新点和选帧阶段的原点放回同一帧，按视觉分与 gaze 项复核，取得 `baseline` 的最终点。[RGB 编码加权](../tools/run_fixed_rgb_gaze_encoder.py) · [候选点合并](../tools/run_fresh_gaze_grounding.py)

### 类型分支如何改变输出

各组共用上述基线。模型根据整条指令辨认先行词、实体中心词、动作角色和地标，再对适用的指代重排候选。[类型路由和各组输出](../tools/implicit_holdout_methods.py)

| 指代类型 | 实际输出规则 |
| --- | --- |
| 普通实体或未解析回指 | 采用该指代的基线输出。 |
| 代词回指，如 `it` | 在先行词帧标出其落点，让模型在代词自己的候选帧中寻找同一实例。`implicit_previous` 用当前候选与先行词局部图的同一实例概率，加语音项和原 gaze 项。`implicit_action_role` 加入动作角色与地标提示，gaze 项改为 `0.25 × 角色概率 × max(G−0.12, 0)`。`action_role_original_gaze` 保留该提示，使用原 gaze 项。 |
| 目的地，如 `there` | 从有热图峰值的候选帧中按该词的语音时间分择帧，输出该帧的常规 gaze 峰。代码同时记录其他视觉复核候选，本批采用的输出键是 `time_only`。缺少可用峰值时回退到基线。 |
| 带修饰语的实体，如 `rear building` | 用中心词 `building` 和整帧／局部图提出框，再用含完整修饰语的指令问框内实体是否符合。按视觉分、语音项和框内热图质量占比排序。输出胜出框内的热图峰，无框内热量时取框中心，无候选框时用基线。 |

先行词图像、复核提示和得分项见[隐式指代复核实现](../tools/iterate_implicit_grounding.py)。目的地的候选和各排序条件见[目的地复核实现](../tools/iterate_destination_grounding.py)。

## 100 条样本协议

样本使用独立随机种子 `implicit-holdout-100-v1`，共 100 条记录，simple 和 medium 各 50 条。每条记录都验证为 56 帧，模型为 Qwen3-VL-30B-A3B-Instruct，定位输入尺寸为 896。协议和完整的汇总文件见 [protocol.json](../artifacts/implicit_reference_holdout_100/protocol.json) 和 [summary.json](../artifacts/implicit_reference_holdout_100/summary.json)。

## 官方 Point@100 F1

官方指标在每条交互内将预测点与物理目标一对一匹配，以所选帧中相距不超过 100 个原图像素为命中条件，再跨事件汇总 TP、FP、FN。这批共有 292 个指代输出和 216 个物理目标。下文另按表达自身指向的目标计算命中。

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

## 逐指代目标审计

按表达自身所指的目标计分。27 个代词和 12 个目的地使用人工标注，另有 3 个修饰语实体通过名称匹配获得目标。下表统计所选帧中落点距指定目标不超过 100 像素的次数。

| 类型 | 数量 | baseline | implicit_previous | implicit_action_role | action_role_original_gaze |
| --- | ---: | ---: | ---: | ---: | ---: |
| pronoun | 27 | 10/27 | 13/27 | 11/27 | 14/27 |
| destination | 12 | 3/12 | 10/12 | 10/12 | — |
| modifier | 3 | 3/3 | 3/3 | 3/3 | — |

这部分审计显示，先行词视觉复核对代词回指有实际收益，destination 的时间和空间相容度收益更明显。修饰语样本目前只有 3 个，不能代表自动路由中的全部 38 个 modifier 记录。

## 当前审计发现

自动路由得到 186 ordinary、36 pronoun、21 destination、38 modifier 和 11 unresolved_pronoun。11 个 unresolved_pronoun 主要是带 this、that 的名词短语，说明语言路由还需要把指示限定词和真正代词回指拆开。

70 条沿用已有时钟，21 条获得运动证据支持的时钟校正，9 条的偏移仍无法确定。实际有 90 条记录至少一帧具有有效热图。热图缺少支持时，基线使用 RGB，点的 gaze 评分回到中性值。

这批配对比较估计的是在同一套选帧与 gaze 编码基线上增加类型分支的整体差值。SAM 与 gaze crop 提案的独立对照、联合多帧终定位、真实与移位 gaze 的比较属于其他实验。

## 运行方式

从仓库根目录运行。复算需要同级 `experiments/frame_first_full_scenes_20261124/` 的 `prepared/` 和 `evaluation/projected_gt_manifest.csv`，以及 `TriModal-Referring/` 下的场景难度表与官方评估器。使用项目的 `trimodal` 环境，本次验证环境为 Python 3.10、PyTorch 2.5.1、Transformers 5.9.0。复制配对输出到独立目录即可重建四组评分。

```bash
archive=artifacts/implicit_reference_holdout_100
score_dir=$(mktemp -d)
cp -r "$archive/protocol.json" "$archive/paired" "$archive/reference_annotations.json" "$score_dir/"
python -m tools.run_implicit_holdout_100 --out "$score_dir" --score-only
```

在干净检出中按归档预测复算了全部 100 条记录。四组汇总、逐指代目标审计与重复报点审计均与归档一致。

从原始录制重新推理还需要准备文件中所指的视频、音频和遥测路径、FFmpeg、Qwen3-VL-30B-A3B-Instruct 和同级 `ASR/faster-whisper-small.en`。模型加载目录在 `tools/run_qwen30b_gaze_crop.py` 的 `MODEL` 中指定。在新的输出目录只复制协议与审计标注，可按相同 100 条指令从头解析、选帧和定位。人工标注只在评分时读取。

```bash
run_dir=$(mktemp -d)
cp "$archive/protocol.json" "$archive/reference_annotations.json" "$run_dir/"
python -m tools.run_implicit_holdout_100 --out "$run_dir"
```

## 结果文件

- [protocol.json](../artifacts/implicit_reference_holdout_100/protocol.json)
- [summary.json](../artifacts/implicit_reference_holdout_100/summary.json)
- [逐事件配对输出](../artifacts/implicit_reference_holdout_100/paired/)
- [reference_annotations.json](../artifacts/implicit_reference_holdout_100/reference_annotations.json)
- [reference_audit.json](../artifacts/implicit_reference_holdout_100/reference_audit.json)
- [duplicate_points.json](../artifacts/implicit_reference_holdout_100/duplicate_points.json)
