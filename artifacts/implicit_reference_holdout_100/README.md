# 100 条隐式指代对照产物

该目录保存 `implicit-holdout-100-v1` 的固定协议、逐事件配对输出和评估汇总。100 条记录均使用 56 个均匀采样时刻，模型为 Qwen3-VL-30B-A3B-Instruct。

- `protocol.json` 固定样本、分层和评估设置
- `paired/` 保存每条记录的 baseline、先行词复核和动作角色复核输出
- `summary.json` 保存官方 Point@100 F1、scene、difficulty 和路由统计
- `reference_audit.json` 保存逐指代目标审计结果，涵盖人工标注与通过名称匹配确认的目标
- `reference_annotations.json` 保存人工审计标注
- `duplicate_points.json` 保存重复报点审计

完整方法说明见 [`docs/IMPLICIT_REFERENCE_METHOD_AND_RESULTS_20261201_zh.md`](../../docs/IMPLICIT_REFERENCE_METHOD_AND_RESULTS_20261201_zh.md)。
