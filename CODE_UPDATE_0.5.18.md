# MessageClient 0.5.18 节点级断点续跑

增加工作流节点检查点，避免下游步骤失败后重新执行耗时的影像复制和模型预测。

## 新任务检查点

每个节点成功后，在任务输出目录写入：

```text
.agent-checkpoints/<node_id>.json
```

检查点记录节点参数、输入文件路径/大小/修改时间、模型注册配置和成果 URI。再次向同一输出目录提交
相同输入与工作流时，只有检查点之后尚未成功的节点会执行。输入、参数或模型配置变化时，检查点指纹
不匹配，智能体会自动重新计算。

默认开启，可通过以下方式强制关闭：

```text
AGENT_RESUME_ENABLED=false
```

或在任务参数中传入：

```json
{"resume": false}
```

## 现场旧任务恢复

`KAFKA_TASKID_367` 由旧版本运行，没有检查点文件，但已经生成：

```text
/41/share/ars/3/423/output/building_height_height_stats.shp
```

0.5.18 会检查同目录的 `error.log` 和已有高度矢量。确认上次仅在 `building_floors` 节点失败后，
直接把高度矢量恢复为 `building_height` 节点结果，跳过：

```text
影像汇集 → 模型预测 → 建筑矢量化 → 高度统计
```

随后只执行楼层反演和报告生成。
