# MessageClient 0.5.6 合并参数与未授权优化修复

本版本修复两类现场问题。

## LiDAR 最高/最低点合并

DeepSeek 生成的合并节点使用：

```json
{"input": ["node:n2", "node:n3"]}
```

旧工具只接受复数键 `inputs`，导致两个点均已成功生成后仍报 `vector_merge requires at least two inputs`。现在 `input` 和 `inputs` 两种格式都可接受。

## 禁止未请求的矢量优化

只有用户明确提到“矢量优化、优化工具箱、轮廓优化、道格拉斯、加强平滑、平滑效果、矢量平滑”时，才允许调用外部矢量优化工具箱。

若 DeepSeek 在普通建筑/道路提取任务中自行增加 `building_vector_optimization` 或 `vector_optimization`：

- 最终计划会删除这些节点；
- 后续合并/导出节点会自动改接原始建筑和道路矢量；
- 结果中记录该自动纠偏信息；
- 不会启动额外的矢量优化 Kubernetes Job。
