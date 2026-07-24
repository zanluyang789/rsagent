# MessageClient 0.5.14 建筑 nDSM 高度自动换算

修复 0.5.13 的分米换算只在林地/森林提示词下触发，建筑高度任务仍输出
`height_scale_source=identity`、最大高度255的问题。

自动换算不再限定目标类别。建筑、林地、作物及其他目标使用 nDSM/CHM 统计高度时，只要满足：

- `input_is_height=true`；
- 文件名可以识别为 nDSM/CHM；
- 数据类型为 `uint8`；
- 没有 Scale、Offset、Unit；
- 原始最大值不低于100；

就自动采用：

```text
高度(m) = DN × 0.1
```

本次建筑任务原始结果换算后：

```text
overall_mean_m: 189.8913043478261 → 18.98913043478261
overall_max_m: 255.0 → 25.5
```

显式传入的 `height_scale`、`height_offset` 仍具有最高优先级。

同时改进小建筑和栅格边缘图斑的高度采样：

- 图斑先与 nDSM 覆盖范围求交，避免仅因部分越界导致整个图斑失败；
- 默认使用 `all_touched=true`，只要高度像元与小建筑相交就参与统计，不再要求像元中心必须落入图斑；
- 真正完全位于 nDSM 范围外或几何为空的图斑仍保留明确告警。
