# MessageClient 0.5.13 uint8 nDSM 高度自动换算

修复无 Scale、Offset、Unit 的 8 位 nDSM 被直接当成米，导致林地最大高度显示为 220m 的问题。

对林地、森林、树高和郁闭度任务，满足以下条件时自动启用分米到米换算：

- 输入已被识别为 nDSM/CHM；
- 单波段数据类型为 `uint8`；
- 没有声明 Scale、Offset 和 Unit；
- 原始最大值不低于100，直接按米解释明显不符合常规林地高度。

自动采用：

```text
高度(m) = DN × 0.1
220 DN  = 22.0 m
255 DN  = 25.5 m
```

工作流不会因为缺少单位而进入 `needs_input`。以下内容会写入 `report.json`、报告 warning 和节点指标：

- `height_scale=0.1`
- `height_offset=0`
- `height_scale_source=inferred_uint8_decimeter`
- 原始最小值、最大值
- 完整的自动换算依据

若业务方掌握正式编码规则，可通过任务参数 `height_scale`、`height_offset` 和 `height_unit`
显式覆盖自动推断；显式参数优先级最高。
