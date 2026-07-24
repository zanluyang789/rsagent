# MessageClient 0.5.19 旧高度成果直接续跑与复制诊断

## 旧任务续跑增强

0.5.18 对检查点上线前的旧任务恢复较保守，依赖旧 `error.log` 或完整的临时影像汇集目录。后续重试
可能覆盖 `error.log` 或留下不完整临时文件，造成恢复未命中并重新执行影像复制和模型预测。

0.5.19 改为直接检查规划所对应的确定性成果：

```text
<DATA_OUTPUT_DIR>/building_height_height_stats.shp
```

只要该 Shapefile 及 `.shx/.dbf` 完整可读、包含 `avg_h_m` 字段，并且当前光学/nDSM 源文件没有晚于
该高度成果，就将其恢复为 `building_height` 节点结果。恢复不再依赖旧错误日志或临时影像目录。

## 影像复制错误诊断

当符号链接、硬链接和普通复制全部失败时，错误现在会报告：

- 底层 `OSError` 类型和原始内容，例如 `Permission denied`、`No space left on device`。
- 待复制源文件大小。
- 输出文件系统剩余字节数。

复制失败产生的残缺目标文件会自动清理，避免继续占用输出空间。
