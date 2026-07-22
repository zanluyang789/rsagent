# MessageClient 0.5.3 CRS 非阻塞规划修复

本版本修复道路中心线任务因 DeepSeek 把“CRS 需确认”写入 `missing_requirements`，导致整条工作流在执行前返回 `needs_input` 的问题。

## 修复内容

- 规划前直接读取 GeoTIFF 的 CRS、波段数和数据类型，并提供给 DeepSeek。
- 输入数据已有 CRS 时，自动移除仅用于人工确认的 CRS 阻塞项。
- 用户未明确传入 `working_crs` 时，不接受规划器猜测的投影；中心线工具根据数据位置自动估算局部米制投影。
- 数据文件确实没有 CRS 时仍保持阻塞，避免生成没有空间意义的中心线和长度结果。
