# MessageClient 0.5.9 多景矢量成果导出修复

修复 0.5.8 已完成多景分类矢量化，但最后导出 Shapefile 时把 artifact 列表误当成单个文件路径的问题。

- `node:<id>#artifacts` 仅保留给支持批处理的 `categorical_mask_to_vector`；
- `vector_export`、`vector_merge` 等单成果工具自动改用 `node:<id>`，读取上游汇总后的主矢量成果；
- 未要求合并建筑和道路时，自动生成的两个导出节点分别引用建筑 GPKG 和道路 GPKG；
- DeepSeek 规划提示不再向普通后处理节点暴露批量 artifact 选择器；
- 增加任务 `KAFKA_TASKID_346` 同结构回归测试。

修复后的正常链路为：5 景分类 TIFF → 建筑汇总 GPKG / 道路汇总 GPKG → 分别导出建筑 Shapefile / 道路 Shapefile。
