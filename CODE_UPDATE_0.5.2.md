# MessageClient 0.5.2 共享盘矢量输出修复

本版本修复分类模型已完成预测、但分类掩膜写入 GeoPackage 时出现 `Failed to start transaction` 的问题。

## 修复内容

- GeoPackage 先在容器本地临时目录完成 SQLite 写入，再复制到共享输出目录，规避 NFS/CIFS/hostPath 对 SQLite 事务锁支持不足的问题。
- `landcover_classification` 整体分类工作流也会按文件内容识别已有 `0-7` 分类掩膜；重试预测结果时直接执行七类矢量化，不重复启动 NPU 模型。
- 失败结果增加具体节点编号和标题，例如 `节点 n3（提取建筑矢量）执行失败`，便于现场定位。
