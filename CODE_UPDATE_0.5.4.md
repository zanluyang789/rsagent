# MessageClient 0.5.4 外部矢量优化工具箱接入

本版本接入现场 Docker 工具箱：

```text
192.168.100.41:5005/cangling/rs-algos:v1.3
```

## 注册能力

- `vector_optimization`
- `building_vector_optimization`

智能体识别“矢量优化、优化工具箱、轮廓优化、道格拉斯、加强平滑、平滑效果”等意图后，优先调度外部工具箱，不再使用效果较弱的内置平滑替代。

## 默认参数

- `ENTRY_POINT=vector_optimize`
- `VO_SIMPLIFY_TOL=10`
- `VO_FILL_HOLES=true`
- `VO_MIN_AREA=100`
- `SYS_CPU=12000`，Kubernetes 申请 12 CPU
- `SYS_MEMORY=16`，Kubernetes 申请 16Gi 内存
- `SYS_GPU=0`

## 输入输出适配

- 工具箱要求输入 Shapefile；上游是 GPKG/GeoJSON 时，智能体自动转换为 Shapefile。
- 子任务与全要素分类模型一样，以一次性 Kubernetes Job 运行并挂载 `/41/share`。
- 自动发现输出目录及子目录中的 Shapefile/GeoPackage。
- 输出为 Shapefile 时自动生成 ZIP 成果包。

默认参数包含“过滤 100 平方米以下图斑”，因此调用该工具箱不仅简化边界和填洞，也会删除小于该阈值的面要素。
