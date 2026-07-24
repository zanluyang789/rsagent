# MessageClient 0.5.21 耕地坡度与 NDVI 固定工作流

## 耕地坡度

针对以下任务建立确定性工作流：

```text
提取Tile数据里面的耕地，结合 lidar 坡度分析，
按 <15°/15-25°/>25° 三级分类，统计各级面积并出 shp
```

处理链为：

```text
多景光学 Tile 汇集
  -> 七分类模型提取耕地（像元值5）
  -> 耕地矢量化
  -> DEM/DTM 坡度角
  -> 三级分类、等面积统计、Shapefile/ZIP
```

- 只允许使用地面 `DEM/DTM` 计算地形坡度。
- `DSM/nDSM/CHM` 不会被误当成地形数据。
- 只有 nDSM/DSM 时会明确要求补充 DEM/DTM；若上传 LAS/LAZ，则需注册
  `lidar_dem_generation` 点云地面模型生成容器。
- 默认阈值为 `<15°`、`15–25°`、`>25°`，可由任务参数覆盖。

## 耕地 NDVI 作物长势

针对以下任务建立确定性工作流：

```text
提取Tile数据里面的耕地，结合Tile数据NDVI数据开展分析，
分析耕地作物长势，统计并出 shp
```

处理链为：

```text
多景光学 Tile -> 七分类模型提取耕地
预计算 NDVI 或多光谱 Tile 计算 NDVI
两者空间套合
  -> <0.2 裸土/病害
  -> 0.2–0.5 长势一般
  -> >0.5 长势良好
  -> 各级面积/占比统计、Shapefile/ZIP
```

- 同目录存在文件名含 `NDVI` 的栅格时优先直接使用。
- 没有预计算 NDVI 时，`raster_ndvi` 支持扫描目录内多景影像批量计算。
- 红光/近红外波段优先从波段描述和颜色解释自动识别；无法可靠判断时才返回
  `needs_input`，要求提供 `red_band` 和 `nir_band`。
- 预计算 NDVI 支持标准 `[-1,1]`、栅格 Scale/Offset 以及常见 `DN×0.0001`
  整数编码。无法判断的 uint8/自定义编码会要求提供 `ndvi_scale/ndvi_offset`。
- 面积默认使用 `ESRI:102025`（Asia North Albers Equal Area Conic）。

## 多景与执行顺序

- 多景 Tile 会建立只包含光学影像的模型输入，排除 DEM、DSM、nDSM 和 NDVI。
- 没有预计算 NDVI 时先完成 NDVI 波段检查和计算，再启动耗时的耕地推理模型，
  避免因多光谱波段不满足而浪费一次模型任务。
