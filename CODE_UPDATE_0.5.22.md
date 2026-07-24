# MessageClient 0.5.22 DSM 耕地坡度降级估算

## 使用策略

耕地坡度输入按以下优先级自动选择：

1. 地面 `DEM/DTM`：直接计算地形坡度。
2. LiDAR 点云且已注册 `lidar_dem_generation`：先生成地面 DEM，再计算。
3. 只有 `DSM`：启动地表平滑降级策略，计算明确标记的近似坡度。
4. 只有 `nDSM/CHM`：返回 `needs_input`，因为相对高度不能恢复区域地形趋势。

## DSM 降级算法

默认参数：

```text
surface_fallback=true
surface_smoothing_m=10
surface_smoothing_passes=2
```

工具在耕地范围内对 DSM 执行两次约10m尺度的 NaN/NoData 感知均值平滑，以削弱作物、田埂、
树木和小型地物造成的局部高程突变，再计算梯度和坡度角。

参数可通过任务参数覆盖：

```json
{
  "allow_dsm_slope": true,
  "surface_smoothing_m": 10,
  "surface_smoothing_passes": 2
}
```

如设置 `allow_dsm_slope=false`，缺少 DEM/DTM 时仍要求用户补充地面高程数据。

## 输出与审计

- 坡度 Shapefile 增加 `slope_src` 字段，DSM 降级成果写入 `DSM估算`。
- 指标 `elevation_source` 写入 `dsm_surface_approximation`。
- 报告记录平滑尺度、次数和精度风险。
- 额外输出 `dsm_smoothed_for_slope.tif`，用于与原始 DSM 对照复核。
- 坡度分级仍为 `<15°`、`15–25°`、`>25°`，面积使用等面积投影统计。

DSM 结果属于探索性筛查，不能替代由地面点生成的 DTM/DEM 进行正式陡坡耕地认定。
