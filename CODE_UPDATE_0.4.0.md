# MessageClient 0.4.0 代码更新

本版本继续保持 `Dockerfile` 和 Python 依赖不变，新增水文、道路、水质、LiDAR 林业/农业和建筑高度后处理工具。

## 新增确定性工具

- 道路/河道面栅格骨架化中心线、河道边界线、最宽/最窄位置与宽度样点。
- 水质结果栅格的最差位置点 Shapefile。
- nDSM/CHM 或 DSM-DTM 建筑/林地分区高度统计。
- DSM-DTM 生成 CHM、平均/最高树高、郁闭度及分级。
- 耕地 DEM 坡度角三级分类、面积统计和 Shapefile。
- 基于作物平均株高的长势分级；基于 CHM 的乔木/灌木/草地分层。
- 标定生物量字段到碳储量的确定性换算。
- 给定 50 年一遇洪水位的 DEM 连通淹没近似及受影响房屋统计。
- 建筑高度到楼层数、高层/多层/低层占比。

## 新增模型 capability

- `forest_segmentation`、`water_body_segmentation`
- `lai_inversion`、`biomass_estimation`
- `lidar_chm_generation`、`lidar_dem_generation`、`lidar_zonal_height`
- `flood_inundation_50y`
- `vector_optimization`

模型注册模板位于 `config/models.example.json`。其中镜像和 HTTP 地址均为占位示例，必须替换成现场实际模型。

## 必须由业务方/模型提供的参数

- 水质：`worse_direction=high|low`，以及区域水质反演校准模型。
- 郁闭度：`canopy_height_threshold`；分级还需 `canopy_closure_thresholds`。
- 作物长势：`crop_growth_thresholds`、作物类型和物候期。
- 乔灌草：`vegetation_height_thresholds`。
- 碳储量：标定生物量结果、`biomass_field`、字段单位和碳转换系数。
- 50 年一遇淹没：`flood_level_m` 或 `flood_inundation_50y` 水文/水动力模型。
- 楼层：`floor_height_m`、`low_max_floors`、`mid_max_floors`。

缺少上述数据时任务返回 `needs_input/missingRequirements`，不会使用隐含业务标准。
