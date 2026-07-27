from __future__ import annotations

from ..registry import ToolRegistry, ToolSpec
from .gis import (
    inspect_asset,
    raster_center_buffer,
    raster_ndvi,
    vector_add_area,
    vector_buffer,
    vector_clip,
    vector_count_within,
    vector_filter_area,
    vector_export,
    vector_merge,
    vector_repair,
    vector_reproject,
    vector_smooth,
    vector_stats,
    write_metrics_json,
)
from .inference import model_inference
from .classified_mask import categorical_mask_to_vector
from .agriculture import cropland_ndvi_classify
from .domain import (
    building_volume,
    pv_potential,
    summarize_inference,
    vector_area_ratio,
    vector_size_classify,
    vector_density_render,
)
from .raster_workflows import (
    catalog_ingest_manifest,
    multimodal_overlap_tile,
    raster_clip_to_roi,
    raster_overlap_area,
    raster_stage_collection,
)
from .advanced_gis import (
    raster_extreme_points,
    vector_boundary_lines,
    vector_centerline,
    vector_surface_height_stats,
    vector_width_analysis,
)
from .lidar_ecology import (
    building_floor_estimate,
    cropland_slope_classify,
    dem_connected_inundation,
    forest_carbon_stock,
    raster_height_strata,
    raster_surface_difference,
    vegetation_zonal_metrics,
)


def build_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()

    def add(tool_id: str, title: str, description: str, handler: object, *, categories: list[str], input_kinds: list[str], output_kinds: list[str], parameters: dict | None = None, requirements: list[str] | None = None) -> None:
        registry.register(
            ToolSpec(
                id=tool_id,
                title=title,
                description=description,
                categories=categories,
                input_kinds=input_kinds,
                output_kinds=output_kinds,
                parameters=parameters or {},
                requirements=requirements or [],
            ),
            handler,  # type: ignore[arg-type]
        )

    add("inspect_asset", "数据检查", "检查矢量或栅格的 CRS、范围、波段、字段、几何有效性。", inspect_asset, categories=["catalog", "qa"], input_kinds=["raster", "vector"], output_kinds=["metrics"])
    add("vector_smooth", "矢量平滑", "使用 Chaikin 算法平滑线或面边界，并修复平滑后无效几何。", vector_smooth, categories=["vector", "postprocess"], input_kinds=["vector"], output_kinds=["vector"], parameters={"iterations": "int, default 2", "ratio": "float (0,0.5)"})
    add("vector_merge", "矢量合并", "统一 CRS 后合并多个建筑、道路、大棚等矢量图层。", vector_merge, categories=["vector"], input_kinds=["vector[]"], output_kinds=["vector"], parameters={"target_crs": "optional CRS"})
    add("vector_filter_area", "面积筛选", "使用投影坐标下的平方米面积保留指定范围图斑。", vector_filter_area, categories=["vector", "postprocess"], input_kinds=["vector"], output_kinds=["vector"], parameters={"min_area": "m2", "max_area": "m2 optional", "area_crs": "optional projected CRS"}, requirements=["输入必须有 CRS，或提供 area_crs"])
    add("vector_clip", "矢量套合", "按掩膜裁剪，或保留相交/完全位于掩膜内的图斑。", vector_clip, categories=["vector", "overlay"], input_kinds=["vector", "vector"], output_kinds=["vector"], parameters={"mode": "clip|select_intersects|select_within"}, requirements=["两个输入必须有 CRS"])
    add("vector_buffer", "缓冲区", "在投影坐标下生成米制缓冲区；地理坐标会先转换到局部投影。", vector_buffer, categories=["vector", "overlay"], input_kinds=["vector"], output_kinds=["vector"], parameters={"distance": "meters", "working_crs": "optional"})
    add("raster_center_buffer", "影像中心点缓冲区", "读取栅格地理范围，以影像中心点生成指定半径的米制缓冲区矢量；地理坐标会自动使用局部 UTM 投影。", raster_center_buffer, categories=["raster", "vector", "overlay"], input_kinds=["raster"], output_kinds=["vector"], parameters={"distance": "meters", "working_crs": "optional"}, requirements=["栅格必须具有 CRS"])
    add("vector_add_area", "增加面积字段", "增加面积字段并计算每个图斑的平方米面积。", vector_add_area, categories=["vector", "statistics"], input_kinds=["vector"], output_kinds=["vector"], parameters={"field": "default area_m2", "area_crs": "optional"})
    add("vector_repair", "拓扑检查修复", "检查无效几何并使用 make_valid 修复，输出修复前后统计。", vector_repair, categories=["vector", "qa"], input_kinds=["vector"], output_kinds=["vector", "metrics"])
    add("vector_reproject", "坐标转换", "把矢量转换到明确指定的目标 CRS。", vector_reproject, categories=["vector", "crs"], input_kinds=["vector"], output_kinds=["vector"], parameters={"target_crs": "required EPSG/WKT", "source_crs": "required only if input lacks CRS"}, requirements=["CGCS2000 三度带必须确定中央经线或 EPSG"])
    add("vector_stats", "矢量统计", "统计要素数量、总面积及可选分类字段。", vector_stats, categories=["vector", "statistics"], input_kinds=["vector"], output_kinds=["metrics"], parameters={"group_by": "optional field", "area_crs": "optional"})
    add("vector_export", "矢量格式导出", "把模型或处理结果导出为 Shapefile、GeoPackage 或 GeoJSON。", vector_export, categories=["vector", "export"], input_kinds=["vector"], output_kinds=["vector"], parameters={"format": "shp|gpkg|geojson", "output_path": "optional"})
    add("vector_count_within", "分区计数与利用率", "把检测结果按上传的 AOI 分区计数；提供容量字段时计算停车位利用率。", vector_count_within, categories=["vector", "statistics"], input_kinds=["vector", "vector"], output_kinds=["vector", "metrics"], parameters={"area_id_field": "optional", "capacity_field": "optional", "count_field": "default object_cnt"}, requirements=["停车利用率需要容量字段或上游车位检测结果"])
    add("raster_ndvi", "NDVI 长势分析", "对单景或目录内多景多光谱影像计算 NDVI，并按 0.2、0.5 默认阈值分级统计；优先使用显式波段，缺省时读取波段描述和颜色解释自动识别。", raster_ndvi, categories=["raster", "agriculture"], input_kinds=["raster|directory"], output_kinds=["raster", "metrics"], parameters={"nir_band": "optional 1-based band", "red_band": "optional 1-based band", "auto_detect_bands": True, "low_threshold": 0.2, "high_threshold": 0.5}, requirements=["必须包含红光和近红外波段；元数据无法识别时需提供波段编号"])
    add("cropland_ndvi_classify", "耕地 NDVI 长势分级", "将连续值 NDVI 栅格限制在耕地范围内，按 <0.2、0.2–0.5、>0.5 分为裸土/病害、一般、良好，统计面积并输出 Shapefile；支持多景和常见×10000整数编码。", cropland_ndvi_classify, categories=["raster", "vector", "agriculture", "statistics"], input_kinds=["vector", "raster[]|directory"], output_kinds=["vector", "metrics"], parameters={"ndvi_thresholds": [0.2, 0.5], "ndvi_scale": "optional", "ndvi_offset": "optional", "auto_ndvi_scale": True, "area_crs": "optional; default ESRI:102025", "format": "shp"}, requirements=["需要耕地矢量和连续值 NDVI；编码无法从元数据或标准范围判断时需提供 scale/offset"])
    add("model_inference", "解译模型推理", "按 capability、架构和加速器从模型注册表选择 command、HTTP、Docker 或 Kubernetes Job 模型运行。", model_inference, categories=["model", "inference"], input_kinds=["raster", "directory", "pointcloud", "vector"], output_kinds=["raster", "vector", "metrics"], parameters={"capability": "required", "model_id": "optional", "accelerator": "auto|cpu|cuda|npu"}, requirements=["模型能力必须已注册"])
    add("categorical_mask_to_vector", "分类掩膜按值矢量化", "从一景或多景单波段分类掩膜中选择指定像元值并汇总矢量化；现场全分类模型约定 1建筑、2道路、3水体、4林地、5耕地、6大棚、7彩钢房。", categorical_mask_to_vector, categories=["raster", "vector", "postprocess"], input_kinds=["raster"], output_kinds=["vector", "metrics"], parameters={"class_value": "required integer", "class_name": "required", "band": 1, "merge_adjacent": True, "minimum_pixels": 1, "format": "gpkg|shp"}, requirements=["输入必须是具有 CRS 的单波段分类掩膜；类别值必须与模型版本一致"])
    add("summarize_inference", "解译成果统计", "对模型返回的矢量自动统计数量、面积和类别；对结构化指标直接透传。", summarize_inference, categories=["statistics", "inference"], input_kinds=["vector", "metrics"], output_kinds=["metrics"], parameters={"class_field": "optional", "area_crs": "optional"})
    add("vector_area_ratio", "面积占比", "将目标矢量裁到 AOI 后，统计目标面积、AOI 面积和占比。", vector_area_ratio, categories=["statistics", "agriculture", "ecology"], input_kinds=["vector", "vector"], output_kinds=["vector", "metrics"], parameters={"area_crs": "optional"})
    add("vector_size_classify", "大中小尺寸分类", "按面积、主轴长或周长分为大、中、小三类；建筑面积未给阈值时可按 33%/67% 分位数自适应分类。", vector_size_classify, categories=["statistics", "marine", "urban"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"measure": "area|major_axis|perimeter", "classification_method": "fixed|quantile", "small_max": "fixed 模式必填", "medium_max": "fixed 模式必填", "quantiles": "default [0.3333,0.6667]", "field": "default size_cls", "format": "gpkg|shp"}, requirements=["船只等具有固定业务口径的对象应提供阈值；建筑探索性统计可使用 quantile"])
    add("vector_density_render", "矢量密度图渲染", "将建筑等目标的中心点进行高斯核密度计算，输出密度数值 GeoTIFF 和 RGBA 渲染 GeoTIFF。", vector_density_render, categories=["urban", "render"], input_kinds=["vector"], output_kinds=["raster", "metrics"], parameters={"cell_size": "optional meters", "bandwidth": "optional meters", "weight_field": "optional", "working_crs": "optional"})
    add("raster_clip_to_roi", "ROI 批量影像裁剪", "扫描单影像或文件夹，仅裁剪与 ROI 相交的影像并生成目录及清单。", raster_clip_to_roi, categories=["raster", "preprocess"], input_kinds=["raster|directory", "vector"], output_kinds=["directory", "raster", "table"], parameters={"recursive": True}, requirements=["ROI 必须具有 CRS；未显式提供时目录内必须只有一个 ROI 矢量"])
    add("raster_stage_collection", "多景栅格输入汇集", "把选中的多景栅格汇集成模型输入目录，优先使用符号链接或硬链接；跨文件系统或平台禁止链接时自动复制，避免把同目录内的 nDSM/DSM 误送进光学解译模型。", raster_stage_collection, categories=["raster", "preprocess"], input_kinds=["raster[]"], output_kinds=["directory"], parameters={"include_sidecars": True, "copy_fallback": True}, requirements=["输入必须可读、任务输出目录必须可写；自动复制回退需要足够的临时磁盘空间"])
    add("raster_overlap_area", "两景栅格覆盖范围相交面积", "自动扫描目录内正好两个 TIF/栅格文件，统一 CRS 后计算影像地理覆盖外框的相交区、平方米面积和双方覆盖比例。", raster_overlap_area, categories=["raster", "overlay", "statistics"], input_kinds=["raster[]|directory"], output_kinds=["vector", "metrics"], parameters={"recursive": True, "area_crs": "optional; default ESRI:102025", "format": "gpkg|shp"}, requirements=["输入中必须正好有两个带 CRS 的栅格；默认按影像覆盖外框而不是有效像元掩膜计算"])
    add("multimodal_overlap_tile", "多源共同重叠区对应切片", "以光学影像网格为基准，对光学、SAR、LiDAR 共同重叠区生成严格对应的 1024×1024 切片及空间索引。", multimodal_overlap_tile, categories=["raster", "pointcloud", "preprocess", "catalog"], input_kinds=["raster", "raster", "raster|pointcloud"], output_kinds=["table", "vector", "directory"], parameters={"tile_size": 1024, "full_tiles_only": True, "resampling": "nearest|bilinear|cubic", "pointcloud_format": "las|laz"}, requirements=["LAS/LAZ 实际切片需要 PDAL 或独立点云 docker_job；三类数据必须有 CRS"])
    add("catalog_ingest_manifest", "切片成果入库", "把 dataset_manifest.json POST 到系统入库接口并保存回执。", catalog_ingest_manifest, categories=["catalog", "integration"], input_kinds=["table"], output_kinds=["table", "metrics"], parameters={"endpoint": "optional; defaults SYSTEM_INGEST_ENDPOINT", "token": "optional", "timeout_seconds": 120}, requirements=["必须配置系统入库 HTTP 接口协议"])
    add("vector_centerline", "面状道路/河道中心线", "使用纯 NumPy 栅格骨架化从面状道路或河道提取中心线网络。", vector_centerline, categories=["vector", "hydrology", "transport"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"resolution": "optional meters", "min_branch_length": "optional meters", "mode": "network|longest", "working_crs": "optional"}, requirements=["输入必须是带 CRS 的道路/河道面；骨架结果需要按数据分辨率复核"])
    add("vector_boundary_lines", "面边界线提取", "将河道等面要素的外环和内环转换为线成果。", vector_boundary_lines, categories=["vector", "hydrology"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"id_field": "optional", "format": "shp|gpkg"})
    add("vector_width_analysis", "河道最宽最窄分析", "沿河道骨架中心线采样，以中心点到面边界双倍距离近似河宽，输出样点和极值位置。", vector_width_analysis, categories=["vector", "hydrology", "statistics"], input_kinds=["vector", "vector"], output_kinds=["vector", "metrics"], parameters={"sample_interval": "optional meters", "trim_fraction": 0.03, "working_crs": "optional"}, requirements=["需要河道面和对应中心线；复杂分汊、急弯处需人工复核"])
    add("raster_extreme_points", "栅格极值位置点", "按高值更差或低值更差规则，从水质等结果栅格中选取相互分离的最差位置并输出点 Shapefile。", raster_extreme_points, categories=["raster", "water_quality", "statistics"], input_kinds=["raster"], output_kinds=["vector", "metrics"], parameters={"worse_direction": "required high|low", "count": 5, "band": 1, "min_separation_pixels": 10}, requirements=["必须明确水质指标的优劣方向和有效波段"])
    add("vector_surface_height_stats", "矢量分区 LiDAR 高度统计", "在建筑或林地图斑内对 nDSM/CHM 求均值、最大值等；若输入 DSM 则先减去 DTM。支持显式高度比例尺，并可将无单位的 uint8 nDSM/CHM 分米编码自动换算为米。小图斑默认采用 all_touched 采样。", vector_surface_height_stats, categories=["lidar", "vector", "statistics"], input_kinds=["vector", "raster", "raster?"], output_kinds=["vector", "metrics"], parameters={"statistic": "mean|max|min|p95", "input_is_height": "true for nDSM/CHM", "field": "optional", "minimum_height": 0, "height_scale": "optional DN-to-meter multiplier", "height_offset": 0, "height_unit": "optional", "auto_height_scale": True, "all_touched": True}, requirements=["需要 nDSM/CHM，或同时提供 DSM 与 DTM；自动比例尺的推断依据会写入报告，业务成果应抽样复核"])
    add("raster_surface_difference", "DSM-DTM生成CHM/nDSM", "将 DSM 与重投影对齐后的 DTM 相减，生成冠层/目标高度栅格。", raster_surface_difference, categories=["lidar", "raster", "preprocess"], input_kinds=["raster", "raster"], output_kinds=["raster", "metrics"], parameters={"minimum_height": 0, "filename": "chm.tif"}, requirements=["DSM、DTM 必须具有同一垂直基准和米制高程单位"])
    add("vegetation_zonal_metrics", "植被高度郁闭度与长势统计", "在林地或农田图斑内统计 CHM 平均/最高高度、阈值覆盖率，并可按郁闭度或平均株高分级；支持 uint8 nDSM 分米编码自动换算。", vegetation_zonal_metrics, categories=["lidar", "forestry", "agriculture"], input_kinds=["vector", "raster"], output_kinds=["vector", "metrics"], parameters={"cover_height_threshold": "default 2m for exploratory canopy closure", "classification_metric": "closure|mean_height", "class_thresholds": "optional [low, high]; closure default [0.4,0.7]", "classification_method": "fixed|quantile", "quantiles": "default [0.3333,0.6667]", "class_labels": "optional three labels", "height_scale": "optional", "auto_height_scale": True}, requirements=["通用/相对分析可使用默认或分位数并在报告说明；正式业务成果应按树种/作物和物候期复核"])
    add("cropland_slope_classify", "耕地坡度分级", "优先基于米制投影 DEM/DTM 计算地形坡度；仅有 DSM 时可经地表平滑生成明确标记的探索性近似坡度，再按两个阈值分级并统计面积。", cropland_slope_classify, categories=["lidar", "agriculture", "terrain"], input_kinds=["vector", "raster"], output_kinds=["vector", "raster", "metrics"], parameters={"slope_thresholds": [15, 25], "class_labels": "optional", "surface_fallback": False, "surface_smoothing_m": 10.0, "surface_smoothing_passes": 2, "max_pixels": 10000000}, requirements=["优先使用地面 DEM/DTM；DSM降级结果仅用于探索性筛查；nDSM/CHM不能恢复地形趋势；栅格 CRS 必须为米制投影"])
    add("raster_height_strata", "乔木灌木草地高度分层", "按 CHM 高度双阈值将像元分成草地、灌木、乔木，矢量化并统计面积。", raster_height_strata, categories=["lidar", "forestry", "ecology"], input_kinds=["raster"], output_kinds=["vector", "metrics"], parameters={"height_thresholds": "default [0.5,3.0]m for exploratory analysis", "class_labels": ["草地", "灌木", "乔木"]}, requirements=["默认阈值可用于探索性分析，正式成果应按区域植被类型和数据精度复核"])
    add("forest_carbon_stock", "林地碳储量计算", "根据已标定的生物量密度/总量字段、面积及碳转换系数计算碳储量。", forest_carbon_stock, categories=["forestry", "carbon", "statistics"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"biomass_field": "required", "biomass_is_density": True, "carbon_fraction": 0.47}, requirements=["必须先通过区域标定模型获得生物量，明确字段单位和碳转换系数"])
    add("dem_connected_inundation", "给定水位DEM连通淹没分析", "从现状水体种子出发，在 DEM 中圈定不高于给定洪水位且水力连通的静态淹没范围。", dem_connected_inundation, categories=["emergency", "hydrology", "raster"], input_kinds=["raster", "vector"], output_kinds=["vector", "metrics"], parameters={"flood_level_m": "required", "max_pixels": 10000000}, requirements=["50年一遇洪水位必须来自水文频率/水动力模型；静态连通法不替代二维水动力模拟"])
    add("building_floor_estimate", "建筑楼层反演与分级", "按 LiDAR 建筑高度和业务层高估算层数，写入 floors 并统计低层、多层、高层占比；无有效高度的图斑保留并标记为未分类。", building_floor_estimate, categories=["lidar", "urban", "statistics"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"height_field": "default avg_h_m", "floor_height_m": "required", "low_max_floors": "required", "mid_max_floors": "required"}, requirements=["需要可靠建筑高度，并由业务方确定平均层高和高/多/低层分类标准"])
    add("building_volume", "建筑体量估算", "使用建筑占地面积和高度字段估算单体及总建筑外包络体量。", building_volume, categories=["lidar", "urban"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"height_field": "default height_m", "area_crs": "optional"})
    add("pv_potential", "屋顶光伏潜力", "剔除北向和坡度超限屋顶，扣除阴影比例，计算可利用面积、装机容量及可选年度发电量。", pv_potential, categories=["energy", "lidar"], input_kinds=["vector"], output_kinds=["vector", "metrics"], parameters={"slope_field": "default slope_deg", "aspect_field": "default aspect_deg", "shadow_fraction_field": "optional", "max_slope": 30, "module_power_kw_m2": 0.2, "specific_yield_kwh_per_kw": "optional", "annual_irradiation_kwh_m2": "optional", "performance_ratio": 0.8}, requirements=["年度发电量需要年辐照量或单位装机年发电量"])
    add("write_metrics_json", "导出统计 JSON", "把结构化指标导出为 JSON。", write_metrics_json, categories=["report"], input_kinds=["metrics"], output_kinds=["table"])
    return registry
