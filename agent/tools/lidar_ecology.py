from __future__ import annotations

import math
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ..registry import NeedsInputError, ToolContext
from ..schemas import Artifact, AssetKind, ToolResult
from .gis import _area_values, _artifact, _output_path, _package_shapefile, _uri, _write_vector


def _imports() -> tuple[Any, Any, Any]:
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
    except ImportError as exc:
        raise RuntimeError("LiDAR 生态工具需要 geopandas、numpy 和 rasterio") from exc
    return gpd, np, rasterio


def raster_surface_difference(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    _, np, rasterio = _imports()
    from rasterio.vrt import WarpedVRT

    surface_value = inputs.get("surface") or inputs.get("dsm")
    ground_value = inputs.get("ground") or inputs.get("dtm")
    if surface_value is None or ground_value is None:
        raise NeedsInputError("生成 CHM/nDSM 必须同时提供 DSM（surface）和 DTM（ground）")
    output = Path(context.output_dir) / context.node_id / str(arguments.get("filename", "chm.tif"))
    output.parent.mkdir(parents=True, exist_ok=True)
    nodata = -9999.0
    valid_pixels = 0
    with ExitStack() as stack:
        surface = stack.enter_context(rasterio.open(Path(_uri(surface_value))))
        ground_source = stack.enter_context(rasterio.open(Path(_uri(ground_value))))
        if surface.crs is None or ground_source.crs is None:
            raise NeedsInputError("DSM 或 DTM 缺少坐标系")
        ground = stack.enter_context(
            WarpedVRT(
                ground_source,
                crs=surface.crs,
                transform=surface.transform,
                width=surface.width,
                height=surface.height,
                resampling=rasterio.enums.Resampling.bilinear,
            )
        )
        profile = surface.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="float32", nodata=nodata, compress="deflate")
        with rasterio.open(output, "w", **profile) as dst:
            for _, window in surface.block_windows(1):
                top = surface.read(1, window=window, masked=True).astype("float64")
                base = ground.read(1, window=window, masked=True).astype("float64")
                valid = (~np.ma.getmaskarray(top)) & (~np.ma.getmaskarray(base)) & np.isfinite(top.data) & np.isfinite(base.data)
                height = np.full(top.shape, nodata, dtype="float32")
                difference = top.data - base.data
                valid &= difference >= float(arguments.get("minimum_height", 0.0))
                height[valid] = difference[valid].astype("float32")
                valid_pixels += int(valid.sum())
                dst.write(height, 1, window=window)
    if not valid_pixels:
        raise NeedsInputError("DSM 与 DTM 没有生成有效 CHM 像元，请检查范围、CRS 和高程单位")
    return ToolResult(
        artifacts=[Artifact(id=f"{context.node_id}_chm", uri=str(output), kind=AssetKind.raster, media_type="image/tiff; application=geotiff", title="冠层高度模型 CHM/nDSM")],
        metrics={"valid_pixel_count": valid_pixels, "minimum_height_m": float(arguments.get("minimum_height", 0.0))},
    )


def _zonal_height_values(
    polygons: Any,
    raster_path: Path,
    arguments: dict[str, Any],
) -> tuple[list[Any], Any, dict[str, Any], list[str]]:
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import mapping

    results: list[Any] = []
    warnings: list[str] = []
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise NeedsInputError("CHM/高度栅格缺少坐标系")
        metadata_scale = float(src.scales[0]) if src.scales and src.scales[0] is not None else 1.0
        metadata_offset = float(src.offsets[0]) if src.offsets and src.offsets[0] is not None else 0.0
        explicit_scale = arguments.get("height_scale")
        explicit_offset = arguments.get("height_offset")
        height_scale = float(explicit_scale) if explicit_scale is not None else metadata_scale
        height_offset = float(explicit_offset) if explicit_offset is not None else metadata_offset
        height_unit = str(arguments.get("height_unit") or (src.units[0] if src.units else "") or "").strip()
        scale_source = "explicit_parameter" if explicit_scale is not None else (
            "raster_metadata" if metadata_scale != 1.0 or metadata_offset != 0.0 else "identity"
        )
        tags = src.tags(1)

        def tag_float(name: str) -> float | None:
            try:
                return float(tags[name]) if tags.get(name) is not None else None
            except (TypeError, ValueError):
                return None

        raw_min = tag_float("STATISTICS_MINIMUM")
        raw_max = tag_float("STATISTICS_MAXIMUM")
        if raw_min is None or raw_max is None:
            preview = src.read(
                1,
                out_shape=(min(src.height, 512), min(src.width, 512)),
                masked=True,
            )
            preview_values = preview.compressed()
            if preview_values.size:
                raw_min = float(preview_values.min())
                raw_max = float(preview_values.max())
        filename_hint = raster_path.stem.lower().replace("-", "").replace("_", "")
        auto_decimeter = (
            bool(arguments.get("auto_height_scale", True))
            and bool(arguments.get("input_is_height", True))
            and str(src.dtypes[0]).lower() in {"uint8", "ubyte"}
            and explicit_scale is None
            and explicit_offset is None
            and metadata_scale == 1.0
            and metadata_offset == 0.0
            and not height_unit
            and any(term in filename_hint for term in ("ndsm", "chm"))
            and raw_max is not None
            and raw_max >= 100
        )
        conversion_basis: str | None = None
        if auto_decimeter:
            height_scale = 0.1
            height_offset = 0.0
            height_unit = "m"
            scale_source = "inferred_uint8_decimeter"
            range_text = f"{raw_min:g}–{raw_max:g}" if raw_min is not None else f"0–{raw_max:g}"
            conversion_basis = (
                f"{raster_path.name} 为无 Scale/Offset/Unit 的 uint8 nDSM/CHM，原始范围 {range_text}；"
                "按常见分米编码换算：高度(m)=DN×0.1，例如220→22.0m"
            )
            warnings.append(f"自动高度单位换算：{conversion_basis}")
        elif explicit_scale is not None or explicit_offset is not None:
            conversion_basis = f"按任务参数换算：高度(m)=DN×{height_scale:g}{height_offset:+g}"
            warnings.append(conversion_basis)
        elif metadata_scale != 1.0 or metadata_offset != 0.0:
            conversion_basis = f"按栅格元数据换算：高度=DN×{height_scale:g}{height_offset:+g}"
            warnings.append(conversion_basis)

        local = polygons.to_crs(src.crs)
        full = Window(0, 0, src.width, src.height)
        minimum_height = float(arguments.get("minimum_height", 0.0))
        all_touched = bool(arguments.get("all_touched", True))
        for geometry in local.geometry:
            if geometry is None or geometry.is_empty:
                results.append(np.array([], dtype=float))
                continue
            try:
                window = from_bounds(*geometry.bounds, transform=src.transform).round_offsets().round_lengths().intersection(full)
            except Exception:
                results.append(np.array([], dtype=float))
                continue
            data = src.read(1, window=window, masked=True).astype("float64")
            inside = geometry_mask(
                [mapping(geometry)],
                out_shape=data.shape,
                transform=src.window_transform(window),
                invert=True,
                all_touched=all_touched,
            )
            height = data.data * height_scale + height_offset
            valid = (
                inside
                & (~np.ma.getmaskarray(data))
                & np.isfinite(data.data)
                & np.isfinite(height)
                & (height >= minimum_height)
            )
            results.append(height[valid])
        calibration = {
            "height_scale": height_scale,
            "height_offset": height_offset,
            "height_unit": height_unit or "m_assumed",
            "height_scale_source": scale_source,
            "raw_min": raw_min,
            "raw_max": raw_max,
            "conversion_basis": conversion_basis,
            "all_touched": all_touched,
        }
        return results, src.crs, calibration, warnings


def vegetation_zonal_metrics(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, _ = _imports()
    polygon_value = inputs.get("polygons") or inputs.get("input")
    height_value = inputs.get("height") or inputs.get("chm") or inputs.get("lidar")
    if polygon_value is None or height_value is None:
        raise NeedsInputError("植被结构统计需要林地/农田面和 CHM/nDSM 高度栅格")
    polygons = gpd.read_file(_uri(polygon_value))
    if polygons.empty:
        raise NeedsInputError("植被结构统计目标矢量为空")
    cover_height = float(arguments.get("cover_height_threshold", 2.0))
    values, _, calibration, warnings = _zonal_height_values(
        polygons,
        Path(_uri(height_value)),
        arguments,
    )
    mean_height = [float(item.mean()) if item.size else float("nan") for item in values]
    max_height = [float(item.max()) if item.size else float("nan") for item in values]
    closure = [float((item >= cover_height).sum() / item.size) if item.size else float("nan") for item in values]
    result = polygons.copy()
    result["mean_h_m"] = mean_height
    result["max_h_m"] = max_height
    result["closure"] = closure
    result["sample_n"] = [int(item.size) for item in values]
    classification_metric = str(arguments.get("classification_metric", "closure"))
    thresholds = arguments.get("class_thresholds")
    classification_method = str(arguments.get("classification_method", "fixed")).lower()
    labels = arguments.get("class_labels") or ["低", "中", "高"]
    class_field = str(arguments.get("class_field", "struct_cls"))[:10]
    class_counts: dict[str, int] = {}
    area_by_class: dict[str, float] = {}
    metric_values = closure if classification_metric == "closure" else mean_height
    if thresholds is None and classification_method in {"auto", "adaptive", "quantile"}:
        quantiles = arguments.get("quantiles") or [1 / 3, 2 / 3]
        valid_metric = [value for value in metric_values if math.isfinite(value)]
        if len(quantiles) != 2 or not 0 < float(quantiles[0]) < float(quantiles[1]) < 1:
            raise ValueError("quantiles 必须是两个0到1之间的升序分位数")
        if valid_metric:
            thresholds = [
                float(np.quantile(valid_metric, float(quantiles[0]))),
                float(np.quantile(valid_metric, float(quantiles[1]))),
            ]
            warnings.append(
                f"未提供固定分级阈值，按本批数据 {float(quantiles[0]):.2%}/"
                f"{float(quantiles[1]):.2%} 分位数自适应分级：{thresholds[0]:g}/{thresholds[1]:g}"
            )
    if thresholds is not None:
        if len(thresholds) != 2 or len(labels) != 3:
            raise ValueError("class_thresholds 必须有两个升序阈值，class_labels 必须有三个类别")
        low, high = float(thresholds[0]), float(thresholds[1])
        if low > high:
            raise ValueError("class_thresholds must be increasing")
        if low == high:
            warnings.append("分位数阈值相同，有限样本统一归入中等级；建议结合更多样本复核")
        classes = [
            "无有效值"
            if not math.isfinite(value)
            else labels[1]
            if low == high
            else labels[0]
            if value < low
            else labels[1]
            if value < high
            else labels[2]
            for value in metric_values
        ]
        result[class_field] = classes
        class_counts = {str(key): int(value) for key, value in result[class_field].value_counts().to_dict().items()}
        areas, _, _ = _area_values(result, arguments.get("area_crs"))
        result["area_m2"] = areas
        area_by_class = {str(key): float(value) for key, value in result.groupby(class_field)["area_m2"].sum().to_dict().items()}
    valid_mean = [item for item in mean_height if math.isfinite(item)]
    if not valid_mean:
        raise NeedsInputError("目标图斑内没有有效 CHM 高度像元")
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "vegetation_metrics", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "植被高度与郁闭度/长势统计")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "feature_count": len(result),
            "valid_feature_count": len(valid_mean),
            "overall_mean_height_m": float(np.mean(valid_mean)),
            "overall_max_height_m": float(np.nanmax(max_height)),
            "overall_mean_closure": float(np.nanmean(closure)),
            "class_counts": class_counts,
            "area_by_class_m2": area_by_class,
            "classification_metric": classification_metric,
            "classification_method": classification_method,
            "class_thresholds": [float(thresholds[0]), float(thresholds[1])] if thresholds is not None else None,
            "cover_height_threshold_m": cover_height,
            **calibration,
        },
        warnings=warnings,
    )


def _nan_box_mean(values: Any, radius: int) -> Any:
    """NaN-aware square mean filter implemented with integral images."""
    import numpy as np

    radius = max(0, int(radius))
    data = np.asarray(values, dtype="float64")
    if radius == 0:
        return data.copy()
    finite = np.isfinite(data)
    weighted = np.where(finite, data, 0.0)
    weights = finite.astype("float64")

    def window_sum(array: Any) -> Any:
        padded = np.pad(array, ((radius, radius), (radius, radius)), mode="constant")
        integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        size = radius * 2 + 1
        return (
            integral[size:, size:]
            - integral[:-size, size:]
            - integral[size:, :-size]
            + integral[:-size, :-size]
        )

    sums = window_sum(weighted)
    counts = window_sum(weights)
    return np.divide(
        sums,
        counts,
        out=np.full(data.shape, np.nan, dtype="float64"),
        where=counts > 0,
    )


def cropland_slope_classify(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, rasterio = _imports()
    from rasterio.features import geometry_mask, shapes
    from rasterio.windows import Window, from_bounds
    from pyproj import CRS
    from shapely.geometry import shape

    cropland_value = inputs.get("cropland") or inputs.get("polygons") or inputs.get("input")
    dem_value = inputs.get("dem") or inputs.get("dtm") or inputs.get("surface")
    if cropland_value is None or dem_value is None:
        raise NeedsInputError("耕地坡度分析需要耕地面矢量和 DEM/DTM 栅格")
    thresholds = arguments.get("slope_thresholds", [15, 25])
    if len(thresholds) != 2 or float(thresholds[0]) >= float(thresholds[1]):
        raise ValueError("slope_thresholds 必须是两个升序角度阈值")
    low, high = float(thresholds[0]), float(thresholds[1])
    labels = arguments.get("class_labels") or [f"<{low:g}°", f"{low:g}-{high:g}°", f">{high:g}°"]
    surface_fallback = bool(arguments.get("surface_fallback", False))
    smoothing_m = float(arguments.get("surface_smoothing_m", 10.0))
    smoothing_passes = max(1, int(arguments.get("surface_smoothing_passes", 2)))
    if surface_fallback and smoothing_m <= 0:
        raise ValueError("DSM 近似坡度的 surface_smoothing_m 必须大于0")
    cropland = gpd.read_file(_uri(cropland_value))
    if cropland.empty:
        raise NeedsInputError("耕地矢量为空")
    with rasterio.open(Path(_uri(dem_value))) as src:
        if src.crs is None:
            raise NeedsInputError("DEM/DTM 缺少坐标系")
        analysis_crs = CRS.from_user_input(src.crs)
        axis = analysis_crs.axis_info or []
        if analysis_crs.is_geographic or not axis or str(axis[0].unit_name).lower() not in {"metre", "meter", "metres", "meters"}:
            raise NeedsInputError("坡度角计算要求米制投影 DEM/DTM；请先重投影后重试")
        local = cropland.to_crs(src.crs)
        union = local.geometry.union_all() if hasattr(local.geometry, "union_all") else local.unary_union
        full = Window(0, 0, src.width, src.height)
        try:
            window = from_bounds(*union.bounds, transform=src.transform).round_offsets().round_lengths().intersection(full)
        except Exception as exc:
            raise NeedsInputError("耕地范围与 DEM/DTM 不重叠") from exc
        pixels = int(window.width * window.height)
        if pixels > int(arguments.get("max_pixels", 10_000_000)):
            raise NeedsInputError("耕地坡度分析窗口过大，请先按 ROI 裁剪 DEM/DTM 或提高 max_pixels")
        dem = src.read(1, window=window, masked=True).astype("float64")
        transform = src.window_transform(window)
        inside = geometry_mask([union.__geo_interface__], out_shape=dem.shape, transform=transform, invert=True)
        valid = inside & (~np.ma.getmaskarray(dem)) & np.isfinite(dem.data)
        y_resolution = abs(transform.e)
        x_resolution = abs(transform.a)
        elevation = dem.filled(np.nan)
        smoothing_radius_pixels = 0
        if surface_fallback:
            mean_resolution = max((x_resolution + y_resolution) / 2.0, 1e-9)
            smoothing_radius_pixels = max(1, int(math.ceil(smoothing_m / (2.0 * mean_resolution))))
            smoothing_radius_pixels = min(
                smoothing_radius_pixels,
                max(1, min(elevation.shape) // 4),
            )
            for _ in range(smoothing_passes):
                elevation = _nan_box_mean(elevation, smoothing_radius_pixels)
        gradient_y, gradient_x = np.gradient(elevation, y_resolution, x_resolution)
        slope = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
        valid &= np.isfinite(slope)
        classes = np.zeros(dem.shape, dtype="uint8")
        classes[valid & (slope < low)] = 1
        classes[valid & (slope >= low) & (slope <= high)] = 2
        classes[valid & (slope > high)] = 3
        records: list[dict[str, Any]] = []
        for geometry, value in shapes(classes, mask=classes > 0, transform=transform):
            class_id = int(value)
            geom = shape(geometry).intersection(union)
            if not geom.is_empty:
                records.append(
                    {
                        "class_id": class_id,
                        "slope_cls": str(labels[class_id - 1]),
                        "slope_src": "DSM估算" if surface_fallback else "DEM/DTM",
                        "geometry": geom,
                    }
                )
        raster_output = Path(context.output_dir) / context.node_id / "slope_class.tif"
        raster_output.parent.mkdir(parents=True, exist_ok=True)
        profile = src.profile.copy()
        profile.update(driver="GTiff", width=int(window.width), height=int(window.height), transform=transform, count=1, dtype="uint8", nodata=0, compress="deflate")
        with rasterio.open(raster_output, "w", **profile) as dst:
            dst.write(classes, 1)
        smoothed_surface_output: Path | None = None
        if surface_fallback:
            smoothed_surface_output = raster_output.with_name("dsm_smoothed_for_slope.tif")
            surface_profile = src.profile.copy()
            surface_profile.update(
                driver="GTiff",
                width=int(window.width),
                height=int(window.height),
                transform=transform,
                count=1,
                dtype="float32",
                nodata=-9999.0,
                compress="deflate",
            )
            with rasterio.open(smoothed_surface_output, "w", **surface_profile) as dst:
                dst.write(np.where(np.isfinite(elevation), elevation, -9999.0).astype("float32"), 1)
    if not records:
        raise NeedsInputError("耕地范围内没有有效坡度像元")
    pieces = gpd.GeoDataFrame(records, geometry="geometry", crs=src.crs)
    result = pieces.dissolve(by=["class_id", "slope_cls"], as_index=False)
    areas, used_crs, area_warnings = _area_values(result, arguments.get("area_crs"))
    result["area_m2"] = areas
    result = result.to_crs(cropland.crs)
    area_by_class = {str(row.slope_cls): float(row.area_m2) for row in result.itertuples()}
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "cropland_slope", ".shp")
    _write_vector(result, output)
    artifacts = [
        _artifact(output, "耕地坡度三级分类（DSM估算）" if surface_fallback else "耕地坡度三级分类"),
        Artifact(
            id=f"{context.node_id}_slope_raster",
            uri=str(raster_output),
            kind=AssetKind.raster,
            media_type="image/tiff; application=geotiff",
            title="耕地坡度分级栅格（DSM估算）" if surface_fallback else "耕地坡度分级栅格",
        ),
    ]
    if surface_fallback and smoothed_surface_output is not None:
        artifacts.append(
            Artifact(
                id=f"{context.node_id}_smoothed_dsm",
                uri=str(smoothed_surface_output),
                kind=AssetKind.raster,
                media_type="image/tiff; application=geotiff",
                title="坡度估算使用的平滑DSM",
            )
        )
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings = list(area_warnings)
    if surface_fallback:
        warnings.append(
            f"缺少地面 DEM/DTM，已对 DSM 进行约 {smoothing_m:g}m、"
            f"{smoothing_passes} 次均值平滑后估算坡度；该结果受地物残留影响，仅用于探索性筛查"
        )
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "slope_thresholds_deg": [low, high],
            "area_by_class_m2": area_by_class,
            "area_crs": used_crs,
            "elevation_source": "dsm_surface_approximation" if surface_fallback else "terrain_dem_dtm",
            "surface_smoothing_m": smoothing_m if surface_fallback else None,
            "surface_smoothing_radius_pixels": smoothing_radius_pixels if surface_fallback else None,
            "surface_smoothing_passes": smoothing_passes if surface_fallback else None,
        },
        warnings=warnings,
    )


def raster_height_strata(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, rasterio = _imports()
    from rasterio.features import shapes
    from shapely.geometry import shape

    source = inputs.get("input") or inputs.get("chm") or inputs.get("height")
    if source is None:
        raise NeedsInputError("乔木/灌木/草地分层需要 CHM/nDSM 高度栅格")
    thresholds = arguments.get("height_thresholds")
    if thresholds is None or len(thresholds) != 2 or float(thresholds[0]) >= float(thresholds[1]):
        raise NeedsInputError("高度分层需要两个升序阈值 height_thresholds=[草地上限, 灌木上限]（米）")
    grass_max, shrub_max = float(thresholds[0]), float(thresholds[1])
    labels = arguments.get("class_labels") or ["草地", "灌木", "乔木"]
    path = Path(_uri(source))
    with rasterio.open(path) as src:
        if src.crs is None:
            raise NeedsInputError("CHM/nDSM 缺少坐标系")
        if src.width * src.height > int(arguments.get("max_pixels", 10_000_000)):
            raise NeedsInputError("植被高度分层栅格过大，请先按研究区裁剪或提高 max_pixels")
        data = src.read(1, masked=True).astype("float64")
        valid = (~np.ma.getmaskarray(data)) & np.isfinite(data.data) & (data.data >= float(arguments.get("minimum_height", 0.0)))
        classes = np.zeros(data.shape, dtype="uint8")
        classes[valid & (data.data < grass_max)] = 1
        classes[valid & (data.data >= grass_max) & (data.data < shrub_max)] = 2
        classes[valid & (data.data >= shrub_max)] = 3
        records = [
            {"class_id": int(value), "veg_class": str(labels[int(value) - 1]), "geometry": shape(geometry)}
            for geometry, value in shapes(classes, mask=classes > 0, transform=src.transform)
        ]
        crs = src.crs
    if not records:
        raise NeedsInputError("CHM/nDSM 中没有可用于植被分层的有效像元")
    pieces = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    result = pieces.dissolve(by=["class_id", "veg_class"], as_index=False)
    areas, used_crs, warnings = _area_values(result, arguments.get("area_crs"))
    result["area_m2"] = areas
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "vegetation_strata", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "乔木灌木草地高度分层")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(
        artifacts=artifacts,
        metrics={"height_thresholds_m": [grass_max, shrub_max], "area_by_class_m2": {str(row.veg_class): float(row.area_m2) for row in result.itertuples()}, "area_crs": used_crs},
        warnings=warnings,
    )


def forest_carbon_stock(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _ = _imports()
    source = inputs.get("input") or inputs.get("biomass")
    if source is None:
        raise NeedsInputError("碳储量计算缺少带生物量字段的林地矢量")
    biomass_field = arguments.get("biomass_field")
    if not biomass_field:
        raise NeedsInputError("碳储量计算必须指定 biomass_field，并说明其单位是否为 Mg/ha")
    gdf = gpd.read_file(_uri(source))
    if biomass_field not in gdf.columns:
        raise NeedsInputError(f"生物量结果缺少字段 {biomass_field}")
    fraction = float(arguments.get("carbon_fraction", 0.47))
    if not 0 < fraction <= 1:
        raise ValueError("carbon_fraction must be in (0, 1]")
    areas, used_crs, warnings = _area_values(gdf, arguments.get("area_crs"))
    gdf["area_ha"] = areas / 10_000.0
    if bool(arguments.get("biomass_is_density", True)):
        gdf["biomass_mg"] = gdf[biomass_field].astype(float) * gdf["area_ha"]
    else:
        gdf["biomass_mg"] = gdf[biomass_field].astype(float)
    gdf["carbon_mg"] = gdf["biomass_mg"] * fraction
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "forest_carbon", ".shp")
    _write_vector(gdf, output)
    artifacts = [_artifact(output, "林地生物量与碳储量")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(
        artifacts=artifacts,
        metrics={"total_biomass_mg": float(gdf["biomass_mg"].sum()), "total_carbon_mg": float(gdf["carbon_mg"].sum()), "carbon_fraction": fraction, "area_crs": used_crs},
        warnings=warnings,
    )


def dem_connected_inundation(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, rasterio = _imports()
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape

    dem_value = inputs.get("dem") or inputs.get("input")
    water_value = inputs.get("water") or inputs.get("seed")
    flood_level = arguments.get("flood_level_m")
    if dem_value is None or water_value is None:
        raise NeedsInputError("连通淹没分析需要 DEM 和现状水体种子矢量")
    if flood_level is None:
        raise NeedsInputError("50 年一遇范围不能仅由 DEM 推出；请提供经水文/水动力模型确定的 flood_level_m")
    water = gpd.read_file(_uri(water_value))
    if water.empty or water.crs is None:
        raise NeedsInputError("现状水体为空或缺少坐标系")
    path = Path(_uri(dem_value))
    with rasterio.open(path) as src:
        if src.crs is None:
            raise NeedsInputError("DEM 缺少坐标系")
        if src.width * src.height > int(arguments.get("max_pixels", 10_000_000)):
            raise NeedsInputError("DEM 过大，请先按研究区裁剪或提高 max_pixels")
        dem = src.read(1, masked=True).astype("float64")
        valid = (~np.ma.getmaskarray(dem)) & np.isfinite(dem.data)
        eligible = valid & (dem.data <= float(flood_level))
        local_water = water.to_crs(src.crs)
        seeds = rasterize([(geometry, 1) for geometry in local_water.geometry if geometry is not None and not geometry.is_empty], out_shape=dem.shape, transform=src.transform, fill=0, dtype="uint8") > 0
        start_pixels = np.argwhere(seeds & eligible)
        if not len(start_pixels):
            raise NeedsInputError("现状水体在 flood_level_m 以下没有有效 DEM 像元，请检查水位基准和 CRS")
        flooded = np.zeros(dem.shape, dtype=bool)
        queue: deque[tuple[int, int]] = deque((int(row), int(col)) for row, col in start_pixels)
        for row, col in queue:
            flooded[row, col] = True
        height, width = flooded.shape
        while queue:
            row, col = queue.popleft()
            for drow in (-1, 0, 1):
                for dcol in (-1, 0, 1):
                    if drow == 0 and dcol == 0:
                        continue
                    nr, nc = row + drow, col + dcol
                    if 0 <= nr < height and 0 <= nc < width and eligible[nr, nc] and not flooded[nr, nc]:
                        flooded[nr, nc] = True
                        queue.append((nr, nc))
        records = [{"flood_lvl": float(flood_level), "geometry": shape(geometry)} for geometry, value in shapes(flooded.astype("uint8"), mask=flooded, transform=src.transform) if int(value) == 1]
        crs = src.crs
    if not records:
        raise NeedsInputError("没有生成与现状水体连通的淹没范围")
    pieces = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    result = pieces.dissolve(by="flood_lvl", as_index=False)
    areas, used_crs, warnings = _area_values(result, arguments.get("area_crs"))
    result["area_m2"] = areas
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "inundation_50y", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "50年一遇连通淹没范围")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings.append("该结果是给定水位下的 DEM 连通静态淹没近似，不替代二维水动力模型")
    return ToolResult(artifacts=artifacts, metrics={"flood_level_m": float(flood_level), "inundated_area_m2": float(result["area_m2"].sum()), "area_crs": used_crs}, warnings=warnings)


def building_floor_estimate(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, _ = _imports()
    source = inputs.get("input") or inputs.get("buildings")
    if source is None:
        raise NeedsInputError("楼层反演缺少带建筑高度字段的矢量")
    height_field = str(arguments.get("height_field", "avg_h_m"))
    floor_height = arguments.get("floor_height_m")
    low_max = arguments.get("low_max_floors")
    mid_max = arguments.get("mid_max_floors")
    if floor_height is None or low_max is None or mid_max is None:
        raise NeedsInputError("楼层反演需要 floor_height_m、low_max_floors、mid_max_floors，不能自行猜测层高和建筑分类标准")
    floor_height = float(floor_height)
    low_max, mid_max = int(low_max), int(mid_max)
    if floor_height <= 0 or low_max < 1 or mid_max <= low_max:
        raise ValueError("楼层参数无效")
    gdf = gpd.read_file(_uri(source))
    if height_field not in gdf.columns:
        raise NeedsInputError(f"建筑高度结果缺少字段 {height_field}")
    heights = gdf[height_field].astype(float).to_numpy()
    valid_height = np.isfinite(heights)
    floors = np.zeros(len(gdf), dtype="int64")
    floors[valid_height] = np.maximum(
        1,
        np.rint(heights[valid_height] / floor_height),
    ).astype("int64")
    floor_classes = np.full(len(gdf), "无有效高度", dtype=object)
    floor_classes[valid_height & (floors <= low_max)] = "低层"
    floor_classes[valid_height & (floors > low_max) & (floors <= mid_max)] = "多层"
    floor_classes[valid_height & (floors > mid_max)] = "高层"
    gdf["floors"] = floors
    gdf["floor_cls"] = floor_classes
    gdf["height_ok"] = valid_height.astype("uint8")
    classified = gdf.loc[valid_height, "floor_cls"]
    counts = {str(key): int(value) for key, value in classified.value_counts().to_dict().items()}
    valid_count = int(valid_height.sum())
    invalid_count = int(len(gdf) - valid_count)
    ratios = {key: value / valid_count for key, value in counts.items()} if valid_count else {}
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "building_floors", ".shp")
    _write_vector(gdf, output)
    artifacts = [_artifact(output, "建筑物楼层及高多低层分类")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings: list[str] = []
    if invalid_count:
        warnings.append(
            f"{invalid_count} 个建筑图斑没有有限高度值，已保留图斑并写入 floors=0、"
            "floor_cls=无有效高度；高层/多层/低层占比仅按具有有效高度的建筑计算"
        )
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "feature_count": len(gdf),
            "valid_height_count": valid_count,
            "invalid_height_count": invalid_count,
            "height_coverage_ratio": valid_count / len(gdf) if len(gdf) else 0.0,
            "floor_height_m": floor_height,
            "class_counts": counts,
            "class_ratios": ratios,
        },
        warnings=warnings,
    )
