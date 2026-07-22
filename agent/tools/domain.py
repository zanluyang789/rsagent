from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..registry import ToolContext
from ..schemas import Artifact, AssetKind, ToolResult
from .gis import _area_values, _artifact, _geo_imports, _output_path, _package_shapefile, _uri, _write_vector


def summarize_inference(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    value = inputs.get("input")
    if isinstance(value, dict) and "uri" not in value:
        return ToolResult(metrics=value)
    path = Path(_uri(value))
    if path.suffix.lower() not in {".shp", ".gpkg", ".geojson", ".json"}:
        return ToolResult(warnings=[f"模型主成果不是矢量，未自动进行数量/面积统计：{path}"])
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(path)
    metrics: dict[str, Any] = {"feature_count": len(gdf)}
    warnings: list[str] = []
    if len(gdf) and any(kind in {"Polygon", "MultiPolygon"} for kind in gdf.geometry.geom_type.unique()):
        areas, used_crs, area_warnings = _area_values(gdf, arguments.get("area_crs"))
        metrics.update(total_area_m2=float(areas.sum()), area_crs=used_crs)
        warnings.extend(area_warnings)
    class_field = arguments.get("class_field")
    if class_field and class_field in gdf.columns:
        metrics["class_counts"] = {str(key): int(value) for key, value in gdf.groupby(class_field, dropna=False).size().items()}
    return ToolResult(metrics=metrics, warnings=warnings)


def vector_area_ratio(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    target = gpd.read_file(_uri(inputs["target"]))
    aoi = gpd.read_file(_uri(inputs["aoi"]))
    if target.crs is None or aoi.crs is None:
        raise ValueError("目标图层和统计范围必须具有 CRS")
    working_crs = arguments.get("area_crs") or (aoi.estimate_utm_crs() if aoi.crs.is_geographic else aoi.crs)
    if working_crs is None:
        raise ValueError("无法选择面积投影，请提供 area_crs")
    target = target.to_crs(working_crs)
    aoi = aoi.to_crs(working_crs)
    clipped = gpd.clip(target, aoi, keep_geom_type=True)
    target_area = float(clipped.geometry.area.sum())
    union = aoi.geometry.union_all() if hasattr(aoi.geometry, "union_all") else aoi.unary_union
    aoi_area = float(union.area)
    ratio = target_area / aoi_area if aoi_area else None
    output = _output_path(context, arguments, "area_ratio_target")
    _write_vector(clipped, output)
    return ToolResult(
        artifacts=[_artifact(output, "面积占比统计目标")],
        metrics={"target_area_m2": target_area, "aoi_area_m2": aoi_area, "area_ratio": ratio, "area_percent": ratio * 100 if ratio is not None else None, "area_crs": str(working_crs)},
    )


def vector_size_classify(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, pd, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    measure = str(arguments.get("measure", "length"))
    method = str(arguments.get("classification_method") or "fixed").lower()
    field = str(arguments.get("field", "size_cls"))
    value_field = str(arguments.get("value_field", "size_val"))
    if gdf.crs is None:
        raise ValueError("尺寸分类输入缺少 CRS")
    working_crs = arguments.get("measure_crs") or (gdf.estimate_utm_crs() if gdf.crs.is_geographic else gdf.crs)
    measured = gdf.to_crs(working_crs)
    if measure == "area":
        values = measured.geometry.area
        unit = "m2"
    elif measure == "major_axis":
        rectangles = measured.geometry.minimum_rotated_rectangle()
        values = rectangles.boundary.apply(
            lambda boundary: max((segment.length for segment in _segments(boundary)), default=0.0)
        )
        unit = "m"
    else:
        values = measured.geometry.length
        unit = "m"
    valid_values = pd.Series([float(value) for value in values if pd.notna(value) and math.isfinite(float(value))])
    if valid_values.empty:
        raise ValueError("尺寸分类没有可用于计算阈值的有效要素")

    automatic = method in {"auto", "adaptive", "quantile"} or (
        arguments.get("small_max") is None and arguments.get("medium_max") is None
    )
    quantiles = arguments.get("quantiles") or [1 / 3, 2 / 3]
    if automatic:
        if not isinstance(quantiles, (list, tuple)) or len(quantiles) != 2:
            raise ValueError("quantiles must contain two values")
        lower_q, upper_q = float(quantiles[0]), float(quantiles[1])
        if not 0 < lower_q < upper_q < 1:
            raise ValueError("quantiles must satisfy 0 < lower < upper < 1")
        small_max = float(valid_values.quantile(lower_q))
        medium_max = float(valid_values.quantile(upper_q))
        if small_max >= medium_max:
            epsilon = max(abs(small_max) * 1e-9, 1e-9)
            medium_max = small_max + epsilon
        method = "quantile"
    else:
        if arguments.get("small_max") is None or arguments.get("medium_max") is None:
            raise ValueError("fixed size classification requires small_max and medium_max")
        small_max = float(arguments["small_max"])
        medium_max = float(arguments["medium_max"])
        if small_max >= medium_max:
            raise ValueError("small_max must be less than medium_max")
        lower_q, upper_q = None, None
    classes = values.apply(lambda value: "小型" if value < small_max else ("中型" if value < medium_max else "大型"))
    gdf[field] = classes.to_numpy()
    gdf[value_field] = values.to_numpy()
    output = _output_path(context, arguments, "size_classified")
    _write_vector(gdf, output)
    artifacts = [_artifact(output, "目标尺寸分类结果")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    class_counts = {str(key): int(value) for key, value in classes.value_counts().items()}
    warnings: list[str] = []
    if automatic and len(class_counts) < 3:
        warnings.append("面积值存在大量重复或样本过少，自动分位数阈值未形成完整的三类")
    metrics: dict[str, Any] = {
        "class_counts": class_counts,
        "measure": measure,
        "unit": unit,
        "thresholds": [small_max, medium_max],
        "classification_method": method,
        "measure_statistics": {
            "count": int(valid_values.size),
            "minimum": float(valid_values.min()),
            "maximum": float(valid_values.max()),
            "mean": float(valid_values.mean()),
            "median": float(valid_values.median()),
        },
    }
    if automatic:
        metrics["quantiles"] = [lower_q, upper_q]
    return ToolResult(
        artifacts=artifacts,
        metrics=metrics,
        warnings=warnings,
    )


def vector_density_render(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
    except ImportError as exc:
        raise RuntimeError("密度图渲染需要 geopandas、numpy 和 rasterio") from exc
    gdf = gpd.read_file(_uri(inputs["input"]))
    if gdf.empty:
        raise ValueError("密度图输入矢量为空")
    if gdf.crs is None:
        raise ValueError("密度图输入矢量缺少 CRS")
    working_crs = arguments.get("working_crs") or (gdf.estimate_utm_crs() if gdf.crs.is_geographic else gdf.crs)
    if working_crs is None:
        raise ValueError("无法自动选择密度图投影，请提供 working_crs")
    working = gdf.to_crs(working_crs)
    centroids = working.geometry.centroid
    minx, miny, maxx, maxy = working.total_bounds
    span = max(maxx - minx, maxy - miny)
    cell_size = float(arguments.get("cell_size") or max(span / 512.0, 1.0))
    bandwidth = float(arguments.get("bandwidth") or cell_size * 5)
    padding = max(bandwidth * 3, cell_size)
    minx -= padding
    miny -= padding
    maxx += padding
    maxy += padding
    width = max(1, int(math.ceil((maxx - minx) / cell_size)))
    height = max(1, int(math.ceil((maxy - miny) / cell_size)))
    max_dimension = int(arguments.get("max_dimension", 8192))
    if width > max_dimension or height > max_dimension:
        scale = max(width / max_dimension, height / max_dimension)
        cell_size *= scale
        width = max(1, int(math.ceil((maxx - minx) / cell_size)))
        height = max(1, int(math.ceil((maxy - miny) / cell_size)))
    weights_field = arguments.get("weight_field")
    weights = working[weights_field].astype(float).to_numpy() if weights_field else np.ones(len(working), dtype="float64")
    histogram, _, _ = np.histogram2d(
        centroids.y.to_numpy(),
        centroids.x.to_numpy(),
        bins=[height, width],
        range=[[miny, maxy], [minx, maxx]],
        weights=weights,
    )
    density = np.flipud(histogram).astype("float64")
    sigma = max(bandwidth / cell_size, 0.5)
    radius = max(1, int(math.ceil(3 * sigma)))
    axis = np.arange(-radius, radius + 1, dtype="float64")
    kernel = np.exp(-(axis**2) / (2 * sigma**2))
    kernel /= kernel.sum()

    def convolve_axis(array: Any, axis_index: int) -> Any:
        return np.apply_along_axis(
            lambda values: np.convolve(np.pad(values, (radius, radius), mode="constant"), kernel, mode="valid"),
            axis_index,
            array,
        )

    density = convolve_axis(convolve_axis(density, 0), 1)
    density_per_km2 = density / ((cell_size * cell_size) / 1_000_000.0)
    transform = from_origin(minx, maxy, cell_size, cell_size)
    output_dir = Path(context.output_dir) / context.node_id
    output_dir.mkdir(parents=True, exist_ok=True)
    density_path = output_dir / "building_density.tif"
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": "float32",
        "crs": working_crs,
        "transform": transform,
        "nodata": 0.0,
        "compress": "deflate",
    }
    with rasterio.open(density_path, "w", **profile) as dst:
        dst.write(density_per_km2.astype("float32"), 1)

    positive = density_per_km2[density_per_km2 > 0]
    upper = float(np.percentile(positive, 99)) if positive.size else 1.0
    normalized = np.clip(density_per_km2 / max(upper, 1e-12), 0, 1)
    rgba = np.zeros((4, height, width), dtype="uint8")
    rgba[0] = (np.clip(normalized * 2, 0, 1) * 255).astype("uint8")
    rgba[1] = (np.clip(1 - abs(normalized * 2 - 1), 0, 1) * 255).astype("uint8")
    rgba[2] = (np.clip(1 - normalized * 2, 0, 1) * 255).astype("uint8")
    rgba[3] = np.where(density_per_km2 > 0, 220, 0).astype("uint8")
    render_path = output_dir / "building_density_render.tif"
    render_profile = profile.copy()
    render_profile.update(count=4, dtype="uint8", nodata=None, photometric="RGB")
    with rasterio.open(render_path, "w", **render_profile) as dst:
        dst.write(rgba)
        dst.colorinterp = (
            rasterio.enums.ColorInterp.red,
            rasterio.enums.ColorInterp.green,
            rasterio.enums.ColorInterp.blue,
            rasterio.enums.ColorInterp.alpha,
        )
    return ToolResult(
        artifacts=[
            Artifact(id="building_density", uri=str(density_path), kind=AssetKind.raster, media_type="image/tiff; application=geotiff", title="建筑密度数值栅格"),
            Artifact(id="building_density_render", uri=str(render_path), kind=AssetKind.raster, media_type="image/tiff; application=geotiff", title="建筑密度渲染图"),
        ],
        metrics={
            "building_count": len(working),
            "cell_size_m": cell_size,
            "bandwidth_m": bandwidth,
            "max_density_per_km2": float(density_per_km2.max()),
            "working_crs": str(working_crs),
        },
    )


def _segments(boundary: Any) -> list[Any]:
    from shapely.geometry import LineString

    coords = list(boundary.coords)
    return [LineString([coords[index], coords[index + 1]]) for index in range(len(coords) - 1)]


def building_volume(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    height_field = str(arguments.get("height_field", "height_m"))
    if height_field not in gdf.columns:
        raise ValueError(f"建筑高度字段不存在：{height_field}")
    area, used_crs, warnings = _area_values(gdf, arguments.get("area_crs"))
    heights = gdf[height_field].astype(float).clip(lower=0)
    volumes = area * heights
    gdf["area_m2"] = area.to_numpy()
    gdf["volume_m3"] = volumes.to_numpy()
    output = _output_path(context, arguments, "building_volume")
    _write_vector(gdf, output)
    warnings.append("建筑体量按占地面积×高度估算，表示外包络体量，不等同于室内净体积")
    return ToolResult(
        artifacts=[_artifact(output, "建筑高度与体量结果")],
        metrics={"building_count": len(gdf), "total_footprint_area_m2": float(area.sum()), "mean_height_m": float(heights.mean()) if len(gdf) else 0.0, "total_building_volume_m3": float(volumes.sum()), "area_crs": used_crs},
        warnings=warnings,
    )


def pv_potential(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    roofs = gpd.read_file(_uri(inputs["input"]))
    slope_field = str(arguments.get("slope_field", "slope_deg"))
    aspect_field = str(arguments.get("aspect_field", "aspect_deg"))
    shadow_field = arguments.get("shadow_fraction_field")
    for field in (slope_field, aspect_field):
        if field not in roofs.columns:
            raise ValueError(f"屋顶属性字段不存在：{field}")
    max_slope = float(arguments.get("max_slope", 30))
    module_power_kw_m2 = float(arguments.get("module_power_kw_m2", 0.2))
    slope = roofs[slope_field].astype(float)
    aspect = roofs[aspect_field].astype(float) % 360
    north = (aspect >= 315) | (aspect <= 45)
    selected = roofs[(slope < max_slope) & ~north].copy()
    area, used_crs, warnings = _area_values(selected, arguments.get("area_crs"))
    usable_fraction = 1.0
    if shadow_field:
        if shadow_field not in selected.columns:
            raise ValueError(f"阴影比例字段不存在：{shadow_field}")
        usable_fraction = (1 - selected[shadow_field].astype(float).clip(0, 1))
    else:
        warnings.append("未提供阴影比例字段；结果尚未剔除烟囱及其他障碍物的动态阴影")
    usable_area = area * usable_fraction
    capacity_kw = usable_area * module_power_kw_m2
    selected["usable_m2"] = usable_area.to_numpy()
    selected["capacity_kw"] = capacity_kw.to_numpy()
    metrics: dict[str, Any] = {
        "input_roof_plane_count": len(roofs),
        "usable_roof_plane_count": len(selected),
        "usable_area_m2": float(usable_area.sum()),
        "installed_capacity_kw": float(capacity_kw.sum()),
        "module_power_kw_m2": module_power_kw_m2,
        "area_crs": used_crs,
    }
    specific_yield = arguments.get("specific_yield_kwh_per_kw")
    irradiation = arguments.get("annual_irradiation_kwh_m2")
    performance_ratio = float(arguments.get("performance_ratio", 0.8))
    if specific_yield is not None:
        metrics["annual_energy_kwh"] = float(capacity_kw.sum()) * float(specific_yield)
        metrics["energy_method"] = "specific_yield"
    elif irradiation is not None:
        metrics["annual_energy_kwh"] = float(capacity_kw.sum()) * float(irradiation) * performance_ratio
        metrics["energy_method"] = "irradiation_x_performance_ratio"
        metrics["performance_ratio"] = performance_ratio
    else:
        warnings.append("200 W/m² 只能计算装机容量；缺少年辐照量或单位装机年发电量，未生成年度发电量")
    output = _output_path(context, arguments, "pv_potential")
    _write_vector(selected, output)
    return ToolResult(artifacts=[_artifact(output, "屋顶光伏候选区")], metrics=metrics, warnings=warnings)
