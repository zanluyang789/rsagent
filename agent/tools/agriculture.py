from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..registry import NeedsInputError, ToolContext
from ..schemas import ToolResult
from .gis import _area_values, _artifact, _output_path, _package_shapefile, _uri, _write_vector


_RASTER_SUFFIXES = {".tif", ".tiff", ".img", ".vrt", ".jp2"}


def _ndvi_sources(value: Any) -> list[Path]:
    sources: list[Path] = []
    seen: set[str] = set()

    def add(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                add(child)
            return
        metadata = getattr(item, "metadata", None)
        title = getattr(item, "title", None)
        if isinstance(item, dict):
            metadata = item.get("metadata") or metadata
            title = item.get("title") or title
            artifacts = item.get("artifacts")
            if artifacts is not None:
                add(artifacts)
                return
            uri = item.get("uri") or item.get("path")
        else:
            artifacts = getattr(item, "artifacts", None)
            if artifacts is not None:
                add(artifacts)
                return
            uri = getattr(item, "uri", None)
        if isinstance(metadata, dict) and metadata.get("product") == "ndvi_class":
            return
        if title and "分级" in str(title):
            return
        path = Path(str(uri if uri is not None else item))
        candidates = (
            sorted(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in _RASTER_SUFFIXES
            )
            if path.is_dir()
            else [path]
        )
        for candidate in candidates:
            if candidate.suffix.lower() not in _RASTER_SUFFIXES:
                continue
            lowered = candidate.stem.lower()
            if "class" in lowered and "ndvi" in lowered:
                continue
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                sources.append(candidate)

    add(value)
    if not sources:
        raise NeedsInputError("NDVI 输入中没有找到连续值 NDVI 栅格")
    return sources


def _tag_float(tags: dict[str, str], name: str) -> float | None:
    try:
        return float(tags[name]) if tags.get(name) is not None else None
    except (TypeError, ValueError):
        return None


def _ndvi_calibration(source: Any, path: Path, arguments: dict[str, Any]) -> tuple[float, float, dict[str, Any], list[str]]:
    explicit_scale = arguments.get("ndvi_scale")
    explicit_offset = arguments.get("ndvi_offset")
    metadata_scale = float(source.scales[0]) if source.scales and source.scales[0] is not None else 1.0
    metadata_offset = float(source.offsets[0]) if source.offsets and source.offsets[0] is not None else 0.0
    tags = source.tags(1)
    raw_min = _tag_float(tags, "STATISTICS_MINIMUM")
    raw_max = _tag_float(tags, "STATISTICS_MAXIMUM")
    if raw_min is None or raw_max is None:
        preview = source.read(
            1,
            out_shape=(min(source.height, 512), min(source.width, 512)),
            masked=True,
        )
        values = preview.compressed()
        if values.size:
            raw_min = float(values.min())
            raw_max = float(values.max())

    warnings: list[str] = []
    if explicit_scale is not None or explicit_offset is not None:
        scale = float(explicit_scale if explicit_scale is not None else metadata_scale)
        offset = float(explicit_offset if explicit_offset is not None else metadata_offset)
        source_name = "task_parameters"
        basis = f"按任务参数换算：NDVI=DN×{scale:g}{offset:+g}"
    elif metadata_scale != 1.0 or metadata_offset != 0.0:
        scale = metadata_scale
        offset = metadata_offset
        source_name = "raster_metadata"
        basis = f"按栅格 Scale/Offset 换算：NDVI=DN×{scale:g}{offset:+g}"
    elif (
        raw_min is not None
        and raw_max is not None
        and raw_min >= -1.2
        and raw_max <= 1.2
    ):
        scale = 1.0
        offset = 0.0
        source_name = "native_float_ndvi"
        basis = "栅格数值已位于标准 NDVI 范围，直接使用"
    elif (
        bool(arguments.get("auto_ndvi_scale", True))
        and "ndvi" in path.stem.lower()
        and raw_min is not None
        and raw_max is not None
        and raw_min >= -10_000
        and raw_max <= 10_000
        and max(abs(raw_min), abs(raw_max)) > 1.2
        and str(source.dtypes[0]).lower() not in {"uint8", "ubyte"}
    ):
        scale = 0.0001
        offset = 0.0
        source_name = "inferred_scaled_ndvi_10000"
        basis = (
            f"{path.name} 文件名含 NDVI、原始范围 {raw_min:g}–{raw_max:g}，"
            "按常见整数缩放编码换算：NDVI=DN×0.0001"
        )
    else:
        range_text = (
            f"{raw_min:g}–{raw_max:g}"
            if raw_min is not None and raw_max is not None
            else "无法确定"
        )
        raise NeedsInputError(
            f"{path.name} 的 NDVI 编码无法可靠判断（原始范围 {range_text}）；"
            "请提供 ndvi_scale/ndvi_offset，或上传值域为 -1 到 1 且带正确 NoData 的 NDVI 栅格"
        )
    if source_name not in {"native_float_ndvi"}:
        warnings.append(basis)
    return scale, offset, {
        "source": str(path),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "ndvi_scale": scale,
        "ndvi_offset": offset,
        "scale_source": source_name,
        "conversion_basis": basis,
    }, warnings


def cropland_ndvi_classify(
    context: ToolContext,
    inputs: dict[str, Any],
    arguments: dict[str, Any],
) -> ToolResult:
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        import rasterio
        from rasterio.features import geometry_mask, shapes
        from rasterio.windows import bounds as window_bounds
        from shapely.geometry import box, shape
    except ImportError as exc:
        raise RuntimeError("耕地 NDVI 分析需要 geopandas、numpy、pandas、rasterio 和 shapely") from exc

    cropland_value = inputs.get("cropland") or inputs.get("polygons") or inputs.get("input")
    ndvi_value = inputs.get("ndvi") or inputs.get("raster")
    if cropland_value is None or ndvi_value is None:
        raise NeedsInputError("耕地 NDVI 分析需要耕地面矢量和连续值 NDVI 栅格")
    cropland = gpd.read_file(_uri(cropland_value))
    if cropland.empty:
        raise NeedsInputError("耕地矢量为空")
    if cropland.crs is None:
        raise NeedsInputError("耕地矢量缺少坐标系")
    sources = _ndvi_sources(ndvi_value)
    thresholds = arguments.get("ndvi_thresholds") or [
        arguments.get("low_threshold", 0.2),
        arguments.get("high_threshold", 0.5),
    ]
    if len(thresholds) != 2 or not -1 <= float(thresholds[0]) < float(thresholds[1]) <= 1:
        raise ValueError("ndvi_thresholds 必须是 -1 到 1 之间的两个升序数值")
    low, high = float(thresholds[0]), float(thresholds[1])
    labels = arguments.get("class_labels") or ["裸土/病害", "长势一般", "长势良好"]
    if len(labels) != 3:
        raise ValueError("class_labels 必须包含三个类别")
    all_touched = bool(arguments.get("all_touched", True))

    frames: list[Any] = []
    target_crs: Any = None
    warnings: list[str] = []
    calibrations: list[dict[str, Any]] = []
    pixel_counts = {str(label): 0 for label in labels}
    ndvi_sums = {str(label): 0.0 for label in labels}
    outside_range_count = 0

    for source_path in sources:
        with rasterio.open(source_path) as source:
            if source.crs is None:
                raise NeedsInputError(f"{source_path.name} 缺少坐标系")
            scale, offset, calibration, source_warnings = _ndvi_calibration(source, source_path, arguments)
            calibrations.append(calibration)
            warnings.extend(source_warnings)
            local = cropland.to_crs(source.crs)
            union = local.geometry.union_all() if hasattr(local.geometry, "union_all") else local.unary_union
            if union.is_empty or not union.intersects(box(*source.bounds)):
                warnings.append(f"{source_path.name} 与耕地范围不相交，已跳过")
                continue
            records: list[dict[str, Any]] = []
            for _, window in source.block_windows(1):
                block_bounds = window_bounds(window, source.transform)
                if not union.intersects(box(*block_bounds)):
                    continue
                raw = source.read(1, window=window, masked=True).astype("float64")
                ndvi = raw.data * scale + offset
                inside = geometry_mask(
                    [union.__geo_interface__],
                    out_shape=raw.shape,
                    transform=source.window_transform(window),
                    invert=True,
                    all_touched=all_touched,
                )
                valid = (
                    inside
                    & (~np.ma.getmaskarray(raw))
                    & np.isfinite(raw.data)
                    & np.isfinite(ndvi)
                )
                outside_range_count += int(np.count_nonzero(valid & ((ndvi < -1.0) | (ndvi > 1.0))))
                valid &= (ndvi >= -1.0) & (ndvi <= 1.0)
                if not bool(valid.any()):
                    continue
                classes = np.zeros(raw.shape, dtype="uint8")
                classes[valid & (ndvi < low)] = 1
                classes[valid & (ndvi >= low) & (ndvi <= high)] = 2
                classes[valid & (ndvi > high)] = 3
                transform = source.window_transform(window)
                for class_id, label in enumerate(labels, 1):
                    selected = classes == class_id
                    amount = int(np.count_nonzero(selected))
                    if not amount:
                        continue
                    pixel_counts[str(label)] += amount
                    ndvi_sums[str(label)] += float(ndvi[selected].sum())
                for geometry, value in shapes(classes, mask=classes > 0, transform=transform):
                    class_id = int(value)
                    geometry_value = shape(geometry).intersection(union)
                    if not geometry_value.is_empty:
                        records.append(
                            {
                                "class_id": class_id,
                                "growth_cls": str(labels[class_id - 1]),
                                "source": source_path.name,
                                "geometry": geometry_value,
                            }
                        )
            if not records:
                continue
            frame = gpd.GeoDataFrame(records, geometry="geometry", crs=source.crs)
            if target_crs is None:
                target_crs = source.crs
            elif frame.crs != target_crs:
                frame = frame.to_crs(target_crs)
            frames.append(frame)

    if outside_range_count:
        warnings.append(f"有 {outside_range_count} 个耕地内像元换算后超出 NDVI[-1,1]，已按无效值剔除")
    if not frames:
        raise NeedsInputError("耕地范围内没有可用于长势分析的有效 NDVI 像元")
    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True, sort=False),
        geometry="geometry",
        crs=target_crs,
    )
    result = combined.dissolve(by=["class_id", "growth_cls"], as_index=False)
    result["mean_ndvi"] = [
        ndvi_sums[str(label)] / pixel_counts[str(label)]
        if pixel_counts[str(label)]
        else math.nan
        for label in result["growth_cls"]
    ]
    areas, used_crs, area_warnings = _area_values(result, arguments.get("area_crs"))
    result["area_m2"] = areas
    warnings.extend(area_warnings)
    total_area = float(result["area_m2"].sum())
    result["area_pct"] = result["area_m2"] / total_area * 100 if total_area else 0.0
    output = _output_path(
        context,
        {**arguments, "format": arguments.get("format", "shp")},
        "cropland_ndvi_growth",
        ".shp",
    )
    _write_vector(result, output)
    artifacts = [_artifact(output, "耕地 NDVI 作物长势三级分类")]
    package = _package_shapefile(output)
    if package:
        artifacts.append(package)
    area_by_class = {
        str(row.growth_cls): float(row.area_m2)
        for row in result.itertuples()
    }
    area_ratio = {
        str(row.growth_cls): float(row.area_pct) / 100.0
        for row in result.itertuples()
    }
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "source_count": len(sources),
            "ndvi_thresholds": [low, high],
            "class_labels": [str(item) for item in labels],
            "class_pixel_count": pixel_counts,
            "area_by_class_m2": area_by_class,
            "area_ratio_by_class": area_ratio,
            "total_cropland_ndvi_area_m2": total_area,
            "area_crs": used_crs,
            "calibrations": calibrations,
            "all_touched": all_touched,
        },
        warnings=list(dict.fromkeys(warnings)),
    )
