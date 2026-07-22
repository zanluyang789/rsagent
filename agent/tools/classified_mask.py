from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import ToolContext
from ..schemas import ToolResult
from .gis import _artifact, _output_path, _package_shapefile, _write_vector


_RASTER_SUFFIXES = {".tif", ".tiff", ".img", ".vrt", ".jp2"}


def _raster_sources(value: Any) -> list[Path]:
    """Collect raster paths from an asset, artifact list, tool result, or directory."""
    sources: list[Path] = []
    seen: set[str] = set()

    def add(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                add(child)
            return
        if isinstance(item, dict):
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
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                sources.append(candidate)

    add(value)
    if not sources:
        raise ValueError("分类掩膜输入中没有找到 tif/tiff/img/vrt/jp2 栅格成果")
    return sources


def categorical_mask_to_vector(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        import rasterio
        import shapely
        from rasterio.features import shapes
        from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError("分类掩膜矢量化需要 rasterio、numpy、shapely 和 geopandas") from exc

    sources = _raster_sources(inputs["input"])
    class_value = int(arguments["class_value"])
    class_name = str(arguments.get("class_name") or f"class_{class_value}")
    band = int(arguments.get("band", 1))
    merge_adjacent = bool(arguments.get("merge_adjacent", True))
    minimum_pixels = int(arguments.get("minimum_pixels", 1))

    def polygon_parts(geometry: Any) -> list[Any]:
        if geometry is None or geometry.is_empty:
            return []
        if isinstance(geometry, Polygon):
            return [geometry]
        if isinstance(geometry, (MultiPolygon, GeometryCollection)):
            return [part for child in geometry.geoms for part in polygon_parts(child)]
        return []

    frames: list[Any] = []
    source_metrics: list[dict[str, Any]] = []
    total_pixel_count = 0
    total_raster_area = 0.0
    all_sources_have_projected_area = True
    target_crs: Any = None
    missing_crs: list[str] = []

    for source in sources:
        geometries: list[Any] = []
        source_pixel_count = 0
        with rasterio.open(source) as src:
            if band < 1 or band > src.count:
                raise ValueError(f"{source}: band {band} exceeds mask band count {src.count}")
            source_crs = src.crs
            if target_crs is None and source_crs is not None:
                target_crs = source_crs
            if source_crs is None:
                missing_crs.append(source.name)
            for _, window in src.block_windows(band):
                data = src.read(band, window=window)
                selected = data == class_value
                selected_count = int(np.count_nonzero(selected))
                if not selected_count:
                    continue
                source_pixel_count += selected_count
                shape_data = data
                if shape_data.dtype not in (
                    np.dtype("int16"),
                    np.dtype("int32"),
                    np.dtype("uint8"),
                    np.dtype("uint16"),
                    np.dtype("float32"),
                ):
                    shape_data = shape_data.astype("int32")
                for geometry, value in shapes(shape_data, mask=selected, transform=src.window_transform(window)):
                    if int(value) == class_value:
                        geometries.append(shape(geometry))
            transform = src.transform
            projected_pixel_area = (
                abs(transform.a * transform.e - transform.b * transform.d)
                if source_crs and source_crs.is_projected
                else None
            )

        if geometries and merge_adjacent:
            merged = shapely.union_all(geometries) if hasattr(shapely, "union_all") else unary_union(geometries)
            geometries = polygon_parts(merged)
        if minimum_pixels > 1 and projected_pixel_area:
            minimum_area = minimum_pixels * projected_pixel_area
            geometries = [geometry for geometry in geometries if geometry.area >= minimum_area]

        frame = gpd.GeoDataFrame(
            {
                "class_id": [class_value] * len(geometries),
                "class_name": [class_name] * len(geometries),
                "source": [source.name] * len(geometries),
            },
            geometry=geometries,
            crs=source_crs,
        )
        if len(frame):
            invalid = ~frame.geometry.is_valid & ~frame.geometry.isna()
            if bool(invalid.any()):
                try:
                    frame.loc[invalid, frame.geometry.name] = frame.loc[invalid, frame.geometry.name].apply(shapely.make_valid)
                except AttributeError:
                    frame.loc[invalid, frame.geometry.name] = frame.loc[invalid, frame.geometry.name].buffer(0)
        frames.append(frame)
        total_pixel_count += source_pixel_count
        metric: dict[str, Any] = {
            "source_mask": str(source),
            "pixel_count": source_pixel_count,
            "feature_count": len(frame),
            "crs": str(source_crs) if source_crs else None,
        }
        if projected_pixel_area is None:
            all_sources_have_projected_area = False
        else:
            raster_area = source_pixel_count * projected_pixel_area
            total_raster_area += raster_area
            metric["raster_area_m2"] = raster_area
        source_metrics.append(metric)

    if target_crs is not None and missing_crs:
        raise ValueError(
            f"多景分类掩膜中存在缺少 CRS 的文件，无法与其他影像可靠合并：{', '.join(missing_crs)}"
        )
    normalized = [
        frame.to_crs(target_crs) if target_crs is not None and frame.crs != target_crs else frame
        for frame in frames
    ]
    gdf = gpd.GeoDataFrame(
        pd.concat(normalized, ignore_index=True, sort=False),
        geometry="geometry",
        crs=target_crs,
    )

    output = _output_path(context, arguments, f"{class_name}_vector", ".gpkg")
    _write_vector(gdf, output)
    artifacts = [_artifact(output, f"{class_name}矢量提取结果")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    metrics: dict[str, Any] = {
        "class_value": class_value,
        "class_name": class_name,
        "pixel_count": total_pixel_count,
        "feature_count": len(gdf),
        "source_mask_count": len(sources),
        "source_masks": [str(source) for source in sources],
        "per_source": source_metrics,
        "crs": str(target_crs) if target_crs else None,
    }
    if len(sources) == 1:
        metrics["source_mask"] = str(sources[0])
    if all_sources_have_projected_area:
        metrics["raster_area_m2"] = total_raster_area
    warnings: list[str] = []
    if target_crs is None:
        warnings.append("分类掩膜缺少 CRS；生成的矢量无法进行可靠面积和空间叠加分析")
    if class_name in {"建筑", "大棚", "彩钢房"}:
        warnings.append("分类掩膜按连通区域矢量化；相互接触的目标可能合并，图斑数量不等同于实例检测数量")
    return ToolResult(artifacts=artifacts, metrics=metrics, warnings=warnings)
