from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import ToolContext
from ..schemas import ToolResult
from .gis import _artifact, _output_path, _package_shapefile, _uri, _write_vector


def categorical_mask_to_vector(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
        import shapely
        from rasterio.features import shapes
        from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
    except ImportError as exc:
        raise RuntimeError("分类掩膜矢量化需要 rasterio、numpy、shapely 和 geopandas") from exc

    source = Path(_uri(inputs["input"]))
    class_value = int(arguments["class_value"])
    class_name = str(arguments.get("class_name") or f"class_{class_value}")
    band = int(arguments.get("band", 1))
    merge_adjacent = bool(arguments.get("merge_adjacent", True))
    minimum_pixels = int(arguments.get("minimum_pixels", 1))
    geometries: list[Any] = []
    pixel_count = 0

    with rasterio.open(source) as src:
        if band < 1 or band > src.count:
            raise ValueError(f"band {band} exceeds mask band count {src.count}")
        crs = src.crs
        for _, window in src.block_windows(band):
            data = src.read(band, window=window)
            selected = data == class_value
            selected_count = int(np.count_nonzero(selected))
            if not selected_count:
                continue
            pixel_count += selected_count
            shape_data = data
            if shape_data.dtype not in (np.dtype("int16"), np.dtype("int32"), np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
                shape_data = shape_data.astype("int32")
            for geometry, value in shapes(shape_data, mask=selected, transform=src.window_transform(window)):
                if int(value) == class_value:
                    geometries.append(shape(geometry))
        transform = src.transform
        projected_pixel_area = abs(transform.a * transform.e - transform.b * transform.d) if crs and crs.is_projected else None

    def polygon_parts(geometry: Any) -> list[Any]:
        if geometry is None or geometry.is_empty:
            return []
        if isinstance(geometry, Polygon):
            return [geometry]
        if isinstance(geometry, (MultiPolygon, GeometryCollection)):
            return [part for child in geometry.geoms for part in polygon_parts(child)]
        return []

    if geometries and merge_adjacent:
        merged = shapely.union_all(geometries) if hasattr(shapely, "union_all") else shapely.ops.unary_union(geometries)
        geometries = polygon_parts(merged)
    if minimum_pixels > 1 and projected_pixel_area:
        minimum_area = minimum_pixels * projected_pixel_area
        geometries = [geometry for geometry in geometries if geometry.area >= minimum_area]

    gdf = gpd.GeoDataFrame(
        {
            "class_id": [class_value] * len(geometries),
            "class_name": [class_name] * len(geometries),
            "source": [source.name] * len(geometries),
        },
        geometry=geometries,
        crs=crs,
    )
    if len(gdf):
        invalid = ~gdf.geometry.is_valid & ~gdf.geometry.isna()
        if bool(invalid.any()):
            try:
                gdf.loc[invalid, gdf.geometry.name] = gdf.loc[invalid, gdf.geometry.name].apply(shapely.make_valid)
            except AttributeError:
                gdf.loc[invalid, gdf.geometry.name] = gdf.loc[invalid, gdf.geometry.name].buffer(0)

    output = _output_path(context, arguments, f"{class_name}_vector", ".gpkg")
    _write_vector(gdf, output)
    artifacts = [_artifact(output, f"{class_name}矢量提取结果")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    metrics: dict[str, Any] = {
        "class_value": class_value,
        "class_name": class_name,
        "pixel_count": pixel_count,
        "feature_count": len(gdf),
        "source_mask": str(source),
        "crs": str(crs) if crs else None,
    }
    if projected_pixel_area is not None:
        metrics["raster_area_m2"] = pixel_count * projected_pixel_area
    warnings: list[str] = []
    if crs is None:
        warnings.append("分类掩膜缺少 CRS；生成的矢量无法进行可靠面积和空间叠加分析")
    if class_name in {"建筑", "大棚", "彩钢房"}:
        warnings.append("分类掩膜按连通区域矢量化；相互接触的目标可能合并，图斑数量不等同于实例检测数量")
    return ToolResult(artifacts=artifacts, metrics=metrics, warnings=warnings)
