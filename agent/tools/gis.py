from __future__ import annotations

import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

from ..registry import ToolContext
from ..schemas import Artifact, AssetKind, ToolResult


def _geo_imports() -> tuple[Any, Any, Any, Any]:
    try:
        import geopandas as gpd
        import pandas as pd
        import shapely
        from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
    except ImportError as exc:
        raise RuntimeError("GIS 工具需要安装 geo 依赖：pip install -e '.[geo]'") from exc
    return gpd, pd, shapely, (LineString, MultiLineString, Polygon, MultiPolygon)


def _uri(value: Any) -> str:
    if hasattr(value, "uri"):
        return str(value.uri)
    if isinstance(value, dict):
        for key in ("uri", "path"):
            if value.get(key):
                return str(value[key])
        artifacts = value.get("artifacts")
        if artifacts:
            return _uri(artifacts[0])
    return str(value)


def _output_path(context: ToolContext, arguments: dict[str, Any], stem: str, default_suffix: str = ".gpkg") -> Path:
    explicit = arguments.get("output") or arguments.get("output_path")
    if explicit:
        path = Path(explicit)
    else:
        suffix = arguments.get("format", default_suffix)
        suffix = suffix if str(suffix).startswith(".") else f".{suffix}"
        path = Path(context.output_dir) / f"{context.node_id}_{stem}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_vector(gdf: Any, path: Path) -> None:
    if path.suffix.lower() != ".gpkg":
        gdf.to_file(path, encoding="utf-8")
        return

    # GeoPackage is SQLite based. Some NFS/CIFS/hostPath shared filesystems allow
    # ordinary file writes but cannot start SQLite transactions reliably. Build
    # the database on the container-local filesystem and copy the completed file
    # to the requested shared output path.
    with tempfile.TemporaryDirectory(prefix="rs-agent-gpkg-") as directory:
        staged = Path(directory) / path.name
        gdf.to_file(staged, encoding="utf-8", driver="GPKG", layer=path.stem)
        shutil.copy2(staged, path)


def _artifact(path: Path, title: str) -> Artifact:
    media = "application/geopackage+sqlite3" if path.suffix.lower() == ".gpkg" else None
    return Artifact(id=path.stem, uri=str(path), kind=AssetKind.vector, media_type=media, title=title)


def _package_shapefile(path: Path) -> Artifact | None:
    if path.suffix.lower() != ".shp":
        return None
    archive = path.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for sidecar in sorted(path.parent.glob(f"{path.stem}.*")):
            if sidecar == archive or not sidecar.is_file():
                continue
            bundle.write(sidecar, arcname=sidecar.name)
    return Artifact(id=f"{path.stem}_zip", uri=str(archive), kind=AssetKind.vector, media_type="application/zip", title="Shapefile 成果包")


def _area_values(gdf: Any, area_crs: str | None = None) -> tuple[Any, str, list[str]]:
    warnings: list[str] = []
    if gdf.crs is None:
        if not area_crs:
            raise ValueError("输入矢量没有 CRS；计算平方米面积前必须提供 area_crs")
        measured = gdf.set_crs(area_crs, allow_override=True)
        used_crs = str(area_crs)
        warnings.append("输入无 CRS，已按 area_crs 解释坐标；请确认该假设")
    elif gdf.crs.is_geographic:
        target = area_crs or gdf.estimate_utm_crs()
        if target is None:
            raise ValueError("无法自动选择面积投影，请提供 area_crs")
        measured = gdf.to_crs(target)
        used_crs = str(target)
        if not area_crs:
            warnings.append(f"面积使用自动估算的局部投影 {used_crs}")
    else:
        measured = gdf.to_crs(area_crs) if area_crs else gdf
        used_crs = str(measured.crs)
    return measured.geometry.area, used_crs, warnings


def inspect_asset(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    path = Path(_uri(inputs.get("input")))
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    metrics: dict[str, Any] = {"path": str(path), "size_bytes": path.stat().st_size, "suffix": suffix}
    warnings: list[str] = []
    if suffix in {".shp", ".gpkg", ".geojson", ".json"}:
        gpd, _, _, _ = _geo_imports()
        gdf = gpd.read_file(path)
        metrics.update(
            feature_count=len(gdf),
            crs=str(gdf.crs) if gdf.crs else None,
            geometry_types=sorted(gdf.geometry.geom_type.dropna().unique().tolist()),
            invalid_geometry_count=int((~gdf.geometry.is_valid & ~gdf.geometry.isna()).sum()),
            empty_geometry_count=int(gdf.geometry.is_empty.sum()),
            fields=[str(column) for column in gdf.columns if column != gdf.geometry.name],
            bounds=gdf.total_bounds.tolist() if len(gdf) else None,
        )
        if gdf.crs is None:
            warnings.append("矢量缺少坐标系")
    elif suffix in {".tif", ".tiff", ".img", ".vrt"}:
        try:
            import rasterio
        except ImportError as exc:
            raise RuntimeError("栅格检查需要 rasterio") from exc
        with rasterio.open(path) as src:
            metrics.update(
                crs=str(src.crs) if src.crs else None,
                width=src.width,
                height=src.height,
                band_count=src.count,
                dtypes=list(src.dtypes),
                bounds=list(src.bounds),
                resolution=list(src.res),
                nodata=src.nodata,
            )
            if src.crs is None:
                warnings.append("栅格缺少坐标系")
    return ToolResult(metrics=metrics, warnings=warnings)


def vector_smooth(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, shapely, geometry_types = _geo_imports()
    LineString, MultiLineString, Polygon, MultiPolygon = geometry_types
    source = Path(_uri(inputs["input"]))
    gdf = gpd.read_file(source)
    iterations = int(arguments.get("iterations", 2))
    ratio = float(arguments.get("ratio", 0.25))
    if not 0 < ratio < 0.5:
        raise ValueError("ratio must be between 0 and 0.5")

    def chaikin(coords: Iterable[Any], closed: bool) -> list[tuple[float, float]]:
        points = [(float(p[0]), float(p[1])) for p in coords]
        if closed and points and points[0] == points[-1]:
            points = points[:-1]
        for _ in range(iterations):
            result: list[tuple[float, float]] = []
            segment_count = len(points) if closed else len(points) - 1
            if not closed:
                result.append(points[0])
            for index in range(segment_count):
                a = points[index]
                b = points[(index + 1) % len(points)]
                result.append(((1 - ratio) * a[0] + ratio * b[0], (1 - ratio) * a[1] + ratio * b[1]))
                result.append((ratio * a[0] + (1 - ratio) * b[0], ratio * a[1] + (1 - ratio) * b[1]))
            if not closed:
                result.append(points[-1])
            points = result
        if closed:
            points.append(points[0])
        return points

    def smooth(geom: Any) -> Any:
        if geom is None or geom.is_empty:
            return geom
        if isinstance(geom, Polygon):
            exterior = chaikin(geom.exterior.coords, True)
            interiors = [chaikin(ring.coords, True) for ring in geom.interiors]
            return Polygon(exterior, interiors)
        if isinstance(geom, MultiPolygon):
            return MultiPolygon([smooth(part) for part in geom.geoms])
        if isinstance(geom, LineString):
            return LineString(chaikin(geom.coords, bool(geom.is_ring)))
        if isinstance(geom, MultiLineString):
            return MultiLineString([smooth(part) for part in geom.geoms])
        return geom

    gdf.geometry = gdf.geometry.apply(smooth)
    invalid = int((~gdf.geometry.is_valid & ~gdf.geometry.isna()).sum())
    if invalid:
        try:
            gdf.geometry = gdf.geometry.apply(shapely.make_valid)
        except AttributeError:
            gdf.geometry = gdf.geometry.buffer(0)
    output = _output_path(context, arguments, "smoothed")
    _write_vector(gdf, output)
    return ToolResult(artifacts=[_artifact(output, "平滑后的矢量")], metrics={"feature_count": len(gdf), "iterations": iterations})


def vector_merge(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, pd, _, _ = _geo_imports()
    # DeepSeek may use either the plural catalog name or the common singular
    # name with a list value. Accept both message shapes.
    values = inputs.get("inputs")
    if values is None:
        values = inputs.get("input")
    values = values or []
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError("vector_merge requires at least two inputs")
    frames = [gpd.read_file(_uri(value)) for value in values]
    target_crs = arguments.get("target_crs") or frames[0].crs
    if target_crs is None:
        raise ValueError("合并矢量缺少 CRS，必须提供 target_crs")
    normalized = []
    for frame in frames:
        if frame.crs is None:
            raise ValueError("待合并图层中存在无 CRS 图层")
        normalized.append(frame.to_crs(target_crs) if frame.crs != target_crs else frame)
    merged = gpd.GeoDataFrame(pd.concat(normalized, ignore_index=True, sort=False), crs=target_crs)
    output = _output_path(context, arguments, "merged")
    _write_vector(merged, output)
    return ToolResult(
        artifacts=[_artifact(output, "合并后的矢量")],
        metrics={"input_layer_count": len(frames), "feature_count": len(merged), "crs": str(target_crs)},
    )


def vector_filter_area(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    minimum = float(arguments.get("min_area", 0))
    maximum = arguments.get("max_area")
    maximum = float(maximum) if maximum is not None else None
    area, used_crs, warnings = _area_values(gdf, arguments.get("area_crs"))
    mask = area >= minimum
    if maximum is not None:
        mask &= area <= maximum
    result = gdf.loc[mask].copy()
    output = _output_path(context, arguments, "area_filtered")
    _write_vector(result, output)
    return ToolResult(
        artifacts=[_artifact(output, "面积筛选结果")],
        metrics={"input_count": len(gdf), "kept_count": len(result), "removed_count": len(gdf) - len(result), "min_area_m2": minimum, "max_area_m2": maximum, "area_crs": used_crs},
        warnings=warnings,
    )


def vector_clip(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    mask = gpd.read_file(_uri(inputs["mask"]))
    if gdf.crs is None or mask.crs is None:
        raise ValueError("裁剪图层和掩膜都必须具有 CRS")
    if mask.crs != gdf.crs:
        mask = mask.to_crs(gdf.crs)
    mode = arguments.get("mode", "clip")
    dissolved = mask.geometry.union_all() if hasattr(mask.geometry, "union_all") else mask.unary_union
    if mode == "select_intersects":
        result = gdf[gdf.geometry.intersects(dissolved)].copy()
    elif mode == "select_within":
        result = gdf[gdf.geometry.within(dissolved)].copy()
    else:
        result = gpd.clip(gdf, mask, keep_geom_type=bool(arguments.get("keep_geom_type", True)))
    output = _output_path(context, arguments, "clipped")
    _write_vector(result, output)
    return ToolResult(artifacts=[_artifact(output, "空间套合结果")], metrics={"input_count": len(gdf), "output_count": len(result), "mode": mode})


def vector_buffer(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    distance = float(arguments["distance"])
    if gdf.crs is None:
        raise ValueError("缓冲区输入缺少 CRS")
    original_crs = gdf.crs
    if gdf.crs.is_geographic:
        working_crs = arguments.get("working_crs") or gdf.estimate_utm_crs()
        if working_crs is None:
            raise ValueError("地理坐标缓冲必须提供 working_crs")
        working = gdf.to_crs(working_crs)
    else:
        working = gdf
    result = working.copy()
    result.geometry = working.geometry.buffer(distance)
    if result.crs != original_crs:
        result = result.to_crs(original_crs)
    output = _output_path(context, arguments, "buffer")
    _write_vector(result, output)
    return ToolResult(artifacts=[_artifact(output, "缓冲区")], metrics={"feature_count": len(result), "distance_m": distance})


def vector_add_area(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    field = str(arguments.get("field", "area_m2"))
    area, used_crs, warnings = _area_values(gdf, arguments.get("area_crs"))
    gdf[field] = area.to_numpy()
    output = _output_path(context, arguments, "with_area")
    _write_vector(gdf, output)
    return ToolResult(
        artifacts=[_artifact(output, "带面积字段的矢量")],
        metrics={"feature_count": len(gdf), "area_field": field, "total_area_m2": float(area.sum()), "area_crs": used_crs},
        warnings=warnings,
    )


def vector_repair(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, shapely, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    before = int((~gdf.geometry.is_valid & ~gdf.geometry.isna()).sum())

    def repair(geometry: Any) -> Any:
        if geometry is None or geometry.is_empty or geometry.is_valid:
            return geometry
        try:
            return shapely.make_valid(geometry)
        except AttributeError:
            return geometry.buffer(0)

    gdf.geometry = gdf.geometry.apply(repair)
    if arguments.get("remove_empty", True):
        gdf = gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty].copy()
    after = int((~gdf.geometry.is_valid & ~gdf.geometry.isna()).sum())
    output = _output_path(context, arguments, "repaired")
    _write_vector(gdf, output)
    warnings = [f"仍有 {after} 个无效几何未能自动修复"] if after else []
    return ToolResult(artifacts=[_artifact(output, "拓扑修复结果")], metrics={"invalid_before": before, "invalid_after": after, "feature_count": len(gdf)}, warnings=warnings)


def vector_reproject(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    target = arguments.get("target_crs")
    if not target:
        raise ValueError("target_crs is required; CGCS2000 3 度带还需确定分带或中央经线")
    gdf = gpd.read_file(_uri(inputs["input"]))
    if gdf.crs is None:
        source = arguments.get("source_crs")
        if not source:
            raise ValueError("输入无 CRS，必须提供 source_crs")
        gdf = gdf.set_crs(source)
    source_crs = str(gdf.crs)
    result = gdf.to_crs(target)
    output = _output_path(context, arguments, "reprojected")
    _write_vector(result, output)
    return ToolResult(artifacts=[_artifact(output, "坐标转换结果")], metrics={"source_crs": source_crs, "target_crs": str(result.crs), "feature_count": len(result)})


def vector_stats(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    metrics: dict[str, Any] = {"feature_count": len(gdf), "crs": str(gdf.crs) if gdf.crs else None}
    warnings: list[str] = []
    if len(gdf) and any(kind in {"Polygon", "MultiPolygon"} for kind in gdf.geometry.geom_type.unique()):
        area, used_crs, area_warnings = _area_values(gdf, arguments.get("area_crs"))
        metrics.update(total_area_m2=float(area.sum()), area_crs=used_crs)
        warnings.extend(area_warnings)
    group_field = arguments.get("group_by")
    if group_field:
        if group_field not in gdf.columns:
            raise ValueError(f"group field does not exist: {group_field}")
        metrics["groups"] = {str(k): int(v) for k, v in gdf.groupby(group_field, dropna=False).size().items()}
    return ToolResult(metrics=metrics, warnings=warnings)


def vector_export(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    gdf = gpd.read_file(_uri(inputs["input"]))
    output_format = str(arguments.get("format", "shp")).lower().lstrip(".")
    suffixes = {"shp": ".shp", "gpkg": ".gpkg", "geojson": ".geojson", "json": ".geojson"}
    if output_format not in suffixes:
        raise ValueError(f"unsupported vector output format: {output_format}")
    output = _output_path(context, {**arguments, "format": suffixes[output_format]}, "export")
    _write_vector(gdf, output)
    warnings: list[str] = []
    if output_format == "shp":
        long_fields = [str(field) for field in gdf.columns if field != gdf.geometry.name and len(str(field)) > 10]
        if long_fields:
            warnings.append(f"Shapefile 字段名最长 10 字符，以下字段可能被截断：{long_fields}")
    artifacts = [_artifact(output, f"{output_format.upper()} 矢量成果")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(
        artifacts=artifacts,
        metrics={"feature_count": len(gdf), "format": output_format, "crs": str(gdf.crs) if gdf.crs else None},
        warnings=warnings,
    )


def vector_count_within(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _, _ = _geo_imports()
    detections = gpd.read_file(_uri(inputs["detections"]))
    areas = gpd.read_file(_uri(inputs["areas"]))
    if detections.crs is None or areas.crs is None:
        raise ValueError("目标和统计区域都必须具有 CRS")
    if detections.crs != areas.crs:
        detections = detections.to_crs(areas.crs)
    points = detections.copy()
    points.geometry = points.geometry.representative_point()
    area_id = str(arguments.get("area_id_field", "_area_id"))
    if area_id == "_area_id":
        areas[area_id] = [str(i) for i in range(len(areas))]
    joined = gpd.sjoin(points, areas[[area_id, "geometry"]], how="inner", predicate="within")
    counts = joined.groupby(area_id).size()
    output_field = str(arguments.get("count_field", "object_cnt"))
    areas[output_field] = areas[area_id].map(counts).fillna(0).astype(int)
    metrics: dict[str, Any] = {"detection_count": len(detections), "count_inside": int(len(joined)), "area_count": len(areas)}
    capacity_field = arguments.get("capacity_field")
    if capacity_field:
        if capacity_field not in areas.columns:
            raise ValueError(f"capacity field does not exist: {capacity_field}")
        utilization_field = str(arguments.get("utilization_field", "util_rate"))
        capacity = areas[capacity_field].astype(float)
        areas[utilization_field] = (areas[output_field] / capacity.where(capacity > 0)).clip(upper=1.0)
        total_capacity = float(capacity.sum())
        metrics.update(total_capacity=total_capacity, utilization_rate=float(len(joined) / total_capacity) if total_capacity else None)
    elif arguments.get("total_capacity") is not None:
        total_capacity = float(arguments["total_capacity"])
        metrics.update(total_capacity=total_capacity, utilization_rate=float(len(joined) / total_capacity) if total_capacity else None)
    output = _output_path(context, arguments, "count_by_area")
    _write_vector(areas, output)
    return ToolResult(artifacts=[_artifact(output, "分区计数结果")], metrics=metrics)


def raster_ndvi(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import numpy as np
        import rasterio
    except ImportError as exc:
        raise RuntimeError("NDVI 工具需要 numpy 和 rasterio") from exc
    source = Path(_uri(inputs["input"]))
    nir_band = int(arguments["nir_band"])
    red_band = int(arguments["red_band"])
    low = float(arguments.get("low_threshold", 0.2))
    high = float(arguments.get("high_threshold", 0.5))
    ndvi_path = _output_path(context, {**arguments, "format": ".tif"}, "ndvi", ".tif")
    class_path = ndvi_path.with_name(f"{ndvi_path.stem}_class.tif")
    counts = {"裸土或病害": 0, "长势一般": 0, "长势良好": 0}
    valid_count = 0
    with rasterio.open(source) as src:
        if max(nir_band, red_band) > src.count:
            raise ValueError(f"band index exceeds raster band count {src.count}")
        float_profile = src.profile.copy()
        float_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate")
        class_profile = src.profile.copy()
        class_profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        with rasterio.open(ndvi_path, "w", **float_profile) as ndvi_dst, rasterio.open(class_path, "w", **class_profile) as class_dst:
            for _, window in src.block_windows(nir_band):
                nir = src.read(nir_band, window=window, masked=True).astype("float32")
                red = src.read(red_band, window=window, masked=True).astype("float32")
                denominator = nir + red
                mask = np.ma.getmaskarray(nir) | np.ma.getmaskarray(red) | np.isclose(denominator.filled(0), 0)
                value = np.divide((nir - red).filled(0), denominator.filled(1), out=np.zeros(nir.shape, dtype="float32"), where=~mask)
                value = np.clip(value, -1, 1)
                classified = np.full(value.shape, 255, dtype="uint8")
                classified[(value < low) & ~mask] = 1
                classified[(value >= low) & (value <= high) & ~mask] = 2
                classified[(value > high) & ~mask] = 3
                out_ndvi = np.where(mask, -9999.0, value).astype("float32")
                ndvi_dst.write(out_ndvi, 1, window=window)
                class_dst.write(classified, 1, window=window)
                counts["裸土或病害"] += int(np.count_nonzero(classified == 1))
                counts["长势一般"] += int(np.count_nonzero(classified == 2))
                counts["长势良好"] += int(np.count_nonzero(classified == 3))
                valid_count += int(np.count_nonzero(classified != 255))
        pixel_area = abs(src.transform.a * src.transform.e)
        projected = bool(src.crs and src.crs.is_projected)
    metrics: dict[str, Any] = {"valid_pixel_count": valid_count, "class_pixel_count": counts, "thresholds": [low, high]}
    warnings: list[str] = []
    if projected:
        metrics["class_area_m2"] = {key: value * pixel_area for key, value in counts.items()}
    else:
        warnings.append("栅格不是投影坐标系，未把像元数换算为平方米")
    artifacts = [
        Artifact(id=ndvi_path.stem, uri=str(ndvi_path), kind=AssetKind.raster, media_type="image/tiff; application=geotiff", title="NDVI"),
        Artifact(id=class_path.stem, uri=str(class_path), kind=AssetKind.raster, media_type="image/tiff; application=geotiff", title="NDVI 长势分级"),
    ]
    return ToolResult(artifacts=artifacts, metrics=metrics, warnings=warnings)


def write_metrics_json(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    payload = inputs.get("metrics") or arguments.get("metrics") or {}
    output = _output_path(context, {**arguments, "format": ".json"}, "metrics", ".json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return ToolResult(artifacts=[Artifact(id=output.stem, uri=str(output), kind=AssetKind.table, media_type="application/json")])
