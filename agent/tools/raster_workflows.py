from __future__ import annotations

import json
import math
import shutil
import subprocess
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ..registry import NeedsInputError, ToolContext
from ..schemas import Artifact, AssetKind, ToolResult
from .gis import _area_values, _artifact, _output_path, _package_shapefile, _uri, _write_vector


RASTER_SUFFIXES = {".tif", ".tiff", ".img", ".vrt", ".jp2"}
POINTCLOUD_SUFFIXES = {".las", ".laz"}


def _raster_files(value: Any, recursive: bool = True) -> list[Path]:
    if isinstance(value, (list, tuple)):
        combined: list[Path] = []
        seen: set[str] = set()
        for item in value:
            for path in _raster_files(item, recursive=recursive):
                key = str(path.resolve())
                if key not in seen:
                    seen.add(key)
                    combined.append(path)
        return combined
    path = Path(_uri(value))
    if path.is_file() and path.suffix.lower() in RASTER_SUFFIXES:
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    iterator = path.rglob("*") if recursive else path.glob("*")
    return sorted(item for item in iterator if item.is_file() and item.suffix.lower() in RASTER_SUFFIXES)


def raster_stage_collection(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    """Build a model input directory, copying files only when links are unavailable."""
    value = inputs.get("rasters") if inputs.get("rasters") is not None else inputs.get("input")
    if value is None:
        raise NeedsInputError("影像汇集缺少栅格输入")
    rasters = _raster_files(value, recursive=bool(arguments.get("recursive", True)))
    if not rasters:
        raise NeedsInputError("影像汇集没有发现可处理的栅格")
    output_dir = Path(context.output_dir) / context.node_id / "rasters"
    output_dir.mkdir(parents=True, exist_ok=True)
    linked: list[str] = []
    materialization_counts = {"symlink": 0, "hardlink": 0, "copy": 0}

    def stage_file(source: Path, target: Path) -> None:
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            target.symlink_to(source.resolve())
            materialization_counts["symlink"] += 1
        except OSError:
            try:
                target.hardlink_to(source)
                materialization_counts["hardlink"] += 1
            except OSError:
                if not bool(arguments.get("copy_fallback", True)):
                    raise RuntimeError(
                        f"无法为模型创建轻量影像输入目录：{source}；"
                        "符号链接和硬链接均不可用，且 copy_fallback=false"
                    )
                try:
                    shutil.copy2(source, target)
                    materialization_counts["copy"] += 1
                except OSError as exc:
                    try:
                        if target.exists():
                            target.unlink()
                    except OSError:
                        pass
                    try:
                        usage = shutil.disk_usage(output_dir)
                        storage_detail = (
                            f"源文件大小={source.stat().st_size} bytes，"
                            f"输出文件系统剩余={usage.free} bytes"
                        )
                    except OSError:
                        storage_detail = "无法读取源文件大小或输出文件系统剩余空间"
                    raise RuntimeError(
                        f"无法为模型准备影像输入：{source}；"
                        f"符号链接、硬链接和文件复制均失败；底层错误={type(exc).__name__}: {exc}；"
                        f"{storage_detail}；请检查输入读取权限、输出写入权限、磁盘空间及平台配额"
                    ) from exc

    used_names: set[str] = set()
    for index, source in enumerate(rasters, start=1):
        name = source.name
        if name.lower() in used_names:
            name = f"{index}_{name}"
        used_names.add(name.lower())
        target = output_dir / name
        stage_file(source, target)
        linked.append(str(source))
        if bool(arguments.get("include_sidecars", True)):
            for suffix in (".aux.xml", ".ovr"):
                sidecar = Path(f"{source}{suffix}")
                if sidecar.is_file():
                    stage_file(sidecar, Path(f"{target}{suffix}"))

    warnings: list[str] = []
    if materialization_counts["copy"]:
        warnings.append(
            f"共享文件系统不支持符号链接/跨文件系统硬链接，已自动复制 "
            f"{materialization_counts['copy']} 个影像或附属文件到模型输入目录；"
            "任务可以继续，但会增加临时磁盘占用和准备时间"
        )

    return ToolResult(
        artifacts=[
            Artifact(
                id=f"{context.node_id}_raster_directory",
                uri=str(output_dir),
                kind=AssetKind.directory,
                title="模型批量影像输入目录",
            )
        ],
        metrics={
            "raster_count": len(rasters),
            "sources": linked,
            "staging_methods": materialization_counts,
        },
        warnings=warnings,
    )


def raster_overlap_area(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    """Calculate the exact intersection of two georeferenced raster footprints."""
    try:
        import geopandas as gpd
        import rasterio
        from rasterio.warp import transform_geom
        from shapely.geometry import Polygon, mapping, shape
    except ImportError as exc:
        raise RuntimeError("栅格覆盖范围相交分析需要 rasterio、shapely 和 geopandas") from exc

    value = inputs.get("rasters") if inputs.get("rasters") is not None else inputs.get("input")
    if value is None:
        raise NeedsInputError("栅格相交分析缺少输入目录或两个 TIF 文件")
    rasters = _raster_files(value, recursive=bool(arguments.get("recursive", True)))
    if len(rasters) != 2:
        raise NeedsInputError(
            f"栅格相交分析需要正好两个 TIF/栅格文件；当前在输入中发现 {len(rasters)} 个，请整理目录后重试"
        )

    footprints: list[Any] = []
    source_crs: list[str] = []
    for path in rasters:
        with rasterio.open(path) as source:
            if source.crs is None:
                raise NeedsInputError(f"影像缺少 CRS，无法判断空间相交关系：{path}")
            corners = [
                source.transform * (0, 0),
                source.transform * (source.width, 0),
                source.transform * (source.width, source.height),
                source.transform * (0, source.height),
            ]
            footprints.append(Polygon(corners))
            source_crs.append(str(source.crs))

    reference_crs = source_crs[0]
    if source_crs[1] != reference_crs:
        footprints[1] = shape(
            transform_geom(source_crs[1], reference_crs, mapping(footprints[1]), precision=-1)
        )
    overlap = footprints[0].intersection(footprints[1])
    measurements = gpd.GeoDataFrame(
        {"kind": ["raster_a", "raster_b", "overlap"]},
        geometry=[footprints[0], footprints[1], overlap],
        crs=reference_crs,
    )
    area_values, used_area_crs, area_warnings = _area_values(measurements, arguments.get("area_crs"))
    footprint_areas = [float(area_values.iloc[0]), float(area_values.iloc[1])]
    overlap_area = float(area_values.iloc[2])
    has_area_overlap = not overlap.is_empty and overlap_area > 0
    metrics: dict[str, Any] = {
        "raster_count": 2,
        "sources": [str(path) for path in rasters],
        "source_crs": source_crs,
        "reference_crs": reference_crs,
        "overlap": has_area_overlap,
        "overlap_area_m2": overlap_area,
        "area_crs": used_area_crs,
        "footprint_area_m2": footprint_areas,
        "overlap_ratio_of_raster_a": overlap_area / footprint_areas[0] if footprint_areas[0] else None,
        "overlap_ratio_of_raster_b": overlap_area / footprint_areas[1] if footprint_areas[1] else None,
    }
    warnings = [
        *area_warnings,
        "相交区按两景影像的地理覆盖外框计算，不按 NoData/透明像元进一步剔除",
    ]
    if not has_area_overlap:
        warnings.append("两景影像没有具有正面积的空间相交区")
        return ToolResult(metrics=metrics, warnings=warnings)

    result = gpd.GeoDataFrame(
        {
            "raster_a": [rasters[0].name],
            "raster_b": [rasters[1].name],
            "area_m2": [overlap_area],
        },
        geometry=[overlap],
        crs=reference_crs,
    )
    output = _output_path(context, arguments, "raster_overlap", ".gpkg")
    _write_vector(result, output)
    artifacts = [_artifact(output, "两景影像相交区")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    metrics["overlap_bounds"] = list(overlap.bounds)
    return ToolResult(artifacts=artifacts, metrics=metrics, warnings=warnings)


def _discover_roi(source: Any) -> Path:
    path = Path(_uri(source))
    if not path.is_dir():
        raise NeedsInputError("未提供 ROI 矢量；输入影像不是可自动搜索 ROI 的文件夹")
    candidates = sorted(path.rglob("*.shp")) + sorted(path.rglob("*.gpkg")) + sorted(path.rglob("*.geojson"))
    if not candidates:
        raise NeedsInputError("输入文件夹内没有找到 ROI Shapefile/GeoPackage/GeoJSON")
    if len(candidates) > 1:
        raise NeedsInputError("输入文件夹内发现多个 ROI 矢量，请通过 role=roi 明确指定其中一个")
    return candidates[0]


def raster_clip_to_roi(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import geopandas as gpd
        import rasterio
        from rasterio.mask import mask as raster_mask
        from shapely.geometry import box, mapping
    except ImportError as exc:
        raise RuntimeError("ROI 栅格裁剪需要 geopandas、rasterio 和 shapely") from exc

    source = inputs.get("source") or inputs.get("input")
    if source is None:
        raise NeedsInputError("ROI 裁剪缺少影像或影像文件夹")
    rasters = _raster_files(source, recursive=bool(arguments.get("recursive", True)))
    if not rasters:
        raise NeedsInputError("输入目录内没有发现支持的栅格影像")
    roi_value = inputs.get("roi")
    roi_path = Path(_uri(roi_value)) if roi_value is not None else _discover_roi(source)
    roi = gpd.read_file(roi_path)
    if roi.empty:
        raise NeedsInputError("ROI 矢量为空")
    if roi.crs is None:
        raise NeedsInputError("ROI 矢量缺少坐标系")

    output_dir = Path(context.output_dir) / context.node_id / "roi_clips"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[Artifact] = [
        Artifact(id=f"{context.node_id}_roi_clip_dir", uri=str(output_dir), kind=AssetKind.directory, title="ROI 影像裁剪目录")
    ]
    clipped: list[dict[str, Any]] = []
    skipped: list[str] = []
    for index, raster_path in enumerate(rasters, 1):
        with rasterio.open(raster_path) as src:
            if src.crs is None:
                skipped.append(f"{raster_path}: 缺少 CRS")
                continue
            local_roi = roi.to_crs(src.crs)
            union = local_roi.geometry.union_all() if hasattr(local_roi.geometry, "union_all") else local_roi.unary_union
            overlap = union.intersection(box(*src.bounds))
            if overlap.is_empty:
                skipped.append(f"{raster_path}: 与 ROI 不重叠")
                continue
            nodata = src.nodata if src.nodata is not None else 0
            data, transform = raster_mask(src, [mapping(overlap)], crop=True, nodata=nodata, filled=True)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                width=data.shape[2],
                height=data.shape[1],
                transform=transform,
                nodata=nodata,
                compress="deflate",
            )
            output = output_dir / f"{raster_path.stem}_roi.tif"
            with rasterio.open(output, "w", **profile) as dst:
                dst.write(data)
            artifacts.append(
                Artifact(
                    id=f"roi_{index}",
                    uri=str(output),
                    kind=AssetKind.raster,
                    media_type="image/tiff; application=geotiff",
                    title=f"ROI 裁剪影像：{raster_path.name}",
                )
            )
            clipped.append(
                {
                    "source": str(raster_path),
                    "output": str(output),
                    "width": data.shape[2],
                    "height": data.shape[1],
                    "crs": str(src.crs),
                }
            )
        if context.progress:
            context.progress(20 + int(index / len(rasters) * 25), "running", "正在按 ROI 裁剪影像", {"current": index, "total": len(rasters)})
    if not clipped:
        raise NeedsInputError("没有影像与 ROI 发生有效重叠；请检查坐标系和数据范围")
    index_path = output_dir / "roi_clip_manifest.json"
    index_path.write_text(json.dumps({"roi": str(roi_path), "items": clipped, "skipped": skipped}, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts.append(Artifact(id=f"{context.node_id}_roi_manifest", uri=str(index_path), kind=AssetKind.table, media_type="application/json", title="ROI 裁剪清单"))
    return ToolResult(
        artifacts=artifacts,
        metrics={"source_count": len(rasters), "clipped_count": len(clipped), "skipped_count": len(skipped)},
        warnings=skipped,
    )


def _asset_metadata(value: Any) -> dict[str, Any]:
    if hasattr(value, "metadata"):
        return dict(value.metadata)
    if isinstance(value, dict):
        return dict(value.get("metadata") or {})
    return {}


def _nested_find(payload: Any, key: str) -> Any:
    if isinstance(payload, dict):
        if key in payload:
            return payload[key]
        for value in payload.values():
            result = _nested_find(value, key)
            if result is not None:
                return result
    elif isinstance(payload, list):
        for value in payload:
            result = _nested_find(value, key)
            if result is not None:
                return result
    return None


def _pointcloud_info(value: Any) -> tuple[tuple[float, float, float, float], str]:
    metadata = _asset_metadata(value)
    bounds = metadata.get("bounds")
    crs = metadata.get("crs") or metadata.get("srs")
    if bounds and crs:
        if isinstance(bounds, dict):
            bounds = [bounds["minx"], bounds["miny"], bounds["maxx"], bounds["maxy"]]
        return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])), str(crs)
    if shutil.which("pdal") is None:
        raise NeedsInputError(
            "LAS/LAZ 重叠裁切需要 PDAL；当前镜像未发现 pdal。可在点云资产 metadata 中提供 bounds 和 crs，"
            "或把点云裁切注册为 docker_job 工具服务"
        )
    path = Path(_uri(value))
    completed = subprocess.run(["pdal", "info", "--summary", str(path)], capture_output=True, text=True, check=False, timeout=120)
    if completed.returncode != 0:
        raise NeedsInputError(f"PDAL 无法读取点云范围：{completed.stderr[-1000:]}")
    payload = json.loads(completed.stdout)
    summary = payload.get("summary", payload)
    bound_data = _nested_find(summary, "bounds")
    srs_data = _nested_find(summary, "srs")
    if not isinstance(bound_data, dict):
        raise NeedsInputError("PDAL 没有返回可识别的点云 bounds")
    if isinstance(srs_data, dict):
        crs = srs_data.get("wkt") or srs_data.get("compoundwkt") or srs_data.get("horizontal")
    else:
        crs = srs_data
    if not crs:
        raise NeedsInputError("点云缺少坐标系；请在资产 metadata.crs 中补充")
    return (
        float(bound_data["minx"]),
        float(bound_data["miny"]),
        float(bound_data["maxx"]),
        float(bound_data["maxy"]),
    ), str(crs)


def _write_reference_tile(src: Any, window: Any, output: Path) -> None:
    import rasterio

    data = src.read(window=window)
    profile = src.profile.copy()
    profile.update(driver="GTiff", width=int(window.width), height=int(window.height), transform=src.window_transform(window), compress="deflate")
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(data)


def _write_reprojected_tile(src: Any, ref: Any, window: Any, output: Path, resampling_name: str) -> None:
    import numpy as np
    import rasterio
    from rasterio.warp import Resampling, reproject

    resampling = getattr(Resampling, resampling_name, Resampling.bilinear)
    height, width = int(window.height), int(window.width)
    nodata = src.nodata if src.nodata is not None else 0
    destination = np.full((src.count, height, width), nodata, dtype=src.dtypes[0])
    transform = ref.window_transform(window)
    for band_index in range(1, src.count + 1):
        reproject(
            source=rasterio.band(src, band_index),
            destination=destination[band_index - 1],
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=ref.crs,
            dst_nodata=nodata,
            resampling=resampling,
        )
    profile = src.profile.copy()
    profile.update(driver="GTiff", width=width, height=height, transform=transform, crs=ref.crs, nodata=nodata, compress="deflate")
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(destination)


def _crop_pointcloud(
    source: Any,
    output: Path,
    bounds_in_reference: tuple[float, float, float, float],
    reference_crs: Any,
    pointcloud_crs: str,
) -> None:
    from rasterio.warp import transform_bounds

    if shutil.which("pdal") is None:
        raise NeedsInputError("点云实际切片需要 PDAL；请注册包含 PDAL 的 docker_job 裁切工具，智能体主镜像无需修改")
    bounds = transform_bounds(reference_crs, pointcloud_crs, *bounds_in_reference, densify_pts=21)
    pipeline = {
        "pipeline": [
            str(Path(_uri(source))),
            {"type": "filters.crop", "bounds": f"([{bounds[0]},{bounds[2]}],[{bounds[1]},{bounds[3]}])"},
            {"type": "writers.las", "filename": str(output)},
        ]
    }
    completed = subprocess.run(
        ["pdal", "pipeline", "--stdin"],
        input=json.dumps(pipeline),
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"PDAL 点云切片失败：{completed.stderr[-1000:]}")


def multimodal_overlap_tile(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    try:
        import geopandas as gpd
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import Window, from_bounds
        from shapely.geometry import box
    except ImportError as exc:
        raise RuntimeError("多源对应切片需要 rasterio、geopandas 和 shapely") from exc

    optical_value = inputs.get("optical")
    sar_value = inputs.get("sar")
    lidar_value = inputs.get("lidar")
    if optical_value is None or sar_value is None or lidar_value is None:
        raise NeedsInputError("多源对应切片必须同时提供 optical、sar、lidar 三类输入")
    optical_path = Path(_uri(optical_value))
    sar_path = Path(_uri(sar_value))
    lidar_path = Path(_uri(lidar_value))
    tile_size = int(arguments.get("tile_size", 1024))
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    full_tiles_only = bool(arguments.get("full_tiles_only", True))
    resampling = str(arguments.get("resampling", "bilinear"))

    output_root = Path(context.output_dir) / context.node_id / "multimodal_tiles"
    modality_dirs = {name: output_root / name for name in ("optical", "sar", "lidar")}
    for directory in modality_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        optical = stack.enter_context(rasterio.open(optical_path))
        sar = stack.enter_context(rasterio.open(sar_path))
        if optical.crs is None or sar.crs is None:
            raise NeedsInputError("光学或 SAR 影像缺少坐标系")
        lidar_is_raster = lidar_path.suffix.lower() in RASTER_SUFFIXES
        lidar_raster = stack.enter_context(rasterio.open(lidar_path)) if lidar_is_raster else None
        if lidar_raster is not None and lidar_raster.crs is None:
            raise NeedsInputError("LiDAR 栅格缺少坐标系")

        reference_crs = optical.crs
        bounds_list = [tuple(optical.bounds), transform_bounds(sar.crs, reference_crs, *sar.bounds, densify_pts=21)]
        lidar_pointcloud_crs: str | None = None
        if lidar_raster is not None:
            bounds_list.append(transform_bounds(lidar_raster.crs, reference_crs, *lidar_raster.bounds, densify_pts=21))
        else:
            lidar_bounds, lidar_crs = _pointcloud_info(lidar_value)
            lidar_pointcloud_crs = lidar_crs
            bounds_list.append(transform_bounds(lidar_crs, reference_crs, *lidar_bounds, densify_pts=21))
        common = (
            max(item[0] for item in bounds_list),
            max(item[1] for item in bounds_list),
            min(item[2] for item in bounds_list),
            min(item[3] for item in bounds_list),
        )
        if common[0] >= common[2] or common[1] >= common[3]:
            raise NeedsInputError("光学、SAR、LiDAR 三类数据没有共同空间重叠区")
        common_window = from_bounds(*common, transform=optical.transform)
        min_col = max(0, int(math.floor(common_window.col_off)))
        min_row = max(0, int(math.floor(common_window.row_off)))
        max_col = min(optical.width, int(math.ceil(common_window.col_off + common_window.width)))
        max_row = min(optical.height, int(math.ceil(common_window.row_off + common_window.height)))
        if full_tiles_only:
            start_col = int(math.ceil(min_col / tile_size) * tile_size)
            start_row = int(math.ceil(min_row / tile_size) * tile_size)
            stop_col = int(math.floor(max_col / tile_size) * tile_size)
            stop_row = int(math.floor(max_row / tile_size) * tile_size)
        else:
            start_col = int(math.floor(min_col / tile_size) * tile_size)
            start_row = int(math.floor(min_row / tile_size) * tile_size)
            stop_col = int(math.ceil(max_col / tile_size) * tile_size)
            stop_row = int(math.ceil(max_row / tile_size) * tile_size)
        windows: list[Window] = []
        for row in range(start_row, stop_row, tile_size):
            for col in range(start_col, stop_col, tile_size):
                if row < 0 or col < 0 or row + tile_size > optical.height or col + tile_size > optical.width:
                    continue
                windows.append(Window(col, row, tile_size, tile_size))
        if not windows:
            raise NeedsInputError(
                f"共同重叠区不足以产生完整的 {tile_size}×{tile_size} 切片；可设置 full_tiles_only=false 或减小 tile_size"
            )

        records: list[dict[str, Any]] = []
        index_geometries = []
        for index, window in enumerate(windows, 1):
            tile_id = f"tile_r{int(window.row_off):08d}_c{int(window.col_off):08d}"
            optical_output = modality_dirs["optical"] / f"{tile_id}.tif"
            sar_output = modality_dirs["sar"] / f"{tile_id}.tif"
            _write_reference_tile(optical, window, optical_output)
            _write_reprojected_tile(sar, optical, window, sar_output, resampling)
            tile_bounds = tuple(rasterio.windows.bounds(window, optical.transform))
            if lidar_raster is not None:
                lidar_output = modality_dirs["lidar"] / f"{tile_id}.tif"
                _write_reprojected_tile(lidar_raster, optical, window, lidar_output, resampling)
            else:
                pointcloud_suffix = str(arguments.get("pointcloud_format", "las")).lstrip(".")
                lidar_output = modality_dirs["lidar"] / f"{tile_id}.{pointcloud_suffix}"
                _crop_pointcloud(lidar_value, lidar_output, tile_bounds, reference_crs, str(lidar_pointcloud_crs))
            records.append(
                {
                    "tile_id": tile_id,
                    "row_off": int(window.row_off),
                    "col_off": int(window.col_off),
                    "width": tile_size,
                    "height": tile_size,
                    "bbox": list(tile_bounds),
                    "crs": str(reference_crs),
                    "optical": str(optical_output),
                    "sar": str(sar_output),
                    "lidar": str(lidar_output),
                }
            )
            index_geometries.append(box(*tile_bounds))
            if context.progress:
                context.progress(15 + int(index / len(windows) * 70), "running", "正在生成多源对应切片", {"current": index, "total": len(windows), "tileId": tile_id})

    manifest_path = output_root / "dataset_manifest.json"
    manifest = {
        "task_id": context.task.task_id,
        "tile_size": tile_size,
        "reference": "optical",
        "reference_crs": str(reference_crs),
        "common_overlap_bbox": list(common),
        "tile_count": len(records),
        "items": records,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    index_path = output_root / "tile_index.gpkg"
    gpd.GeoDataFrame(
        {"tile_id": [item["tile_id"] for item in records], "row_off": [item["row_off"] for item in records], "col_off": [item["col_off"] for item in records]},
        geometry=index_geometries,
        crs=reference_crs,
    ).to_file(index_path, driver="GPKG", layer="tiles")
    artifacts = [
        Artifact(id=f"{context.node_id}_manifest", uri=str(manifest_path), kind=AssetKind.table, media_type="application/json", title="多源切片入库清单"),
        Artifact(id=f"{context.node_id}_tile_index", uri=str(index_path), kind=AssetKind.vector, media_type="application/geopackage+sqlite3", title="切片空间索引"),
        Artifact(id=f"{context.node_id}_tiles", uri=str(output_root), kind=AssetKind.directory, title="多源对应切片目录"),
    ]
    return ToolResult(
        artifacts=artifacts,
        metrics={"tile_count": len(records), "tile_size": tile_size, "common_overlap_bbox": list(common), "reference_crs": str(reference_crs)},
    )


def catalog_ingest_manifest(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    manifest_value = inputs.get("manifest") or inputs.get("input")
    if manifest_value is None:
        raise NeedsInputError("系统入库缺少 dataset_manifest.json")
    manifest_path = Path(_uri(manifest_value))
    endpoint = arguments.get("endpoint") or context.settings.system_ingest_endpoint
    if not endpoint:
        raise NeedsInputError(
            f"切片已完成并生成 {manifest_path}，但未配置 SYSTEM_INGEST_ENDPOINT；补充系统入库接口后可使用相同 taskId 重试"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    headers = {"Content-Type": "application/json"}
    token = arguments.get("token") or context.settings.system_ingest_token
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(str(endpoint), data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST", headers=headers)
    with urllib.request.urlopen(request, timeout=int(arguments.get("timeout_seconds", 120))) as response:
        body = response.read().decode("utf-8")
        try:
            response_payload: Any = json.loads(body)
        except json.JSONDecodeError:
            response_payload = {"body": body}
        receipt = {"status_code": response.status, "endpoint": str(endpoint), "response": response_payload}
    output = Path(context.output_dir) / context.node_id / "ingest_receipt.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return ToolResult(
        artifacts=[Artifact(id=f"{context.node_id}_ingest_receipt", uri=str(output), kind=AssetKind.table, media_type="application/json", title="系统入库回执")],
        metrics={"ingested": True, "status_code": receipt["status_code"], "item_count": payload.get("tile_count")},
    )
