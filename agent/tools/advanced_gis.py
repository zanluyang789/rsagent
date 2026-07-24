from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ..registry import NeedsInputError, ToolContext
from ..schemas import Artifact, AssetKind, ToolResult
from .gis import _artifact, _output_path, _package_shapefile, _uri, _write_vector


def _imports() -> tuple[Any, Any, Any]:
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
    except ImportError as exc:
        raise RuntimeError("高级 GIS 工具需要 geopandas、numpy 和 rasterio") from exc
    return gpd, np, rasterio


def _metric_copy(gdf: Any, requested_crs: str | None = None) -> tuple[Any, Any, list[str]]:
    if gdf.crs is None:
        raise NeedsInputError("输入矢量缺少坐标系，无法进行米制中心线、宽度或高度分析")
    original_crs = gdf.crs
    warnings: list[str] = []
    if requested_crs:
        return gdf.to_crs(requested_crs), original_crs, warnings
    axis = getattr(gdf.crs, "axis_info", None) or []
    is_metric = bool(axis and str(axis[0].unit_name).lower() in {"metre", "meter", "metres", "meters"})
    if not gdf.crs.is_geographic and is_metric:
        return gdf.copy(), original_crs, warnings
    geographic = gdf if gdf.crs.is_geographic else gdf.to_crs(4326)
    target = geographic.estimate_utm_crs()
    if target is None:
        raise NeedsInputError("无法自动选择米制投影，请提供 working_crs")
    warnings.append(f"米制分析使用自动估算投影 {target}")
    return gdf.to_crs(target), original_crs, warnings


def _skeletonize(mask: Any) -> Any:
    import numpy as np

    image = np.pad(mask.astype(np.uint8), 1)

    def neighbours() -> tuple[Any, ...]:
        return (
            image[:-2, 1:-1],
            image[:-2, 2:],
            image[1:-1, 2:],
            image[2:, 2:],
            image[2:, 1:-1],
            image[2:, :-2],
            image[1:-1, :-2],
            image[:-2, :-2],
        )

    max_iterations = max(image.shape) * 2
    for _ in range(max_iterations):
        changed = False
        for first_step in (True, False):
            p = neighbours()
            count = sum(p)
            transitions = sum((p[index] == 0) & (p[(index + 1) % 8] == 1) for index in range(8))
            core = image[1:-1, 1:-1]
            common = (core == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            if first_step:
                remove = common & ((p[0] * p[2] * p[4]) == 0) & ((p[2] * p[4] * p[6]) == 0)
            else:
                remove = common & ((p[0] * p[2] * p[6]) == 0) & ((p[0] * p[4] * p[6]) == 0)
            if bool(remove.any()):
                core[remove] = 0
                changed = True
        if not changed:
            break
    return image[1:-1, 1:-1].astype(bool)


def _pixel_paths(skeleton: Any) -> list[list[tuple[int, int]]]:
    pixels = {tuple(int(value) for value in item) for item in zip(*skeleton.nonzero())}
    if not pixels:
        return []

    def adjacent(pixel: tuple[int, int]) -> list[tuple[int, int]]:
        row, col = pixel
        return sorted(
            candidate
            for candidate in (
                (row - 1, col - 1), (row - 1, col), (row - 1, col + 1),
                (row, col - 1), (row, col + 1),
                (row + 1, col - 1), (row + 1, col), (row + 1, col + 1),
            )
            if candidate in pixels
        )

    graph = {pixel: adjacent(pixel) for pixel in pixels}
    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def edge(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def trace(start: tuple[int, int], nxt: tuple[int, int]) -> list[tuple[int, int]]:
        path = [start, nxt]
        visited.add(edge(start, nxt))
        previous, current = start, nxt
        while len(graph[current]) == 2:
            candidates = [item for item in graph[current] if item != previous and edge(current, item) not in visited]
            if not candidates:
                break
            following = candidates[0]
            visited.add(edge(current, following))
            path.append(following)
            previous, current = current, following
        return path

    paths: list[list[tuple[int, int]]] = []
    for start in sorted(pixel for pixel, links in graph.items() if len(links) != 2):
        for nxt in graph[start]:
            if edge(start, nxt) not in visited:
                paths.append(trace(start, nxt))
    for start in sorted(pixels):
        for nxt in graph[start]:
            if edge(start, nxt) not in visited:
                paths.append(trace(start, nxt))
    return [path for path in paths if len(path) >= 2]


def _automatic_resolution(geometry: Any, arguments: dict[str, Any]) -> float:
    explicit = arguments.get("resolution") or arguments.get("cell_size")
    if explicit is not None:
        value = float(explicit)
        if value <= 0:
            raise ValueError("resolution must be positive")
        return value
    minx, miny, maxx, maxy = geometry.bounds
    longest = max(maxx - minx, maxy - miny, 1.0)
    average_width = max(2.0 * geometry.area / max(geometry.length, 1e-9), longest / 4096.0)
    desired = min(longest / 1024.0, average_width / 8.0)
    minimum_for_memory = math.sqrt(max((maxx - minx) * (maxy - miny), 1.0) / 4_000_000.0)
    return max(desired, minimum_for_memory, 0.05)


def _geometry_centerlines(geometry: Any, resolution: float, min_branch_length: float) -> list[Any]:
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin, xy
    from shapely.geometry import LineString

    if geometry is None or geometry.is_empty or geometry.area <= 0:
        return []
    minx, miny, maxx, maxy = geometry.bounds
    padding = resolution * 2
    width = max(3, int(math.ceil((maxx - minx + 2 * padding) / resolution)))
    height = max(3, int(math.ceil((maxy - miny + 2 * padding) / resolution)))
    transform = from_origin(minx - padding, maxy + padding, resolution, resolution)
    mask = rasterize([(geometry, 1)], out_shape=(height, width), transform=transform, fill=0, dtype="uint8")
    paths = _pixel_paths(_skeletonize(mask))
    lines: list[Any] = []
    for path in paths:
        coordinates = [xy(transform, row, col, offset="center") for row, col in path]
        line = LineString(coordinates).simplify(resolution * 0.6, preserve_topology=True)
        if line.length >= min_branch_length and not line.is_empty:
            lines.append(line.intersection(geometry))
    flattened: list[Any] = []
    for line in lines:
        if line.geom_type == "LineString":
            flattened.append(line)
        elif line.geom_type == "MultiLineString":
            flattened.extend(part for part in line.geoms if part.length >= min_branch_length)
    return flattened


def vector_centerline(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _ = _imports()
    source = inputs.get("input") or inputs.get("polygons")
    if source is None:
        raise NeedsInputError("中心线提取缺少道路或河道面矢量")
    polygons = gpd.read_file(_uri(source))
    if polygons.empty:
        raise NeedsInputError("中心线输入矢量为空")
    metric, original_crs, warnings = _metric_copy(polygons, arguments.get("working_crs"))
    id_field = arguments.get("id_field")
    mode = str(arguments.get("mode", "network")).lower()
    records: list[dict[str, Any]] = []
    resolutions: list[float] = []
    for position, (_, row) in enumerate(metric.iterrows()):
        geometry = row.geometry
        if geometry is None or geometry.is_empty or geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            warnings.append(f"第 {position + 1} 个要素不是有效面，已跳过")
            continue
        resolution = _automatic_resolution(geometry, arguments)
        resolutions.append(resolution)
        minimum = float(arguments.get("min_branch_length") or resolution * 3.0)
        lines = _geometry_centerlines(geometry, resolution, minimum)
        if mode == "longest" and lines:
            lines = [max(lines, key=lambda item: item.length)]
        source_id = str(row[id_field]) if id_field and id_field in row else str(position)
        for branch, line in enumerate(lines, 1):
            records.append({"source_id": source_id, "branch": branch, "res_m": resolution, "geometry": line})
    if not records:
        raise NeedsInputError("未能生成中心线；请检查输入是否为道路/河道面，或减小 resolution")
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=metric.crs).to_crs(original_crs)
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "centerline", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "道路/河道中心线")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings.append("中心线采用面栅格骨架化近似；正式测绘成果应结合人工检查，并按数据分辨率设置 resolution")
    return ToolResult(
        artifacts=artifacts,
        metrics={"source_count": len(polygons), "centerline_count": len(result), "mean_resolution_m": sum(resolutions) / len(resolutions)},
        warnings=list(dict.fromkeys(warnings)),
    )


def vector_boundary_lines(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _ = _imports()
    source = inputs.get("input") or inputs.get("polygons")
    if source is None:
        raise NeedsInputError("边界线提取缺少面矢量")
    polygons = gpd.read_file(_uri(source))
    if polygons.empty:
        raise NeedsInputError("边界线输入矢量为空")
    records: list[dict[str, Any]] = []
    id_field = arguments.get("id_field")
    for position, (_, row) in enumerate(polygons.iterrows()):
        boundary = row.geometry.boundary if row.geometry is not None else None
        if boundary is None or boundary.is_empty:
            continue
        source_id = str(row[id_field]) if id_field and id_field in row else str(position)
        parts = list(boundary.geoms) if boundary.geom_type == "MultiLineString" else [boundary]
        records.extend({"source_id": source_id, "part": index, "geometry": part} for index, part in enumerate(parts, 1))
    if not records:
        raise NeedsInputError("输入中没有可提取的面边界")
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=polygons.crs)
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "boundary", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "河道边界线")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(artifacts=artifacts, metrics={"source_count": len(polygons), "boundary_count": len(result)})


def vector_width_analysis(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, _, _ = _imports()
    from shapely.geometry import Point

    polygon_value = inputs.get("polygons") or inputs.get("input")
    centerline_value = inputs.get("centerline")
    if polygon_value is None or centerline_value is None:
        raise NeedsInputError("河道宽度分析需要河道面和中心线两个输入")
    polygons = gpd.read_file(_uri(polygon_value))
    centerlines = gpd.read_file(_uri(centerline_value))
    metric_polygons, original_crs, warnings = _metric_copy(polygons, arguments.get("working_crs"))
    if centerlines.crs is None:
        raise NeedsInputError("中心线缺少坐标系")
    metric_lines = centerlines.to_crs(metric_polygons.crs)
    id_field = arguments.get("id_field")
    polygon_map = {
        str(row[id_field]) if id_field and id_field in row else str(position): row.geometry
        for position, (_, row) in enumerate(metric_polygons.iterrows())
    }
    samples: list[dict[str, Any]] = []
    default_interval = float(arguments.get("sample_interval") or 0.0)
    trim_fraction = float(arguments.get("trim_fraction", 0.03))
    max_samples = int(arguments.get("max_samples_per_line", 1000))
    for _, row in metric_lines.iterrows():
        line = row.geometry
        if line is None or line.is_empty:
            continue
        source_id = str(row.get("source_id", ""))
        polygon = polygon_map.get(source_id)
        if polygon is None:
            midpoint = line.interpolate(0.5, normalized=True)
            candidates = [item for item in polygon_map.values() if item.intersects(midpoint)]
            polygon = candidates[0] if candidates else min(polygon_map.values(), key=lambda item: item.distance(midpoint))
        interval = default_interval or max(float(row.get("res_m", 1.0)) * 3.0, line.length / max_samples)
        start = min(line.length / 2.0, max(interval, line.length * trim_fraction))
        stop = max(start, min(line.length - interval, line.length * (1.0 - trim_fraction)))
        distances = [line.length / 2.0] if stop <= start else [start + index * interval for index in range(int((stop - start) / interval) + 1)]
        for along in distances:
            point = line.interpolate(min(along, line.length))
            width = 2.0 * point.distance(polygon.boundary)
            if width > 0:
                samples.append({"source_id": source_id, "width_m": float(width), "geometry": Point(point.x, point.y)})
    if not samples:
        raise NeedsInputError("没有生成有效河宽样点；请检查中心线与河道面是否重叠")
    points_metric = gpd.GeoDataFrame(samples, geometry="geometry", crs=metric_polygons.crs)
    minimum_index = points_metric["width_m"].idxmin()
    maximum_index = points_metric["width_m"].idxmax()
    points_metric["extreme"] = ""
    points_metric.loc[minimum_index, "extreme"] = "narrowest"
    points_metric.loc[maximum_index, "extreme"] = "widest"
    lonlat = points_metric.to_crs(4326)
    points_metric["longitude"] = lonlat.geometry.x
    points_metric["latitude"] = lonlat.geometry.y
    minimum = points_metric.loc[minimum_index]
    maximum = points_metric.loc[maximum_index]
    output_points = points_metric.to_crs(original_crs)
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "width_samples", ".shp")
    _write_vector(output_points, output)
    artifacts = [_artifact(output, "河道宽度样点及最宽最窄位置")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings.append("宽度按骨架中心点到河道边界的双倍最短距离近似，复杂分汊和急弯处建议人工复核")
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "sample_count": len(output_points),
            "minimum_width_m": float(minimum["width_m"]),
            "maximum_width_m": float(maximum["width_m"]),
            "minimum_location_lonlat": [float(minimum["longitude"]), float(minimum["latitude"])],
            "maximum_location_lonlat": [float(maximum["longitude"]), float(maximum["latitude"])],
        },
        warnings=list(dict.fromkeys(warnings)),
    )


def raster_extreme_points(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, rasterio = _imports()
    from rasterio.transform import xy
    from shapely.geometry import Point

    source = inputs.get("input") or inputs.get("raster")
    if source is None:
        raise NeedsInputError("最差水质点提取缺少水质栅格")
    direction = str(arguments.get("worse_direction") or arguments.get("direction") or "").lower()
    if direction not in {"high", "low"}:
        raise NeedsInputError("必须指定 worse_direction=high 或 low，明确水质指标是高值更差还是低值更差")
    count = int(arguments.get("count", arguments.get("worst_count", 5)))
    if count <= 0:
        raise ValueError("worst point count must be positive")
    band = int(arguments.get("band", 1))
    separation = float(arguments.get("min_separation_pixels", 10.0))
    candidates: list[tuple[float, int, int]] = []
    path = Path(_uri(source))
    with rasterio.open(path) as src:
        if src.crs is None:
            raise NeedsInputError("水质栅格缺少坐标系")
        if band < 1 or band > src.count:
            raise ValueError(f"band {band} is outside 1..{src.count}")
        per_block = max(20, count * 10)
        for _, window in src.block_windows(band):
            data = src.read(band, window=window, masked=True)
            valid = (~np.ma.getmaskarray(data)) & np.isfinite(data.data)
            rows, cols = np.nonzero(valid)
            if not len(rows):
                continue
            values = data.data[rows, cols].astype(float)
            take = min(per_block, len(values))
            indices = np.argpartition(values, len(values) - take)[-take:] if direction == "high" else np.argpartition(values, take - 1)[:take]
            candidates.extend(
                (float(values[index]), int(rows[index] + window.row_off), int(cols[index] + window.col_off))
                for index in indices
            )
        candidates.sort(key=lambda item: item[0], reverse=direction == "high")
        selected: list[tuple[float, int, int]] = []
        for candidate in candidates:
            if all(math.hypot(candidate[1] - item[1], candidate[2] - item[2]) >= separation for item in selected):
                selected.append(candidate)
                if len(selected) >= count:
                    break
        if not selected:
            raise NeedsInputError("水质栅格没有有效像元")
        records = []
        for rank, (value, row, col) in enumerate(selected, 1):
            x, y = xy(src.transform, row, col, offset="center")
            records.append({"rank": rank, "value": value, "row": row, "col": col, "geometry": Point(x, y)})
        points = gpd.GeoDataFrame(records, geometry="geometry", crs=src.crs)
    lonlat = points.to_crs(4326)
    points["longitude"] = lonlat.geometry.x
    points["latitude"] = lonlat.geometry.y
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "worst_water_quality_points", ".shp")
    _write_vector(points, output)
    artifacts = [_artifact(output, "水质最差位置点")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    warnings = [] if len(points) == count else [f"受最小间距约束，仅找到 {len(points)} 个独立最差点"]
    return ToolResult(
        artifacts=artifacts,
        metrics={"point_count": len(points), "worse_direction": direction, "worst_value": float(points.iloc[0]["value"])},
        warnings=warnings,
    )


def vector_surface_height_stats(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    gpd, np, rasterio = _imports()
    from rasterio.features import geometry_mask
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import box, mapping

    polygon_value = inputs.get("polygons") or inputs.get("input")
    surface_value = inputs.get("surface") or inputs.get("height_raster") or inputs.get("lidar")
    ground_value = inputs.get("ground") or inputs.get("dtm")
    if polygon_value is None or surface_value is None:
        raise NeedsInputError("高度统计需要目标面矢量和 LiDAR 高程/高度栅格")
    input_is_height = bool(arguments.get("input_is_height", False))
    if ground_value is None and not input_is_height:
        raise NeedsInputError("DSM 不能直接作为目标高度；请提供 DTM ground 输入，或明确输入是 nDSM/CHM 并设置 input_is_height=true")
    polygons = gpd.read_file(_uri(polygon_value))
    if polygons.empty:
        raise NeedsInputError("高度统计目标矢量为空")
    statistic = str(arguments.get("statistic", "mean")).lower()
    if statistic not in {"mean", "max", "min", "p95"}:
        raise ValueError("statistic must be mean|max|min|p95")
    default_field = {"mean": "avg_h_m", "max": "max_h_m", "min": "min_h_m", "p95": "p95_h_m"}[statistic]
    field = str(arguments.get("field", default_field))[:10]
    warnings: list[str] = []
    values: list[float] = []
    sample_counts: list[int] = []
    with ExitStack() as stack:
        surface_path = Path(_uri(surface_value))
        surface = stack.enter_context(rasterio.open(surface_path))
        if surface.crs is None:
            raise NeedsInputError("LiDAR 高度栅格缺少坐标系")
        metadata_scale = float(surface.scales[0]) if surface.scales and surface.scales[0] is not None else 1.0
        metadata_offset = float(surface.offsets[0]) if surface.offsets and surface.offsets[0] is not None else 0.0
        explicit_scale = arguments.get("height_scale")
        explicit_offset = arguments.get("height_offset")
        height_scale = float(explicit_scale) if explicit_scale is not None else metadata_scale
        height_offset = float(explicit_offset) if explicit_offset is not None else metadata_offset
        height_unit = str(arguments.get("height_unit") or (surface.units[0] if surface.units else "") or "").strip()
        scale_source = "explicit_parameter" if explicit_scale is not None else (
            "raster_metadata" if metadata_scale != 1.0 or metadata_offset != 0.0 else "identity"
        )
        band_tags = surface.tags(1)

        def tag_float(name: str) -> float | None:
            try:
                return float(band_tags[name]) if band_tags.get(name) is not None else None
            except (TypeError, ValueError):
                return None

        raw_min = tag_float("STATISTICS_MINIMUM")
        raw_max = tag_float("STATISTICS_MAXIMUM")
        if raw_min is None or raw_max is None:
            preview_height = min(surface.height, 512)
            preview_width = min(surface.width, 512)
            preview = surface.read(1, out_shape=(preview_height, preview_width), masked=True)
            preview_values = preview.compressed()
            if preview_values.size:
                raw_min = float(preview_values.min())
                raw_max = float(preview_values.max())

        filename_hint = surface_path.stem.lower().replace("-", "").replace("_", "")
        is_uint8 = str(surface.dtypes[0]).lower() in {"uint8", "ubyte"}
        uncalibrated = (
            explicit_scale is None
            and explicit_offset is None
            and metadata_scale == 1.0
            and metadata_offset == 0.0
            and not height_unit
        )
        auto_decimeter = (
            bool(arguments.get("auto_height_scale", True))
            and input_is_height
            and is_uint8
            and uncalibrated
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
            range_text = (
                f"{raw_min:g}–{raw_max:g}" if raw_min is not None and raw_max is not None else "0–255"
            )
            conversion_basis = (
                f"{surface_path.name} 为 nDSM/CHM，数据类型 uint8、原始值范围 {range_text}，"
                "且未声明 Scale/Offset/Unit；直接按米会产生明显异常的目标高度，"
                "因此按常见分米编码自动换算：高度(m)=DN×0.1，例如 220→22.0m"
            )
            warnings.append(f"自动高度单位换算：{conversion_basis}")
        elif explicit_scale is not None or explicit_offset is not None:
            conversion_basis = (
                f"按任务参数换算：高度(m)=DN×{height_scale:g}{height_offset:+g}"
            )
            warnings.append(conversion_basis)
        elif metadata_scale != 1.0 or metadata_offset != 0.0:
            conversion_basis = (
                f"按栅格元数据换算：高度=DN×{height_scale:g}{height_offset:+g}"
                + (f" {height_unit}" if height_unit else "")
            )
            warnings.append(conversion_basis)

        local = polygons.to_crs(surface.crs)
        ground = None
        ground_scale = 1.0
        ground_offset = 0.0
        if ground_value is not None:
            ground_source = stack.enter_context(rasterio.open(Path(_uri(ground_value))))
            if ground_source.crs is None:
                raise NeedsInputError("DTM 栅格缺少坐标系")
            metadata_ground_scale = (
                float(ground_source.scales[0])
                if ground_source.scales and ground_source.scales[0] is not None
                else 1.0
            )
            metadata_ground_offset = (
                float(ground_source.offsets[0])
                if ground_source.offsets and ground_source.offsets[0] is not None
                else 0.0
            )
            ground_scale = float(
                arguments["ground_scale"]
                if arguments.get("ground_scale") is not None
                else metadata_ground_scale
            )
            ground_offset = float(
                arguments["ground_offset"]
                if arguments.get("ground_offset") is not None
                else metadata_ground_offset
            )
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
        full_window = Window(0, 0, surface.width, surface.height)
        raster_extent = box(*surface.bounds)
        all_touched = bool(arguments.get("all_touched", True))
        for position, geometry in enumerate(local.geometry):
            if geometry is None or geometry.is_empty:
                values.append(float("nan"))
                sample_counts.append(0)
                warnings.append(f"第 {position + 1} 个图斑几何为空，未计算高度")
                continue
            sampling_geometry = geometry.intersection(raster_extent)
            if sampling_geometry.is_empty or sampling_geometry.area <= 0:
                values.append(float("nan"))
                sample_counts.append(0)
                warnings.append(f"第 {position + 1} 个图斑超出高度栅格范围")
                continue
            try:
                raw_window = from_bounds(*sampling_geometry.bounds, transform=surface.transform)
                column_start = math.floor(raw_window.col_off)
                row_start = math.floor(raw_window.row_off)
                column_stop = math.ceil(raw_window.col_off + raw_window.width)
                row_stop = math.ceil(raw_window.row_off + raw_window.height)
                window = Window(
                    column_start,
                    row_start,
                    max(column_stop - column_start, 1),
                    max(row_stop - row_start, 1),
                ).intersection(full_window)
            except Exception:
                values.append(float("nan"))
                sample_counts.append(0)
                warnings.append(f"第 {position + 1} 个图斑超出高度栅格范围")
                continue
            surface_data = surface.read(1, window=window, masked=True).astype("float64")
            inside = geometry_mask(
                [mapping(sampling_geometry)],
                out_shape=surface_data.shape,
                transform=surface.window_transform(window),
                invert=True,
                all_touched=all_touched,
            )
            valid = inside & (~np.ma.getmaskarray(surface_data)) & np.isfinite(surface_data.data)
            height = surface_data.data * height_scale + height_offset
            if ground is not None:
                ground_data = ground.read(1, window=window, masked=True).astype("float64")
                valid &= (~np.ma.getmaskarray(ground_data)) & np.isfinite(ground_data.data)
                height -= ground_data.data * ground_scale + ground_offset
            valid &= height >= float(arguments.get("minimum_height", 0.0))
            selected = height[valid]
            sample_counts.append(int(selected.size))
            if not selected.size:
                values.append(float("nan"))
                warnings.append(f"第 {position + 1} 个图斑内没有有效高度像元")
            elif statistic == "mean":
                values.append(float(selected.mean()))
            elif statistic == "max":
                values.append(float(selected.max()))
            elif statistic == "min":
                values.append(float(selected.min()))
            else:
                values.append(float(np.percentile(selected, 95)))
    result = polygons.copy()
    result[field] = values
    result["sample_n"] = sample_counts
    valid_values = [value for value in values if math.isfinite(value)]
    if not valid_values:
        raise NeedsInputError("所有目标图斑均未获得有效高度；请检查 CRS、范围及 DSM/DTM 或 nDSM 数据")
    output = _output_path(context, {**arguments, "format": arguments.get("format", "shp")}, "height_stats", ".shp")
    _write_vector(result, output)
    artifacts = [_artifact(output, "目标矢量高度统计")]
    packaged = _package_shapefile(output)
    if packaged:
        artifacts.append(packaged)
    return ToolResult(
        artifacts=artifacts,
        metrics={
            "feature_count": len(result),
            "valid_feature_count": len(valid_values),
            "statistic": statistic,
            "field": field,
            "overall_mean_m": float(sum(valid_values) / len(valid_values)),
            "overall_max_m": float(max(valid_values)),
            "height_scale": height_scale,
            "height_offset": height_offset,
            "height_unit": height_unit or "m_assumed",
            "height_scale_source": scale_source,
            "raw_min": raw_min,
            "raw_max": raw_max,
            "conversion_basis": conversion_basis,
            "all_touched": all_touched,
        },
        warnings=warnings,
    )
