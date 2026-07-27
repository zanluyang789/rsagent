from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from .config import Settings
from .models import ModelRegistry
from .registry import ToolRegistry
from .schemas import Asset, TaskRequest, WorkflowNode, WorkflowPlan


class PlanningError(RuntimeError):
    pass


class Planner:
    def __init__(self, settings: Settings, tools: ToolRegistry, models: ModelRegistry) -> None:
        self.settings = settings
        self.tools = tools
        self.models = models

    def plan(self, task: TaskRequest) -> WorkflowPlan:
        self._enrich_directory_assets(task)
        self._enrich_asset_metadata(task)
        if task.workflow:
            plan = WorkflowPlan.model_validate(task.workflow)
            return self._finalize(task, plan)
        if self.settings.deepseek_api_key:
            try:
                plan = self._plan_with_deepseek(task)
                return self._finalize(task, plan)
            except Exception as exc:
                fallback = self._plan_with_rules(task)
                fallback.assumptions.append(f"DeepSeek 规划失败，已使用规则规划器：{exc}")
                return self._finalize(task, fallback)
        return self._finalize(task, self._plan_with_rules(task))

    def _plan_with_deepseek(self, task: TaskRequest) -> WorkflowPlan:
        catalog = [
            {
                "id": item["id"],
                "description": item["description"],
                "parameters": item["parameters"],
                "requirements": item["requirements"],
            }
            for item in self.tools.catalog()
        ]
        system = """你是遥感与 GIS 工作流规划器。把用户请求拆成有依赖关系的 DAG，只能使用给定工具。
输出严格 JSON，不要 Markdown。引用上传数据使用 asset:<资产id>，引用节点首个成果使用 node:<节点id>，引用节点指标使用 node:<节点id>#metrics。
不得虚构数据、波段、投影、模型、阈值或统计结果；缺少科学有效性条件时写入 missing_requirements。
missing_requirements 只填写无法从已上传数据或工具运行中确定、且会阻止正确执行的外部数据/业务参数。输入资产已有 crs 时不得再次要求用户确认 CRS；不得自行猜测 working_crs，未由用户指定时省略该参数，让 GIS 工具自动选择局部米制投影。
参数协商遵循“能默认则默认、能自适应则自适应、无法科学推定才询问”：已写入节点且数值有效的行业通用/探索性默认值不得同时放入 missing_requirements，应写入 assumptions 并继续执行。郁闭度默认冠层最低高度2m、分级阈值0.4/0.7；耕地坡度默认15°/25°；乔灌草高度分层默认0.5m/3m；作物长势缺少物候阈值时按本批平均株高33%/67%分位数相对分级。洪水设计水位、土方基准面、船只固定尺寸口径等无法从数据可靠推定的关键业务参数仍需写入 missing_requirements。
耕地 NDVI 任务应先提取耕地，再使用 cropland_ndvi_classify 将连续值 NDVI 限制到耕地范围并按0.2/0.5分级、统计面积和输出矢量。已有 NDVI 栅格直接使用；否则先用 raster_ndvi 从多光谱影像计算。红光/近红外波段可由工具读取元数据自动识别，只有数据本身无法识别时才向用户询问。地形坡度优先使用 DEM/DTM；只有 DSM 时可设置 surface_fallback=true，经约10m地表平滑后输出明确标记的探索性估算。nDSM/CHM 是相对高度，不得用于恢复地形坡度。
只有用户明确要求矢量优化、轮廓优化、道格拉斯-普克或加强平滑时，才可使用 vector_optimization/building_vector_optimization；不得仅因该能力已注册就自行增加优化节点。明确要求时应使用 model_inference 调用外部工具箱，不使用内置 vector_smooth 代替。
建筑物按面积分为大中小时，用户未给 small_max 和 medium_max 可使用 vector_size_classify 的 quantile 模式，按本批建筑面积 33%/67% 分位数自动确定阈值，不要因此写入 missing_requirements。船只等固定行业口径仍需用户提供阈值。
多个意图要按数据依赖串联，可独立的意图并行。最终报告由系统自动生成，不添加报告节点。
如果现有原子工具无法完成某个确定性处理步骤，不得伪造工具名；将需求写入 tool_requests，节点中暂不引用它。tool_requests 只用于缺失的处理算法，不用于替代缺失的解译模型、输入数据或业务参数。工具 id 必须以 generated. 开头。
JSON 结构：{"name":"...","summary":"...","intents":[],"nodes":[{"id":"n1","tool":"...","depends_on":[],"inputs":{"input":"asset:x"},"arguments":{},"title":"..."}],"missing_requirements":[],"assumptions":[],"tool_requests":[{"id":"generated.xxx","title":"...","description":"...","reason":"现有工具为何不足","input_kinds":["vector"],"output_kinds":["vector"],"parameters":{},"requirements":[],"acceptance_tests":["..."]}]}"""
        user = json.dumps(
            {
                "prompt": task.prompt,
                "assets": [asset.model_dump(mode="json") for asset in task.inputs],
                "parameters": task.parameters,
                "available_tools": catalog,
                "available_model_capabilities": self.models.capabilities(),
                "available_models": self.models.planning_catalog(),
            },
            ensure_ascii=False,
        )
        payload = json.dumps(
            {
                "model": self.settings.deepseek_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.settings.deepseek_base_url}/chat/completions",
            data=payload,
            method="POST",
            headers={"Authorization": f"Bearer {self.settings.deepseek_api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.settings.planner_timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        return WorkflowPlan.model_validate_json(content)

    def _plan_with_rules(self, task: TaskRequest) -> WorkflowPlan:
        prompt = task.prompt.lower()
        assets = {asset.id: asset for asset in task.inputs}
        vector_ids = [asset.id for asset in task.inputs if asset.kind.value == "vector"]
        raster_ids = [asset.id for asset in task.inputs if asset.kind.value == "raster"]
        pointcloud_ids = [asset.id for asset in task.inputs if asset.kind.value == "pointcloud"]
        directory_ids = [asset.id for asset in task.inputs if asset.kind.value == "directory"]
        nodes: list[WorkflowNode] = []
        intents: list[str] = []
        missing: list[str] = []
        assumptions: list[str] = []
        model_capabilities = set(self.models.capabilities())
        vector_optimization_requested = self._vector_optimization_requested(prompt)

        def add(tool: str, inputs: dict[str, Any], arguments: dict[str, Any] | None = None, title: str | None = None) -> str:
            node_id = f"n{len(nodes) + 1}"
            dependencies = sorted(
                {
                    value.split(":", 1)[1].partition("#")[0]
                    for value in self._walk_values(inputs)
                    if isinstance(value, str) and value.startswith("node:")
                }
            )
            nodes.append(
                WorkflowNode(
                    id=node_id,
                    tool=tool,
                    depends_on=dependencies,
                    inputs=inputs,
                    arguments=arguments or {},
                    title=title,
                )
            )
            return node_id

        if self._raster_overlap_requested(prompt):
            overlap_input: Any = None
            if len(directory_ids) == 1:
                overlap_input = f"asset:{directory_ids[0]}"
            elif len(raster_ids) == 2:
                overlap_input = [f"asset:{item}" for item in raster_ids]
            if overlap_input is not None:
                overlap_arguments: dict[str, Any] = {
                    "recursive": True,
                    "format": "shp" if "shp" in prompt else str(task.parameters.get("format", "gpkg")),
                }
                if task.parameters.get("area_crs"):
                    overlap_arguments["area_crs"] = task.parameters["area_crs"]
                add(
                    "raster_overlap_area",
                    {"input": overlap_input},
                    overlap_arguments,
                    "计算两景影像覆盖范围相交面积",
                )
                intents.extend(["raster_overlap", "overlap_area"])
                assumptions.append("相交区按两景影像的地理覆盖外框计算；目录中的两个 TIF 由工具自动发现")
            else:
                missing.append("两景栅格相交分析需要一个内含正好两个 TIF 的目录，或两个独立栅格输入")

        # 固定 GIS 后处理按“合并→修复→平滑→套合→面积筛选→面积字段→重投影”串联。
        primary_vector = self._primary_vector(task)
        current_vector = f"asset:{primary_vector}" if primary_vector else None
        if "合并" in prompt:
            intents.append("vector_merge")
            if len(vector_ids) >= 2:
                node_id = add("vector_merge", {"inputs": [f"asset:{item}" for item in vector_ids]}, task.parameters, "合并矢量")
                current_vector = f"node:{node_id}"
            else:
                missing.append("矢量合并至少需要两个矢量输入")
        if "拓扑" in prompt or "修复" in prompt:
            intents.append("topology_repair")
            if current_vector:
                node_id = add("vector_repair", {"input": current_vector}, task.parameters, "检查并修复几何")
                current_vector = f"node:{node_id}"
            else:
                missing.append("拓扑检查需要矢量输入")
        if vector_optimization_requested and current_vector:
            intents.append("vector_optimization")
            if "vector_optimization" in model_capabilities:
                node_id = add(
                    "model_inference",
                    {"input": current_vector},
                    {"capability": "vector_optimization", **task.parameters},
                    "调用道格拉斯-普克矢量优化工具箱",
                )
                current_vector = f"node:{node_id}"
                intents.append("vector_optimization_toolbox")
                assumptions.append("矢量优化使用工具箱默认参数：容差10米、填洞、过滤100平方米以下图斑")
            else:
                node_id = add("vector_smooth", {"input": current_vector}, task.parameters, "矢量平滑")
                current_vector = f"node:{node_id}"
                assumptions.append("未注册外部矢量优化工具箱，已使用内置矢量平滑")
        elif vector_optimization_requested and not (raster_ids or directory_ids):
            intents.append("vector_optimization")
            if not current_vector:
                missing.append("矢量优化需要上传一个 Shapefile、GeoPackage 或 GeoJSON 矢量文件")
        if "缓冲区" in prompt and any(word in prompt for word in ("去除", "套", "范围内", "以外")):
            intents.append("vector_overlay")
            mask_id = self._mask_vector(task, primary_vector)
            if current_vector and mask_id:
                mode = str(task.parameters.get("clip_mode", "select_intersects"))
                node_id = add("vector_clip", {"input": current_vector, "mask": f"asset:{mask_id}"}, {"mode": mode}, "缓冲区套合")
                current_vector = f"node:{node_id}"
            else:
                missing.append("缓冲区套合需要目标矢量和缓冲区矢量两个输入")
        if ("400" in prompt and ("去除" in prompt or "以下" in prompt)) or "最小面积" in prompt:
            intents.append("area_filter")
            if current_vector:
                minimum = float(task.parameters.get("min_area", 400))
                args = {"min_area": minimum}
                if task.parameters.get("area_crs"):
                    args["area_crs"] = task.parameters["area_crs"]
                node_id = add("vector_filter_area", {"input": current_vector}, args, "按面积筛选")
                current_vector = f"node:{node_id}"
            else:
                missing.append("面积筛选需要矢量输入")
        if "面积字段" in prompt or ("面积" in prompt and "字段" in prompt):
            intents.append("add_area")
            if current_vector:
                node_id = add("vector_add_area", {"input": current_vector}, task.parameters, "计算面积字段")
                current_vector = f"node:{node_id}"
            else:
                missing.append("面积字段计算需要矢量输入")
        wants_total_area = "总面积" in prompt or (
            "面积" in prompt and any(word in prompt for word in ("统计", "汇总", "合计", "计算"))
        )
        if wants_total_area:
            intents.append("vector_area_statistics")
            if current_vector:
                add("vector_stats", {"input": current_vector}, task.parameters, "统计矢量总面积")
            elif any(word in prompt for word in ("shp", "shapefile", "矢量", "图层", "图斑")):
                missing.append("总面积统计需要上传一个 Shapefile、GeoPackage 或 GeoJSON 矢量文件")
        if "cgcs2000" in prompt or "坐标系" in prompt or "重投影" in prompt:
            intents.append("reproject")
            target = task.parameters.get("target_crs")
            if not target:
                missing.append("CGCS2000 3 度带必须提供目标 EPSG/WKT 或中央经线，不能仅凭名称确定分带")
            elif current_vector:
                node_id = add("vector_reproject", {"input": current_vector}, {"target_crs": target}, "坐标转换")
                current_vector = f"node:{node_id}"

        # 已有面状道路成果直接提取中心线，不需要再次调用道路解译模型。
        if "道路" in prompt and "中心线" in prompt and current_vector:
            add(
                "vector_centerline",
                {"input": current_vector},
                {
                    "resolution": task.parameters.get("centerline_resolution"),
                    "min_branch_length": task.parameters.get("min_branch_length"),
                    "mode": task.parameters.get("centerline_mode", "network"),
                    "working_crs": task.parameters.get("working_crs"),
                    "format": "shp",
                },
                "道路面提取中心线",
            )
            intents.append("road_centerline")

        # 文件夹影像 + ROI 的建筑提取：先批量裁剪，节点首成果是供模型读取的输出目录。
        prepared_building_input: str | None = None
        wants_building_extraction = "建筑" in prompt and any(word in prompt for word in ("提取", "预测", "识别"))
        if wants_building_extraction and "roi" in prompt:
            source_id = directory_ids[0] if directory_ids else (raster_ids[0] if raster_ids else None)
            roi_id = self._aoi_vector(task)
            if source_id:
                clip_inputs: dict[str, Any] = {"source": f"asset:{source_id}"}
                if roi_id:
                    clip_inputs["roi"] = f"asset:{roi_id}"
                clip_node = add("raster_clip_to_roi", clip_inputs, task.parameters, "批量裁剪 ROI 内影像")
                prepared_building_input = f"node:{clip_node}"
                intents.append("roi_raster_clip")
            else:
                missing.append("ROI 建筑提取需要影像文件或影像文件夹")

        # 光学/SAR/LiDAR 共同重叠区的严格对应切片。
        wants_multimodal_tiles = any(word in prompt for word in ("裁图", "切片", "裁剪")) and "sar" in prompt and "lidar" in prompt and "光学" in prompt
        if wants_multimodal_tiles:
            optical_id = self._asset_by_role(task, ("optical", "光学", "航空"), {"raster"})
            sar_id = self._asset_by_role(task, ("sar", "雷达"), {"raster"})
            lidar_id = self._asset_by_role(task, ("lidar", "激光", "点云", "dsm", "dem"), {"raster", "pointcloud"})
            missing_modalities = [name for name, value in (("optical", optical_id), ("sar", sar_id), ("lidar", lidar_id)) if value is None]
            if missing_modalities:
                missing.append(f"多源对应切片缺少输入角色：{missing_modalities}；请在资产 role/id 中标明 optical、sar、lidar")
            else:
                tile_args = {
                    "tile_size": int(task.parameters.get("tile_size", 1024)),
                    "full_tiles_only": bool(task.parameters.get("full_tiles_only", True)),
                    "resampling": task.parameters.get("resampling", "bilinear"),
                    "pointcloud_format": task.parameters.get("pointcloud_format", "las"),
                }
                tile_inputs = {"optical": f"asset:{optical_id}", "sar": f"asset:{sar_id}", "lidar": f"asset:{lidar_id}"}
                lidar_is_pointcloud = assets[lidar_id].kind.value == "pointcloud"
                if lidar_is_pointcloud and "multimodal_overlap_tiling" in set(self.models.capabilities()):
                    tile_node = add(
                        "model_inference",
                        tile_inputs,
                        {"capability": "multimodal_overlap_tiling", **tile_args},
                        "调用 PDAL 多源共同重叠区切片容器",
                    )
                    assumptions.append("LAS/LAZ 由已注册的 multimodal_overlap_tiling docker_job 处理，Agent 主镜像无需 PDAL")
                else:
                    tile_node = add(
                        "multimodal_overlap_tile",
                        tile_inputs,
                        tile_args,
                        "光学/SAR/LiDAR 共同重叠区对应切片",
                    )
                intents.append("multimodal_overlap_tiling")
                if "入库" in prompt:
                    add(
                        "catalog_ingest_manifest",
                        {"manifest": f"node:{tile_node}#artifact:0"},
                        {key: value for key, value in task.parameters.items() if key in {"endpoint", "token", "timeout_seconds"}},
                        "切片成果入库",
                    )
                    intents.append("catalog_ingest")

        if "ndvi" in prompt:
            intents.append("ndvi_growth")
            if raster_ids:
                asset = assets[raster_ids[0]]
                nir = task.parameters.get("nir_band") or asset.bands.get("nir")
                red = task.parameters.get("red_band") or asset.bands.get("red")
                if nir and red:
                    args = {
                        "nir_band": nir,
                        "red_band": red,
                        "low_threshold": task.parameters.get("low_threshold", 0.2),
                        "high_threshold": task.parameters.get("high_threshold", 0.5),
                    }
                    add("raster_ndvi", {"input": f"asset:{raster_ids[0]}"}, args, "NDVI 长势分级")
                else:
                    missing.append("NDVI 需要明确近红外和红光波段编号")
            else:
                missing.append("NDVI 需要多光谱栅格输入")

        capability_nodes: dict[str, str] = {}
        for capability in self._capabilities_from_prompt(prompt):
            intents.append(capability)
            if capability == "building_instance_segmentation" and prepared_building_input:
                compatible_refs = [prepared_building_input]
            elif capability in {
                "building_instance_segmentation",
                "road_segmentation",
                "water_body_segmentation",
                "forest_segmentation",
                "cultivated_land_segmentation",
                "greenhouse_segmentation",
                "color_steel_building_segmentation",
            }:
                preferred = self._segmentation_asset(task, capability)
                compatible_refs = [f"asset:{preferred}"] if preferred else []
            elif capability in {"lai_inversion", "biomass_estimation"}:
                compatible_refs = [f"asset:{item}" for item in [*raster_ids, *pointcloud_ids]]
            elif capability == "roof_plane_extraction":
                compatible_refs = [f"asset:{item}" for item in [*raster_ids, *pointcloud_ids]]
            elif capability.startswith("lidar_"):
                compatible_refs = [f"asset:{item}" for item in pointcloud_ids]
            else:
                compatible_refs = [f"asset:{item}" for item in raster_ids]
            if compatible_refs:
                model_inputs: dict[str, Any] = {"input": compatible_refs[0]}
                if len(compatible_refs) > 1:
                    model_inputs["inputs"] = compatible_refs
                if capability in {"lai_inversion", "biomass_estimation"}:
                    optical_id = self._asset_by_role(task, ("optical", "光学", "multispectral", "多光谱"), {"raster"})
                    lidar_id = self._asset_by_role(task, ("lidar", "点云", "激光", "chm", "ndsm"), {"raster", "pointcloud"})
                    if optical_id:
                        model_inputs["optical"] = f"asset:{optical_id}"
                    if lidar_id:
                        model_inputs["lidar"] = f"asset:{lidar_id}"
                    forest_mask = capability_nodes.get("forest_segmentation")
                    if forest_mask:
                        model_inputs["forest"] = f"node:{forest_mask}"
                node_id = add(
                    "model_inference",
                    model_inputs,
                    {"capability": capability, **task.parameters},
                    f"模型推理：{capability}",
                )
                capability_nodes[capability] = node_id
            else:
                missing.append(f"{capability} 缺少适用的输入数据")

        wants_count = any(word in prompt for word in ("数量", "总数", "统计"))
        detection_caps = {
            "wind_turbine_detection",
            "utility_tower_detection",
            "urban_object_detection",
            "building_instance_segmentation",
            "road_segmentation",
            "vehicle_detection",
            "ship_detection",
            "ship_detection_fusion",
            "greenhouse_segmentation",
            "color_steel_building_segmentation",
        }
        if wants_count:
            for capability, node_id in capability_nodes.items():
                if capability in detection_caps:
                    add("summarize_inference", {"input": f"node:{node_id}"}, task.parameters, f"统计：{capability}")

        building_node = capability_nodes.get("building_instance_segmentation")
        if building_node:
            building_result = f"node:{building_node}"
            wants_building_size = any(word in prompt for word in ("大、中、小", "大中小", "三个尺寸", "尺寸分级"))
            if wants_building_size:
                thresholds = task.parameters.get("building_size_thresholds") or task.parameters.get("size_thresholds") or []
                small_max = task.parameters.get("building_small_max_area", task.parameters.get("small_max", thresholds[0] if len(thresholds) > 0 else None))
                medium_max = task.parameters.get("building_medium_max_area", task.parameters.get("medium_max", thresholds[1] if len(thresholds) > 1 else None))
                if (small_max is None) != (medium_max is None):
                    missing.append(
                        "建筑物固定阈值分类必须同时提供 building_small_max_area 和 building_medium_max_area（平方米）"
                    )
                else:
                    classify_arguments: dict[str, Any] = {
                        "measure": "area",
                        "field": "size_cls",
                        "value_field": "area_m2",
                        "measure_crs": task.parameters.get("area_crs"),
                        "format": "shp",
                    }
                    if small_max is None:
                        classify_arguments.update(
                            classification_method="quantile",
                            quantiles=task.parameters.get("building_size_quantiles", [1 / 3, 2 / 3]),
                        )
                        assumptions.append("未提供建筑面积阈值，按本批建筑面积的33%和67%分位数自动划分大、中、小三类")
                    else:
                        classify_arguments.update(
                            classification_method="fixed",
                            small_max=small_max,
                            medium_max=medium_max,
                        )
                    classify_node = add(
                        "vector_size_classify",
                        {"input": building_result},
                        classify_arguments,
                        "建筑物面积大中小分级并输出 Shapefile",
                    )
                    building_result = f"node:{classify_node}"
                    add("vector_stats", {"input": building_result}, {"group_by": "size_cls", "area_crs": task.parameters.get("area_crs")}, "建筑物分级统计")
                    intents.append("building_size_classification")

            if "密度图" in prompt or "密度渲染" in prompt:
                if "building_density_render" in set(self.models.capabilities()):
                    add(
                        "model_inference",
                        {"input": building_result},
                        {"capability": "building_density_render", **task.parameters},
                        "调用建筑密度图渲染工具箱",
                    )
                    intents.append("building_density_render_toolbox")
                elif task.parameters.get("require_external_toolbox"):
                    missing.append("尚未注册外部建筑密度图工具箱能力 building_density_render")
                else:
                    add("vector_density_render", {"input": building_result}, task.parameters, "内置建筑密度图渲染")
                    assumptions.append("未注册外部密度图工具箱，已使用内置高斯核密度渲染工具")
                    intents.append("building_density_render_builtin")

            wants_vector_optimization = vector_optimization_requested
            if wants_vector_optimization:
                if "building_vector_optimization" in model_capabilities:
                    optimize_node = add(
                        "model_inference",
                        {"input": building_result},
                        {"capability": "building_vector_optimization", **task.parameters},
                        "调用建筑矢量优化工具箱",
                    )
                    building_result = f"node:{optimize_node}"
                    intents.append("building_vector_optimization_toolbox")
                elif task.parameters.get("require_external_toolbox"):
                    missing.append("尚未注册外部建筑矢量优化工具箱能力 building_vector_optimization")
                else:
                    repair_node = add("vector_repair", {"input": building_result}, task.parameters, "建筑矢量几何修复")
                    smooth_node = add("vector_smooth", {"input": f"node:{repair_node}"}, task.parameters, "建筑轮廓平滑优化")
                    building_result = f"node:{smooth_node}"
                    assumptions.append("未注册外部矢量优化工具箱，已使用内置几何修复和轮廓平滑工具")
                    intents.append("building_vector_optimization_builtin")
                add("vector_export", {"input": building_result}, {"format": "shp"}, "输出优化后的建筑物 Shapefile")
            elif "shp" in prompt and not wants_building_size:
                add("vector_export", {"input": building_result}, {"format": "shp"}, "输出建筑物 Shapefile")

        # 河道水体解译后串联中心线、宽度和边界线。
        water_node = capability_nodes.get("water_body_segmentation")
        if water_node and any(word in prompt for word in ("河道", "河流")):
            water_result = f"node:{water_node}"
            centerline_node: str | None = None
            if "中心线" in prompt or any(word in prompt for word in ("最宽", "最窄", "宽度")):
                centerline_node = add(
                    "vector_centerline",
                    {"input": water_result},
                    {
                        "resolution": task.parameters.get("centerline_resolution"),
                        "min_branch_length": task.parameters.get("min_branch_length"),
                        "mode": task.parameters.get("centerline_mode", "network"),
                        "working_crs": task.parameters.get("working_crs"),
                        "format": "shp",
                    },
                    "河道中心线提取",
                )
                intents.append("river_centerline")
            if any(word in prompt for word in ("最宽", "最窄", "宽度")) and centerline_node:
                add(
                    "vector_width_analysis",
                    {"polygons": water_result, "centerline": f"node:{centerline_node}"},
                    {
                        "sample_interval": task.parameters.get("width_sample_interval"),
                        "trim_fraction": task.parameters.get("width_trim_fraction", 0.03),
                        "working_crs": task.parameters.get("working_crs"),
                        "format": "shp",
                    },
                    "河道最宽最窄及位置分析",
                )
                intents.append("river_width_analysis")
            if "边界线" in prompt or "边界" in prompt:
                add("vector_boundary_lines", {"input": water_result}, {"format": "shp"}, "河道边界线提取")
                intents.append("river_boundary")

        # 水质模型输出风险/指数栅格后，按明确的优劣方向选取相互分离的最差位置点。
        water_quality_node = capability_nodes.get("water_quality_retrieval")
        if water_quality_node and "最差" in prompt:
            direction = task.parameters.get("worse_direction") or task.parameters.get("water_quality_worse_direction")
            if direction not in {"high", "low"}:
                missing.append("水质最差点提取需要 worse_direction=high 或 low，明确指标是高值更差还是低值更差")
            else:
                add(
                    "raster_extreme_points",
                    {"input": f"node:{water_quality_node}"},
                    {
                        "worse_direction": direction,
                        "count": int(task.parameters.get("worst_count", 5)),
                        "band": int(task.parameters.get("water_quality_band", 1)),
                        "min_separation_pixels": float(task.parameters.get("min_separation_pixels", 10)),
                        "format": "shp",
                    },
                    "水质最差位置点 Shapefile",
                )
                intents.append("water_quality_worst_points")

        chm_ref_cache: str | None = None
        dem_ref_cache: str | None = None

        def prepare_chm() -> str | None:
            nonlocal chm_ref_cache
            if chm_ref_cache:
                return chm_ref_cache
            height_id = self._asset_by_role(task, ("chm", "ndsm", "canopy_height", "冠层高度", "归一化高度"), {"raster"})
            if height_id:
                chm_ref_cache = f"asset:{height_id}"
                return chm_ref_cache
            dsm_id = self._asset_by_role(task, ("dsm", "surface", "表面模型"), {"raster"})
            dtm_id = self._asset_by_role(task, ("dtm", "ground", "terrain", "地面", "地形"), {"raster"})
            if dsm_id and dtm_id and dsm_id != dtm_id:
                node_id = add(
                    "raster_surface_difference",
                    {"surface": f"asset:{dsm_id}", "ground": f"asset:{dtm_id}"},
                    {"minimum_height": task.parameters.get("minimum_height", 0), "filename": "chm.tif"},
                    "DSM-DTM 生成 CHM/nDSM",
                )
                chm_ref_cache = f"node:{node_id}"
                return chm_ref_cache
            pointcloud_id = self._asset_by_role(task, ("lidar", "pointcloud", "点云", "激光"), {"pointcloud"})
            if pointcloud_id and "lidar_chm_generation" in set(self.models.capabilities()):
                node_id = add(
                    "model_inference",
                    {"input": f"asset:{pointcloud_id}", "lidar": f"asset:{pointcloud_id}"},
                    {"capability": "lidar_chm_generation", **task.parameters},
                    "调用 LiDAR 点云 CHM 生成容器",
                )
                chm_ref_cache = f"node:{node_id}"
                return chm_ref_cache
            missing.append("该任务需要 CHM/nDSM；请上传 CHM，或提供同基准 DSM+DTM，或注册 lidar_chm_generation 点云容器")
            return None

        def prepare_dem() -> str | None:
            nonlocal dem_ref_cache
            if dem_ref_cache:
                return dem_ref_cache
            dem_id = self._asset_by_role(task, ("dtm", "dem", "ground", "terrain", "地面", "地形"), {"raster"})
            if dem_id:
                dem_ref_cache = f"asset:{dem_id}"
                return dem_ref_cache
            pointcloud_id = self._asset_by_role(task, ("lidar", "pointcloud", "点云", "激光"), {"pointcloud"})
            if pointcloud_id and "lidar_dem_generation" in set(self.models.capabilities()):
                node_id = add(
                    "model_inference",
                    {"input": f"asset:{pointcloud_id}", "lidar": f"asset:{pointcloud_id}"},
                    {"capability": "lidar_dem_generation", **task.parameters},
                    "调用 LiDAR 点云 DEM/DTM 生成容器",
                )
                dem_ref_cache = f"node:{node_id}"
                return dem_ref_cache
            missing.append("该任务需要地面 DEM/DTM；请上传 DEM/DTM，或注册 lidar_dem_generation 点云容器")
            return None

        def add_lidar_height(target_ref: str, label: str, statistic: str, field: str) -> str | None:
            lidar_id = self._asset_by_role(
                task,
                ("ndsm", "chm", "dsm", "height", "冠层高度", "归一化高度", "表面模型"),
                {"raster"},
            )
            if lidar_id is None:
                lidar_id = self._asset_by_role(task, ("lidar", "laser", "pointcloud", "点云", "激光"), {"pointcloud"})
            if lidar_id is None:
                missing.append(f"{label}高度分析需要 LiDAR 点云或 nDSM/CHM/DSM 栅格输入，并在资产 role/id 中标明 lidar")
                return None
            lidar_asset = assets[lidar_id]
            if lidar_asset.kind.value == "pointcloud":
                if "lidar_zonal_height" not in set(self.models.capabilities()):
                    missing.append(
                        f"{label}使用 LAS/LAZ 统计高度需要注册 lidar_zonal_height docker_job；"
                        "该容器应接收 polygons、lidar 并输出带高度字段的矢量"
                    )
                    return None
                node_id = add(
                    "model_inference",
                    {"polygons": target_ref, "lidar": f"asset:{lidar_id}"},
                    {"capability": "lidar_zonal_height", "statistic": statistic, "field": field, **task.parameters},
                    f"LiDAR 点云分区统计：{label}{'平均' if statistic == 'mean' else '最高'}高度",
                )
                return f"node:{node_id}"
            ground_id = self._asset_by_role(task, ("dtm", "ground", "terrain", "地面", "地形"), {"raster"})
            descriptor = f"{lidar_asset.id} {lidar_asset.role}".lower()
            input_is_height = bool(task.parameters.get("lidar_is_normalized")) or any(
                word in descriptor for word in ("ndsm", "chm", "height", "高度", "归一")
            )
            if not input_is_height and ground_id is None:
                missing.append(f"{label}高度不能直接用 DSM 海拔计算；请提供 DTM，或声明 lidar_is_normalized=true 表示输入为 nDSM/CHM")
                return None
            height_inputs: dict[str, Any] = {"polygons": target_ref, "surface": f"asset:{lidar_id}"}
            if ground_id:
                height_inputs["ground"] = f"asset:{ground_id}"
            node_id = add(
                "vector_surface_height_stats",
                height_inputs,
                {
                    "statistic": statistic,
                    "field": field,
                    "input_is_height": input_is_height,
                    "minimum_height": task.parameters.get("minimum_height", 0),
                    **{
                        key: task.parameters[key]
                        for key in (
                            "height_scale",
                            "height_offset",
                            "height_unit",
                            "ground_scale",
                            "ground_offset",
                            "auto_height_scale",
                        )
                        if task.parameters.get(key) is not None
                    },
                    "format": "shp",
                },
                f"{label}{'平均' if statistic == 'mean' else '最高'}高度统计",
            )
            return f"node:{node_id}"

        building_height_result: str | None = None
        if building_node and "lidar" in prompt and any(word in prompt for word in ("高度", "楼层", "层数")):
            building_height_result = add_lidar_height(f"node:{building_node}", "建筑物", "mean", "avg_h_m")
            intents.append("building_lidar_mean_height")
        if building_node and any(word in prompt for word in ("楼层", "层数")):
            try:
                floor_height = float(task.parameters.get("floor_height_m", 3.0))
                low_max = int(task.parameters.get("low_max_floors", 3))
                mid_max = int(task.parameters.get("mid_max_floors", 9))
            except (TypeError, ValueError):
                floor_height, low_max, mid_max = 0.0, 0, 0
            if floor_height <= 0 or low_max < 1 or mid_max <= low_max:
                missing.append("楼层参数无效：需要 floor_height_m>0、low_max_floors>=1 且 mid_max_floors>low_max_floors")
            elif building_height_result:
                add(
                    "building_floor_estimate",
                    {"input": building_height_result},
                    {
                        "height_field": "avg_h_m",
                        "floor_height_m": floor_height,
                        "low_max_floors": low_max,
                        "mid_max_floors": mid_max,
                        "format": "shp",
                    },
                    "建筑楼层反演及高层/多层/低层占比",
                )
                intents.append("building_floor_estimation")
                if any(
                    task.parameters.get(key) is None
                    for key in ("floor_height_m", "low_max_floors", "mid_max_floors")
                ):
                    assumptions.append(
                        f"楼层反演采用探索性默认值：平均层高 {floor_height:g}m、"
                        f"低层≤{low_max}层、多层≤{mid_max}层、高层>{mid_max}层；结果需结合当地标准复核"
                    )

        forest_node = capability_nodes.get("forest_segmentation")
        if forest_node and "lidar" in prompt and any(word in prompt for word in ("最高", "高度")) and not any(
            word in prompt for word in ("郁闭度", "chm", "平均树高")
        ):
            add_lidar_height(f"node:{forest_node}", "林地", "max", "max_h_m")
            intents.append("forest_lidar_max_height")

        if forest_node and any(word in prompt for word in ("郁闭度", "平均树高", "最高树高", "chm")):
            canopy_threshold = task.parameters.get("canopy_height_threshold", 2.0)
            closure_thresholds = task.parameters.get("canopy_closure_thresholds", [0.4, 0.7])
            chm_ref = prepare_chm()
            if chm_ref and canopy_threshold is not None:
                arguments = {
                    "cover_height_threshold": canopy_threshold,
                    "classification_metric": "closure",
                    "format": "shp",
                }
                if closure_thresholds is not None:
                    arguments["class_thresholds"] = closure_thresholds
                    arguments["class_labels"] = task.parameters.get("canopy_closure_labels", ["低郁闭", "中郁闭", "高郁闭"])
                    arguments["class_field"] = "close_cls"
                add(
                    "vegetation_zonal_metrics",
                    {"polygons": f"node:{forest_node}", "height": chm_ref},
                    arguments,
                    "林地平均/最高树高与郁闭度分级",
                )
                intents.append("forest_canopy_structure")
                if task.parameters.get("canopy_height_threshold") is None:
                    assumptions.append("郁闭度采用探索性默认冠层最低高度2m")
                if task.parameters.get("canopy_closure_thresholds") is None:
                    assumptions.append("郁闭度采用探索性默认分级阈值0.4/0.7（低/中/高），需结合本地树种和物候期复核")

        biomass_node = capability_nodes.get("biomass_estimation")
        if biomass_node:
            add("summarize_inference", {"input": f"node:{biomass_node}"}, task.parameters, "林地生物量反演统计")
            if "碳储量" in prompt:
                biomass_field = task.parameters.get("biomass_field")
                if not biomass_field:
                    missing.append("碳储量计算需要 biomass_field，并明确该字段是 Mg/ha 密度还是单图斑总量")
                else:
                    add(
                        "forest_carbon_stock",
                        {"input": f"node:{biomass_node}"},
                        {
                            "biomass_field": biomass_field,
                            "biomass_is_density": task.parameters.get("biomass_is_density", True),
                            "carbon_fraction": task.parameters.get("carbon_fraction", 0.47),
                            "area_crs": task.parameters.get("area_crs"),
                            "format": "shp",
                        },
                        "林地碳储量估算",
                    )
                    intents.append("forest_carbon_stock")

        lai_node = capability_nodes.get("lai_inversion")
        if lai_node:
            add("summarize_inference", {"input": f"node:{lai_node}"}, task.parameters, "叶面积指数 LAI 反演统计")

        if all(word in prompt for word in ("乔木", "灌木", "草地")):
            thresholds = (
                task.parameters.get("vegetation_height_thresholds")
                or task.parameters.get("height_thresholds")
                or [0.5, 3.0]
            )
            chm_ref = prepare_chm()
            if thresholds is not None and chm_ref:
                add(
                    "raster_height_strata",
                    {"input": chm_ref},
                    {
                        "height_thresholds": thresholds,
                        "class_labels": task.parameters.get("vegetation_class_labels", ["草地", "灌木", "乔木"]),
                        "format": "shp",
                    },
                    "基于 LiDAR 高度的乔木/灌木/草地分层",
                )
                intents.append("vegetation_height_strata")
                if not task.parameters.get("vegetation_height_thresholds") and not task.parameters.get("height_thresholds"):
                    assumptions.append("乔灌草高度分层采用探索性默认阈值0.5m/3m，需结合区域植被类型复核")

        # 林地、水体使用通用矢量优化 capability；未注册时回退到内置修复和平滑。
        if vector_optimization_requested:
            for capability, label in (("forest_segmentation", "林地"), ("water_body_segmentation", "水体")):
                source_node = capability_nodes.get(capability)
                if not source_node:
                    continue
                result_ref = f"node:{source_node}"
                if "vector_optimization" in model_capabilities:
                    optimized = add(
                        "model_inference",
                        {"input": result_ref},
                        {"capability": "vector_optimization", **task.parameters},
                        f"调用{label}矢量优化工具箱",
                    )
                    result_ref = f"node:{optimized}"
                elif task.parameters.get("require_external_toolbox"):
                    missing.append(f"尚未注册通用矢量优化工具箱能力 vector_optimization，无法优化{label}")
                    continue
                else:
                    repaired = add("vector_repair", {"input": result_ref}, task.parameters, f"{label}几何修复")
                    smoothed = add("vector_smooth", {"input": f"node:{repaired}"}, task.parameters, f"{label}边界平滑优化")
                    result_ref = f"node:{smoothed}"
                    assumptions.append(f"未注册外部矢量优化工具箱，{label}使用内置几何修复和边界平滑")
                add("vector_export", {"input": result_ref}, {"format": "shp"}, f"输出优化后的{label} Shapefile")
                intents.append(f"{capability}_vector_optimization")

        ship_node = capability_nodes.get("ship_detection_fusion") or capability_nodes.get("ship_detection")
        if ship_node and any(word in prompt for word in ("大、中、小", "大中小", "分类统计")):
            if task.parameters.get("small_max") is None or task.parameters.get("medium_max") is None:
                missing.append("船只大中小分类需要 small_max、medium_max 尺寸阈值和统一的船长口径")
            else:
                add(
                    "vector_size_classify",
                    {"input": f"node:{ship_node}"},
                    {
                        "measure": task.parameters.get("size_measure", "major_axis"),
                        "small_max": task.parameters["small_max"],
                        "medium_max": task.parameters["medium_max"],
                    },
                    "船只大中小分类",
                )

        cultivated_node = capability_nodes.get("cultivated_land_segmentation")
        if cultivated_node and ("面积" in prompt or "占比" in prompt):
            aoi_id = self._aoi_vector(task)
            if "占比" in prompt and aoi_id:
                add("vector_area_ratio", {"target": f"node:{cultivated_node}", "aoi": f"asset:{aoi_id}"}, task.parameters, "耕地面积与占比")
            else:
                add("summarize_inference", {"input": f"node:{cultivated_node}"}, task.parameters, "耕地面积统计")
                if "占比" in prompt and not aoi_id:
                    missing.append("耕地占比需要明确统计范围 AOI，或在参数中提供总面积")

        if cultivated_node and "坡度" in prompt:
            slope_thresholds = task.parameters.get("slope_thresholds") or [15, 25]
            dem_ref = prepare_dem()
            if slope_thresholds is not None and dem_ref:
                add(
                    "cropland_slope_classify",
                    {"cropland": f"node:{cultivated_node}", "dem": dem_ref},
                    {
                        "slope_thresholds": slope_thresholds,
                        "class_labels": task.parameters.get("slope_class_labels"),
                        "area_crs": task.parameters.get("area_crs"),
                        "format": "shp",
                    },
                    "耕地坡度三级分类、面积统计及 Shapefile",
                )
                intents.append("cropland_slope_classification")
                if task.parameters.get("slope_thresholds") is None:
                    assumptions.append("耕地坡度采用通用三级阈值<15°、15–25°、>25°")

        if cultivated_node and "lidar" in prompt and any(word in prompt for word in ("株高", "长势")):
            growth_thresholds = task.parameters.get("crop_growth_thresholds")
            chm_ref = prepare_chm()
            if chm_ref:
                arguments = {
                    "cover_height_threshold": task.parameters.get("crop_min_height", 0.05),
                    "classification_metric": "mean_height",
                    "format": "shp",
                }
                if growth_thresholds is not None:
                    arguments["class_thresholds"] = growth_thresholds
                    arguments["class_labels"] = task.parameters.get("crop_growth_labels", ["长势较差", "长势一般", "长势良好"])
                    arguments["class_field"] = "growth_cls"
                elif "长势" in prompt:
                    arguments["classification_method"] = "quantile"
                    arguments["quantiles"] = [1 / 3, 2 / 3]
                    arguments["class_labels"] = task.parameters.get("crop_growth_labels", ["长势较差", "长势一般", "长势良好"])
                    arguments["class_field"] = "growth_cls"
                add(
                    "vegetation_zonal_metrics",
                    {"polygons": f"node:{cultivated_node}", "height": chm_ref},
                    arguments,
                    "农田作物株高与长势分级",
                )
                intents.append("crop_height_growth")
                if "长势" in prompt and growth_thresholds is None:
                    assumptions.append("未提供作物类型/物候期阈值，长势按本批平均株高33%/67%分位数进行相对分级")

        if "50年一遇" in prompt or "50 年一遇" in prompt:
            dem_ref = prepare_dem()
            water_ref = f"node:{water_node}" if water_node else None
            if water_ref is None:
                water_asset_id = self._asset_by_role(task, ("water", "river", "水体", "河道"), {"vector"})
                water_ref = f"asset:{water_asset_id}" if water_asset_id else None
            inundation_ref: str | None = None
            if not water_ref:
                missing.append("50年一遇淹没分析需要现状水体矢量作为连通种子")
            elif dem_ref and "flood_inundation_50y" in set(self.models.capabilities()):
                flood_node = add(
                    "model_inference",
                    {"dem": dem_ref, "water": water_ref},
                    {"capability": "flood_inundation_50y", **task.parameters},
                    "调用50年一遇洪水水动力模型",
                )
                inundation_ref = f"node:{flood_node}"
            elif dem_ref:
                flood_level = task.parameters.get("flood_level_m")
                if flood_level is None:
                    missing.append("DEM 不能独立推出50年一遇水位；请提供 flood_level_m，或注册 flood_inundation_50y 水文/水动力模型")
                else:
                    flood_node = add(
                        "dem_connected_inundation",
                        {"dem": dem_ref, "water": water_ref},
                        {"flood_level_m": flood_level, "area_crs": task.parameters.get("area_crs"), "format": "shp"},
                        "给定50年一遇水位的DEM连通淹没范围",
                    )
                    inundation_ref = f"node:{flood_node}"
                    assumptions.append("未注册二维水动力模型，淹没范围采用给定洪水位下的 DEM 静态连通近似")
            if inundation_ref and any(word in prompt for word in ("建筑", "房屋")):
                building_ref = f"node:{building_node}" if building_node else None
                if building_ref is None:
                    building_asset_id = self._asset_by_role(task, ("building", "house", "建筑", "房屋"), {"vector"})
                    building_ref = f"asset:{building_asset_id}" if building_asset_id else None
                if not building_ref:
                    missing.append("受影响房屋统计需要建筑物矢量，或明确要求并提供影像用于建筑提取")
                else:
                    affected = add(
                        "vector_clip",
                        {"input": building_ref, "mask": inundation_ref},
                        {"mode": "select_intersects"},
                        "淹没范围内受影响建筑物",
                    )
                    add("vector_stats", {"input": f"node:{affected}"}, task.parameters, "受影响房屋数量与面积统计")
                    intents.append("flood_affected_buildings")

        vehicle_node = capability_nodes.get("vehicle_detection")
        if vehicle_node and "停车" in prompt:
            aoi_id = self._aoi_vector(task)
            capacity_field = task.parameters.get("capacity_field")
            total_capacity = task.parameters.get("total_capacity")
            if not aoi_id:
                missing.append("停车场利用率需要停车场 AOI 矢量")
            elif capacity_field is None and total_capacity is None:
                missing.append("停车场利用率需要 capacity_field 或 total_capacity；仅有汽车数量无法得到利用率")
            else:
                args = {"capacity_field": capacity_field, "total_capacity": total_capacity}
                add("vector_count_within", {"detections": f"node:{vehicle_node}", "areas": f"asset:{aoi_id}"}, args, "停车场汽车数量与利用率")

        height_node = capability_nodes.get("lidar_building_height")
        if height_node and ("体量" in prompt or "高度" in prompt):
            add("building_volume", {"input": f"node:{height_node}"}, task.parameters, "建筑高度与体量统计")

        roof_node = capability_nodes.get("roof_plane_extraction")
        if roof_node and ("光伏" in prompt or "屋顶可利用" in prompt):
            pv_args = {
                "slope_field": task.parameters.get("slope_field", "slope_deg"),
                "aspect_field": task.parameters.get("aspect_field", "aspect_deg"),
                "shadow_fraction_field": task.parameters.get("shadow_fraction_field", "shadow_fraction"),
                "max_slope": task.parameters.get("max_slope", 30),
                "module_power_kw_m2": task.parameters.get("module_power_kw_m2", 0.2),
            }
            for key in ("specific_yield_kwh_per_kw", "annual_irradiation_kwh_m2", "performance_ratio", "area_crs"):
                if key in task.parameters:
                    pv_args[key] = task.parameters[key]
            add("pv_potential", {"input": f"node:{roof_node}"}, pv_args, "屋顶光伏潜力评估")
            if any(word in prompt for word in ("一年", "年发电量", "年度发电")) and not (
                task.parameters.get("specific_yield_kwh_per_kw") or task.parameters.get("annual_irradiation_kwh_m2")
            ):
                missing.append("年度光伏发电量需要年辐照量或单位装机年发电量；200 W/m² 只能确定装机容量")

        hotspot_node = capability_nodes.get("thermal_hotspot_detection")
        if hotspot_node and ("10km" in prompt.replace(" ", "") or "10公里" in prompt):
            buffer_node = add("vector_buffer", {"input": f"node:{hotspot_node}"}, {"distance": 10_000}, "火点 10 km 缓冲区")
            for vector_id in vector_ids:
                add("vector_clip", {"input": f"asset:{vector_id}", "mask": f"node:{buffer_node}"}, {"mode": "clip"}, f"提取缓冲区内：{vector_id}")

        if "水质" in prompt and not task.parameters.get("calibration_model"):
            assumptions.append("未提供现场采样校准模型时，水质结果只能作为遥感相对分级或风险筛查，不能解释为精确浓度")
        if "海岸线" in prompt and any(word in prompt for word in ("变化", "退缩", "侵蚀")):
            assumptions.append("岸线变化结果应报告影像配准、潮位差和岸线提取误差，并在风险分级中传播不确定性")
        if "生物量" in prompt and not task.parameters.get("biomass_calibration"):
            assumptions.append("生物量估算需要地面样方或区域标定模型；缺少标定时仅输出相对等级")
        if any(word in prompt for word in ("土方", "填方", "挖方")) and not (
            task.parameters.get("reference_surface") or task.parameters.get("reference_method") or len(pointcloud_ids) + len(raster_ids) >= 2
        ):
            missing.append("土方量计算需要基准/设计表面，或明确从堆体边界拟合基底的方法")

        if not nodes and not missing:
            missing.append("规则规划器无法确定工作流；请配置 DEEPSEEK_API_KEY、传入显式 workflow，或注册相应模型能力")
        return WorkflowPlan(
            name="遥感智能分析工作流",
            summary=task.prompt,
            intents=list(dict.fromkeys(intents)),
            nodes=nodes,
            missing_requirements=list(dict.fromkeys(missing)),
            assumptions=list(dict.fromkeys(assumptions)),
        )

    def _finalize(self, task: TaskRequest, plan: WorkflowPlan) -> WorkflowPlan:
        self._normalize_raster_overlap_workflow(task, plan)
        self._normalize_directory_building_height_workflow(task, plan)
        self._normalize_directory_cropland_workflow(task, plan)
        self._normalize_directory_height_workflow(task, plan)
        self._normalize_raster_center_buffer_workflow(task, plan)
        self._expand_categorical_model_outputs(task, plan)
        self._preserve_batch_model_artifacts(plan)
        self._remove_unsolicited_vector_optimization(task, plan)
        self._separate_unrequested_class_outputs(task, plan)
        self._normalize_single_artifact_inputs(plan)
        self._normalize_crs_planning(task, plan)
        self._normalize_size_classification(plan)
        self._accept_default_floor_parameters(task, plan)
        self._accept_executable_default_parameters(task, plan)
        self._validate_tools(plan)
        available_assets = {asset.id for asset in task.inputs}
        missing_asset_references: dict[str, list[str]] = {}
        for node in plan.nodes:
            for value in self._walk_values(node.inputs):
                if not isinstance(value, str) or not value.startswith("asset:"):
                    continue
                asset_id = value.split(":", 1)[1]
                if asset_id not in available_assets:
                    missing_asset_references.setdefault(asset_id, []).append(node.id)
        for asset_id, node_ids in missing_asset_references.items():
            reference = f"asset:{asset_id}" if asset_id else "asset:<empty>"
            plan.missing_requirements.append(
                f"缺少规划所引用的输入资产：{reference}（节点 {', '.join(dict.fromkeys(node_ids))}）；请上传对应数据后重试"
            )
        unique_requests = {}
        for request in plan.tool_requests:
            if not self.tools.contains(request.id):
                unique_requests[request.id] = request
        plan.tool_requests = list(unique_requests.values())
        registered_capabilities = set(self.models.capabilities())
        for node in plan.nodes:
            if node.tool == "model_inference":
                capability = str(node.arguments.get("capability", ""))
                if not capability:
                    plan.missing_requirements.append(f"节点 {node.id} 未指定模型 capability")
                elif capability not in registered_capabilities:
                    plan.missing_requirements.append(f"尚未注册模型能力：{capability}")
            elif node.tool == "raster_ndvi":
                if (
                    not node.arguments.get("auto_detect_bands")
                    and (not node.arguments.get("nir_band") or not node.arguments.get("red_band"))
                ):
                    plan.missing_requirements.append("NDVI 节点缺少 nir_band 或 red_band")
            elif node.tool == "vector_reproject" and not node.arguments.get("target_crs"):
                plan.missing_requirements.append("坐标转换节点缺少 target_crs")
            elif node.tool == "vector_size_classify" and (
                node.arguments.get("small_max") is None or node.arguments.get("medium_max") is None
            ):
                method = str(node.arguments.get("classification_method") or "fixed").lower()
                if method not in {"auto", "adaptive", "quantile"}:
                    plan.missing_requirements.append("固定阈值尺寸分类节点缺少 small_max 或 medium_max")
        plan.missing_requirements = list(dict.fromkeys(plan.missing_requirements))
        plan.assumptions = list(dict.fromkeys(plan.assumptions))
        return plan

    @staticmethod
    def _normalize_raster_center_buffer_workflow(task: TaskRequest, plan: WorkflowPlan) -> None:
        """Repair plans that feed raster inspection metrics to vector_buffer."""
        assets = {asset.id: asset for asset in task.inputs}
        nodes = {node.id: node for node in plan.nodes}
        for node in plan.nodes:
            if node.tool != "vector_buffer":
                continue
            input_value = node.inputs.get("input")
            if not isinstance(input_value, str) or not input_value.startswith("node:"):
                continue
            source_id = input_value.split(":", 1)[1].partition("#")[0]
            source_node = nodes.get(source_id)
            if source_node is None or source_node.tool != "inspect_asset":
                continue
            inspected_value = source_node.inputs.get("input")
            if not isinstance(inspected_value, str) or not inspected_value.startswith("asset:"):
                continue
            asset_id = inspected_value.split(":", 1)[1]
            asset = assets.get(asset_id)
            if asset is None or asset.kind.value != "raster":
                continue
            node.tool = "raster_center_buffer"
            node.inputs = {"input": inspected_value}
            plan.assumptions.append(
                f"节点 {node.id} 原计划把影像检查结果交给矢量缓冲工具，"
                f"已自动改为按影像 {Path(asset.uri).name} 的地理中心点生成米制缓冲区"
            )

    @staticmethod
    def _raster_overlap_requested(prompt: str) -> bool:
        lowered = prompt.lower()
        spatial_terms = any(
            term in lowered
            for term in ("相交", "重叠", "overlap", "intersection")
        )
        raster_terms = any(term in lowered for term in ("tif", "tiff", "影像", "栅格"))
        return spatial_terms and raster_terms

    @classmethod
    def _normalize_raster_overlap_workflow(cls, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Use a directory-aware footprint tool instead of inventing two class-mask inputs."""
        if task.workflow or not cls._raster_overlap_requested(task.prompt):
            return
        directories = [asset for asset in task.inputs if asset.kind.value == "directory"]
        rasters = [asset for asset in task.inputs if asset.kind.value == "raster"]
        overlap_input: Any = None
        if len(directories) == 1:
            overlap_input = f"asset:{directories[0].id}"
        elif len(rasters) == 2:
            overlap_input = [f"asset:{asset.id}" for asset in rasters]
        if overlap_input is None:
            return

        arguments: dict[str, Any] = {
            "recursive": True,
            "format": "shp" if "shp" in task.prompt.lower() else str(task.parameters.get("format", "gpkg")),
        }
        if task.parameters.get("area_crs"):
            arguments["area_crs"] = task.parameters["area_crs"]
        plan.name = "两景栅格覆盖范围相交面积分析"
        plan.summary = "自动发现目录内的两个 TIF，统一坐标系并计算地理覆盖范围相交区和面积。"
        plan.intents = ["检查两个栅格是否相交", "计算相交区面积"]
        plan.nodes = [
            WorkflowNode(
                id="raster_overlap",
                tool="raster_overlap_area",
                inputs={"input": overlap_input},
                arguments=arguments,
                title="计算两景影像覆盖范围相交面积",
            )
        ]
        plan.missing_requirements = []
        plan.tool_requests = []
        plan.assumptions = [
            "目录中的两个 TIF 由工具自动发现，无需分别提供资产 ID",
            "相交区按影像地理覆盖外框计算，不读取像元分类值",
        ]

    @staticmethod
    def _enrich_directory_assets(task: TaskRequest) -> None:
        """Expose clearly mixed raster modalities inside one platform directory as typed assets."""
        for asset in task.inputs:
            if asset.kind.value != "raster":
                continue
            inferred_role = Planner._infer_raster_role(Path(asset.uri))
            generic_role = (
                not asset.role
                or asset.role == "input"
                or asset.role == asset.id
                or asset.role.lower().startswith("data_input")
            )
            if generic_role:
                asset.role = inferred_role
                asset.metadata.setdefault("role_inferred_from_filename", True)

        existing_uris = {str(Path(asset.uri)) for asset in task.inputs}
        existing_ids = {asset.id for asset in task.inputs}
        additions: list[Asset] = []
        raster_suffixes = {".tif", ".tiff", ".img", ".vrt", ".jp2"}
        for directory_asset in list(task.inputs):
            if directory_asset.kind.value != "directory":
                continue
            directory = Path(directory_asset.uri)
            if not directory.is_dir():
                continue
            try:
                rasters = sorted(
                    path for path in directory.rglob("*")
                    if path.is_file() and path.suffix.lower() in raster_suffixes
                )
            except OSError:
                continue
            classified: list[tuple[Path, str]] = []
            for path in rasters:
                classified.append((path, Planner._infer_raster_role(path)))

            roles = {role for _, role in classified}
            directory_asset.metadata["discovered_raster_roles"] = sorted(roles)
            directory_asset.metadata["discovered_raster_count"] = len(classified)
            # A folder of ordinary optical tiles must remain a batch directory.
            # Height-only folders are expanded so a separate nDSM/DSM input
            # directory can still be bound automatically.
            if roles == {"optical"} or not roles.intersection({"lidar_ndsm", "lidar_dsm", "lidar_dtm", "ndvi"}):
                continue
            counters: dict[str, int] = {}
            for path, role in classified:
                if str(path) in existing_uris:
                    continue
                counters[role] = counters.get(role, 0) + 1
                safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_") or "raster"
                asset_id = f"{directory_asset.id}_{role}_{counters[role]}_{safe_stem}"
                suffix = 2
                while asset_id in existing_ids:
                    asset_id = f"{directory_asset.id}_{role}_{counters[role]}_{safe_stem}_{suffix}"
                    suffix += 1
                additions.append(
                    Asset(
                        id=asset_id,
                        uri=str(path),
                        role=role,
                        kind="raster",
                        metadata={"discovered_from_directory": directory_asset.id},
                    )
                )
                existing_uris.add(str(path))
                existing_ids.add(asset_id)
        task.inputs.extend(additions)

    @staticmethod
    def _infer_raster_role(path: Path) -> str:
        compact = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", path.stem.lower())
        if "ndvi" in compact or "归一化植被指数" in compact:
            return "ndvi"
        if any(term in compact for term in ("ndsm", "chm", "canopyheight", "归一化高度", "冠层高度")):
            return "lidar_ndsm"
        if any(term in compact for term in ("dtm", "dem", "ground", "terrain", "地面", "地形")):
            return "lidar_dtm"
        if any(term in compact for term in ("dsm", "surface", "表面模型")):
            return "lidar_dsm"
        if any(term in compact for term in ("sar", "radar", "雷达")):
            return "sar"
        return "optical"

    @staticmethod
    def _has_discovered_directory_assets(task: TaskRequest) -> bool:
        return any(
            asset.metadata.get("discovered_from_directory")
            or asset.metadata.get("discovered_raster_roles")
            or asset.metadata.get("role_inferred_from_filename")
            for asset in task.inputs
        )

    @classmethod
    def _directory_optical_input(
        cls,
        task: TaskRequest,
        prefix: str,
    ) -> tuple[list[WorkflowNode], str, str, list[str]] | None:
        pure_optical_directories = [
            asset
            for asset in task.inputs
            if asset.kind.value == "directory"
            and asset.metadata.get("discovered_raster_roles") == ["optical"]
            and int(asset.metadata.get("discovered_raster_count") or 0) > 0
        ]
        optical_assets = [
            asset
            for asset in task.inputs
            if asset.kind.value == "raster"
            and any(term in f"{asset.id} {asset.role}".lower() for term in ("optical", "光学", "航空", "影像"))
        ]
        if not pure_optical_directories and not optical_assets:
            return None
        if len(pure_optical_directories) == 1 and not optical_assets:
            return [], f"asset:{pure_optical_directories[0].id}", Path(pure_optical_directories[0].uri).name, []
        if not pure_optical_directories and len(optical_assets) == 1:
            return [], f"asset:{optical_assets[0].id}", Path(optical_assets[0].uri).name, []

        optical_sources = [
            *[f"asset:{asset.id}" for asset in pure_optical_directories],
            *[f"asset:{asset.id}" for asset in optical_assets],
        ]
        optical_count = sum(
            int(asset.metadata.get("discovered_raster_count") or 0)
            for asset in pure_optical_directories
        ) + len(optical_assets)
        stage_id = f"{prefix}_optical_batch"
        return (
            [
                WorkflowNode(
                    id=stage_id,
                    tool="raster_stage_collection",
                    inputs={"rasters": optical_sources},
                    arguments={"include_sidecars": True},
                    title="汇集多景光学影像输入",
                )
            ],
            f"node:{stage_id}",
            f"{optical_count} 景光学影像",
            [stage_id],
        )

    def _normalize_directory_cropland_workflow(self, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Build deterministic cropland slope/NDVI workflows for platform directories."""
        prompt = task.prompt.lower()
        if (
            task.workflow
            or not self._has_discovered_directory_assets(task)
            or not any(term in prompt for term in ("耕地", "农田"))
        ):
            return
        slope_requested = "坡度" in prompt
        ndvi_requested = "ndvi" in prompt
        if not slope_requested and not ndvi_requested:
            return
        optical_input = self._directory_optical_input(task, "cropland")
        if optical_input is None:
            return
        prefix_nodes, optical_ref, optical_label, model_dependencies = optical_input
        nodes = [
            *prefix_nodes,
            WorkflowNode(
                id="cropland_model",
                tool="model_inference",
                depends_on=model_dependencies,
                inputs={"input": optical_ref},
                arguments={"capability": "cultivated_land_segmentation", "accelerator": "auto"},
                title="光学影像耕地分割",
            ),
            WorkflowNode(
                id="cropland_vector",
                tool="categorical_mask_to_vector",
                depends_on=["cropland_model"],
                inputs={"input": "node:cropland_model"},
                arguments={
                    "class_value": 5,
                    "class_name": "耕地",
                    "band": 1,
                    "merge_adjacent": True,
                    "minimum_pixels": 1,
                    "format": "gpkg",
                },
                title="耕地掩膜矢量化",
            ),
        ]
        missing: list[str] = []
        assumptions = [
            f"已自动识别光学输入：{optical_label}，只向耕地模型传入光学影像并排除 DEM/DSM/nDSM/NDVI",
        ]
        intents = ["提取耕地"]

        if slope_requested:
            dem_id = self._asset_by_role(
                task,
                ("dtm", "dem", "ground", "terrain", "地面", "地形"),
                {"raster"},
            )
            dem_ref: str | None = f"asset:{dem_id}" if dem_id else None
            dem_dependencies: list[str] = []
            surface_fallback = False
            if dem_ref is None:
                pointcloud_id = self._asset_by_role(
                    task,
                    ("lidar", "pointcloud", "点云", "激光"),
                    {"pointcloud"},
                )
                if pointcloud_id and "lidar_dem_generation" in set(self.models.capabilities()):
                    nodes.append(
                        WorkflowNode(
                            id="cropland_dem",
                            tool="model_inference",
                            inputs={
                                "input": f"asset:{pointcloud_id}",
                                "lidar": f"asset:{pointcloud_id}",
                            },
                            arguments={"capability": "lidar_dem_generation", **task.parameters},
                            title="LiDAR 点云生成地面 DEM/DTM",
                        )
                    )
                    dem_ref = "node:cropland_dem"
                    dem_dependencies = ["cropland_dem"]
                else:
                    dsm_asset = next(
                        (
                            asset
                            for asset in task.inputs
                            if asset.kind.value == "raster"
                            and (
                                asset.role.lower() == "lidar_dsm"
                                or (
                                    "dsm" in f"{asset.id} {asset.role} {Path(asset.uri).stem}".lower()
                                    and "ndsm" not in f"{asset.id} {asset.role} {Path(asset.uri).stem}".lower()
                                )
                            )
                        ),
                        None,
                    )
                    if dsm_asset is not None and bool(task.parameters.get("allow_dsm_slope", True)):
                        dem_ref = f"asset:{dsm_asset.id}"
                        surface_fallback = True
                        assumptions.append(
                            f"缺少 DEM/DTM，使用 DSM {Path(dsm_asset.uri).name} 经地表平滑后估算坡度；"
                            "该结果仅用于探索性筛查，输出会标记为DSM估算"
                        )
                    else:
                        missing.append(
                            "耕地坡度分析需要 DEM/DTM 或 DSM。当前只有 nDSM/CHM 时无法恢复地形趋势；"
                            "请上传 DEM/DTM/DSM，或提供 LiDAR 点云并注册 lidar_dem_generation"
                        )
            if dem_ref is not None:
                thresholds = task.parameters.get("slope_thresholds") or [15, 25]
                default_slope_labels = [
                    f"<{float(thresholds[0]):g}°",
                    f"{float(thresholds[0]):g}-{float(thresholds[1]):g}°",
                    f">{float(thresholds[1]):g}°",
                ]
                nodes.append(
                    WorkflowNode(
                        id="cropland_slope",
                        tool="cropland_slope_classify",
                        depends_on=["cropland_vector", *dem_dependencies],
                        inputs={"cropland": "node:cropland_vector", "dem": dem_ref},
                        arguments={
                            "slope_thresholds": thresholds,
                            "class_labels": task.parameters.get(
                                "slope_class_labels",
                                default_slope_labels,
                            ),
                            "area_crs": task.parameters.get("area_crs"),
                            "surface_fallback": surface_fallback,
                            "surface_smoothing_m": float(task.parameters.get("surface_smoothing_m", 10.0)),
                            "surface_smoothing_passes": int(task.parameters.get("surface_smoothing_passes", 2)),
                            "format": "shp",
                        },
                        title=(
                            "DSM平滑估算耕地坡度、三级分类及面积统计"
                            if surface_fallback
                            else "耕地坡度三级分类、面积统计及 Shapefile"
                        ),
                    )
                )
                intents.extend(["耕地坡度三级分类", "统计各级面积"])
                if task.parameters.get("slope_thresholds") is None:
                    assumptions.append("耕地坡度采用通用三级阈值<15°、15–25°、>25°")

        if ndvi_requested:
            ndvi_rasters = [
                asset
                for asset in task.inputs
                if asset.kind.value == "raster"
                and "ndvi" in f"{asset.id} {asset.role}".lower()
            ]
            ndvi_directories = [
                asset
                for asset in task.inputs
                if asset.kind.value == "directory"
                and asset.metadata.get("discovered_raster_roles") == ["ndvi"]
            ]
            ndvi_assets = ndvi_rasters or ndvi_directories
            ndvi_dependencies: list[str] = []
            if ndvi_assets:
                ndvi_input: Any = (
                    f"asset:{ndvi_assets[0].id}"
                    if len(ndvi_assets) == 1
                    else [f"asset:{asset.id}" for asset in ndvi_assets]
                )
                assumptions.append(
                    f"已自动识别 {len(ndvi_assets)} 景预计算 NDVI 栅格，优先于重新计算"
                )
            else:
                ndvi_arguments = {
                    "low_threshold": float(task.parameters.get("ndvi_low_threshold", 0.2)),
                    "high_threshold": float(task.parameters.get("ndvi_high_threshold", 0.5)),
                    "auto_detect_bands": True,
                }
                if task.parameters.get("nir_band") is not None:
                    ndvi_arguments["nir_band"] = int(task.parameters["nir_band"])
                if task.parameters.get("red_band") is not None:
                    ndvi_arguments["red_band"] = int(task.parameters["red_band"])
                nodes.append(
                    WorkflowNode(
                        id="cropland_ndvi_calculate",
                        tool="raster_ndvi",
                        depends_on=model_dependencies,
                        inputs={"input": optical_ref},
                        arguments=ndvi_arguments,
                        title="多景 Tile 计算 NDVI",
                    )
                )
                ndvi_input = "node:cropland_ndvi_calculate#artifacts"
                ndvi_dependencies = ["cropland_ndvi_calculate"]
                crop_model = next(node for node in nodes if node.id == "cropland_model")
                crop_model.depends_on = list(
                    dict.fromkeys([*crop_model.depends_on, "cropland_ndvi_calculate"])
                )
                assumptions.append(
                    "未发现预计算 NDVI，先从 Tile 多光谱影像计算；优先从波段元数据自动识别红光和近红外"
                )
            nodes.append(
                WorkflowNode(
                    id="cropland_ndvi_growth",
                    tool="cropland_ndvi_classify",
                    depends_on=["cropland_vector", *ndvi_dependencies],
                    inputs={"cropland": "node:cropland_vector", "ndvi": ndvi_input},
                    arguments={
                        "ndvi_thresholds": [
                            float(task.parameters.get("ndvi_low_threshold", 0.2)),
                            float(task.parameters.get("ndvi_high_threshold", 0.5)),
                        ],
                        "class_labels": task.parameters.get(
                            "ndvi_class_labels",
                            ["裸土/病害", "长势一般", "长势良好"],
                        ),
                        "ndvi_scale": task.parameters.get("ndvi_scale"),
                        "ndvi_offset": task.parameters.get("ndvi_offset"),
                        "auto_ndvi_scale": task.parameters.get("auto_ndvi_scale", True),
                        "area_crs": task.parameters.get("area_crs"),
                        "all_touched": task.parameters.get("all_touched", True),
                        "format": "shp",
                    },
                    title="耕地范围 NDVI 长势三级分类、面积统计及 Shapefile",
                )
            )
            intents.extend(["耕地 NDVI 作物长势分析", "统计长势分级面积"])
            assumptions.append(
                "NDVI 长势采用通用阈值：<0.2 裸土/病害、0.2–0.5 长势一般、>0.5 长势良好"
            )

        plan.name = "耕地提取与坡度/NDVI分析"
        plan.summary = "自动识别多景 Tile、地面高程和 NDVI 数据，提取耕地后完成所请求的分级、面积统计和 Shapefile 输出。"
        plan.intents = list(dict.fromkeys(intents))
        plan.nodes = nodes
        plan.missing_requirements = missing
        plan.assumptions = list(dict.fromkeys(assumptions))
        plan.tool_requests = []

    @classmethod
    def _normalize_directory_building_height_workflow(cls, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Build a safe optical-only building height/floor workflow for mixed directories."""
        prompt = task.prompt.lower()
        if (
            task.workflow
            or not cls._has_discovered_directory_assets(task)
            or not any(term in prompt for term in ("建筑", "房屋"))
            or not any(term in prompt for term in ("高度", "楼层", "层数"))
        ):
            return
        optical_input = cls._directory_optical_input(task, "building")
        if optical_input is None:
            return
        prefix_nodes, optical_ref, optical_label, model_dependencies = optical_input
        height_id = cls._asset_by_role(
            task,
            ("ndsm", "chm", "canopy_height", "归一化高度", "冠层高度"),
            {"raster"},
        )
        dsm_id = cls._asset_by_role(task, ("dsm", "surface", "表面模型"), {"raster"})
        dtm_id = cls._asset_by_role(task, ("dtm", "dem", "ground", "terrain", "地面", "地形"), {"raster"})
        surface_id = height_id or dsm_id
        if surface_id is None:
            return
        input_is_height = height_id is not None
        if not input_is_height and dtm_id is None:
            return

        floor_requested = any(term in prompt for term in ("楼层", "层数", "高层", "多层", "低层"))
        statistic = "mean" if floor_requested or "平均" in prompt else "max"
        height_field = "avg_h_m" if statistic == "mean" else "max_h_m"
        height_inputs: dict[str, Any] = {
            "polygons": "node:building_vector",
            "surface": f"asset:{surface_id}",
        }
        if not input_is_height and dtm_id:
            height_inputs["ground"] = f"asset:{dtm_id}"
        height_arguments: dict[str, Any] = {
            "statistic": statistic,
            "input_is_height": input_is_height,
            "field": height_field,
            "minimum_height": task.parameters.get("minimum_height", 0),
            "auto_height_scale": task.parameters.get("auto_height_scale", True),
            "all_touched": task.parameters.get("all_touched", True),
            "format": "shp",
            **{
                key: task.parameters[key]
                for key in ("height_scale", "height_offset", "height_unit", "ground_scale", "ground_offset")
                if task.parameters.get(key) is not None
            },
        }
        nodes = [
            *prefix_nodes,
            WorkflowNode(
                id="building_model",
                tool="model_inference",
                depends_on=model_dependencies,
                inputs={"input": optical_ref},
                arguments={"capability": "building_instance_segmentation", "accelerator": "auto"},
                title="光学影像建筑分割",
            ),
            WorkflowNode(
                id="building_vector",
                tool="categorical_mask_to_vector",
                depends_on=["building_model"],
                inputs={"input": "node:building_model"},
                arguments={
                    "class_value": 1,
                    "class_name": "建筑",
                    "band": 1,
                    "merge_adjacent": True,
                    "minimum_pixels": 1,
                    "format": "gpkg",
                },
                title="建筑掩膜矢量化",
            ),
            WorkflowNode(
                id="building_height",
                tool="vector_surface_height_stats",
                depends_on=["building_vector"],
                inputs=height_inputs,
                arguments=height_arguments,
                title=f"建筑{'平均' if statistic == 'mean' else '最高'}高度统计",
            ),
        ]
        assumptions = [
            f"已自动识别光学输入：{optical_label}，只向建筑模型传入光学影像并排除 nDSM/DSM/DTM",
            f"已自动识别高度数据：{Path(next(asset.uri for asset in task.inputs if asset.id == surface_id)).name}",
        ]
        intents = ["提取建筑", f"计算建筑{'平均' if statistic == 'mean' else '最高'}高度"]
        missing: list[str] = []
        if floor_requested:
            try:
                floor_height = float(task.parameters.get("floor_height_m", 3.0))
                low_max = int(task.parameters.get("low_max_floors", 3))
                mid_max = int(task.parameters.get("mid_max_floors", 9))
            except (TypeError, ValueError):
                floor_height, low_max, mid_max = 0.0, 0, 0
            if floor_height <= 0 or low_max < 1 or mid_max <= low_max:
                missing.append("楼层默认/指定参数无效：需要 floor_height_m>0、low_max_floors>=1 且 mid_max_floors>low_max_floors")
            else:
                nodes.append(
                    WorkflowNode(
                        id="building_floors",
                        tool="building_floor_estimate",
                        depends_on=["building_height"],
                        inputs={"input": "node:building_height"},
                        arguments={
                            "height_field": height_field,
                            "floor_height_m": floor_height,
                            "low_max_floors": low_max,
                            "mid_max_floors": mid_max,
                            "format": "shp",
                        },
                        title="建筑楼层反演及高多低层统计",
                    )
                )
                intents.extend(["反演建筑楼层", "统计高层/多层/低层占比"])
                if any(task.parameters.get(key) is None for key in ("floor_height_m", "low_max_floors", "mid_max_floors")):
                    assumptions.append(
                        f"用户未提供完整楼层口径，采用探索性默认值：平均层高 {floor_height:g}m、"
                        f"低层≤{low_max}层、多层≤{mid_max}层、高层>{mid_max}层；结果需结合当地标准复核"
                    )

        plan.name = "建筑提取与高度楼层统计" if floor_requested else "建筑提取与高度计算"
        plan.summary = "自动区分目录中的多景光学影像和 LiDAR 高度栅格，提取建筑并完成高度与楼层统计。"
        plan.intents = intents
        plan.nodes = nodes
        plan.missing_requirements = missing
        plan.assumptions = assumptions
        plan.tool_requests = []

    @classmethod
    def _normalize_directory_height_workflow(cls, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Bind optical and height files safely for forest height/closure workflows."""
        if (
            task.workflow
            or not cls._has_discovered_directory_assets(task)
            or not any(term in task.prompt.lower() for term in ("高度", "树高", "chm", "郁闭度", "冠层"))
        ):
            return
        prompt = task.prompt.lower()
        if not any(term in prompt for term in ("林地", "森林")):
            return
        optical_input = cls._directory_optical_input(task, "forest")
        if optical_input is None:
            return
        prefix_nodes, optical_ref, optical_label, model_dependencies = optical_input
        height_id = cls._asset_by_role(
            task,
            ("ndsm", "chm", "canopy_height", "归一化高度", "冠层高度"),
            {"raster"},
        )
        dsm_id = cls._asset_by_role(task, ("dsm", "surface", "表面模型"), {"raster"})
        dtm_id = cls._asset_by_role(task, ("dtm", "dem", "ground", "terrain", "地面", "地形"), {"raster"})
        surface_id = height_id or dsm_id
        if surface_id is None:
            return
        input_is_height = height_id is not None
        if not input_is_height and dtm_id is None:
            return

        nodes = [
            *prefix_nodes,
            WorkflowNode(
                id="forest_model",
                tool="model_inference",
                depends_on=model_dependencies,
                inputs={"input": optical_ref},
                arguments={"capability": "forest_segmentation", "accelerator": "auto"},
                title="光学影像林地分割",
            ),
            WorkflowNode(
                id="forest_vector",
                tool="categorical_mask_to_vector",
                depends_on=["forest_model"],
                inputs={"input": "node:forest_model"},
                arguments={
                    "class_value": 4,
                    "class_name": "林地",
                    "band": 1,
                    "merge_adjacent": True,
                    "minimum_pixels": 1,
                    "format": "gpkg",
                },
                title="林地掩膜矢量化",
            ),
        ]
        height_ref = f"asset:{surface_id}"
        height_dependencies = ["forest_vector"]
        if not input_is_height and dtm_id:
            nodes.append(
                WorkflowNode(
                    id="forest_chm",
                    tool="raster_surface_difference",
                    inputs={
                        "surface": f"asset:{surface_id}",
                        "ground": f"asset:{dtm_id}",
                    },
                    arguments={
                        "minimum_height": task.parameters.get("minimum_height", 0),
                        "filename": "forest_chm.tif",
                    },
                    title="DSM减DTM生成CHM",
                )
            )
            height_ref = "node:forest_chm"
            height_dependencies.append("forest_chm")

        structure_requested = any(
            term in prompt for term in ("郁闭度", "平均树高", "最高树高", "树高", "chm", "冠层")
        )
        assumptions: list[str] = [
            f"已自动识别光学输入：{optical_label}，只向林地模型传入光学影像并排除 nDSM/DSM/DTM",
        ]
        intents = ["提取林地"]
        if structure_requested:
            closure_requested = "郁闭度" in prompt
            canopy_threshold = task.parameters.get("canopy_height_threshold", 2.0)
            closure_thresholds = task.parameters.get("canopy_closure_thresholds", [0.4, 0.7])
            structure_arguments: dict[str, Any] = {
                "cover_height_threshold": canopy_threshold,
                "classification_metric": "closure",
                "minimum_height": task.parameters.get("minimum_height", 0),
                "input_is_height": True,
                "auto_height_scale": task.parameters.get("auto_height_scale", True),
                "all_touched": task.parameters.get("all_touched", True),
                "format": "shp",
                **{
                    key: task.parameters[key]
                    for key in ("height_scale", "height_offset", "height_unit")
                    if task.parameters.get(key) is not None
                },
            }
            if closure_requested:
                structure_arguments.update(
                    {
                        "class_thresholds": closure_thresholds,
                        "class_labels": task.parameters.get(
                            "canopy_closure_labels",
                            ["低郁闭度", "中郁闭度", "高郁闭度"],
                        ),
                        "class_field": "close_cls",
                    }
                )
                intents.append("郁闭度分级统计")
                if task.parameters.get("canopy_height_threshold") is None:
                    assumptions.append("郁闭度采用探索性默认冠层最低高度2m")
                if task.parameters.get("canopy_closure_thresholds") is None:
                    assumptions.append("郁闭度采用探索性默认分级阈值0.4/0.7（低/中/高），需结合本地树种和物候期复核")
            nodes.append(
                WorkflowNode(
                    id="forest_structure",
                    tool="vegetation_zonal_metrics",
                    depends_on=height_dependencies,
                    inputs={
                        "polygons": "node:forest_vector",
                        "height": height_ref,
                    },
                    arguments=structure_arguments,
                    title="林地平均/最高树高与郁闭度统计",
                )
            )
            intents.extend(["计算林地平均树高", "计算林地最高树高"])
            plan.name = "林地提取与CHM结构分析"
            plan.summary = "自动区分多景光学影像与 LiDAR 高度数据，提取林地并统计平均/最高树高和郁闭度。"
        else:
            height_inputs: dict[str, Any] = {
                "polygons": "node:forest_vector",
                "surface": f"asset:{surface_id}",
            }
            if not input_is_height and dtm_id:
                height_inputs["ground"] = f"asset:{dtm_id}"
            nodes.append(
                WorkflowNode(
                    id="forest_max_height",
                    tool="vector_surface_height_stats",
                    depends_on=["forest_vector"],
                    inputs=height_inputs,
                    arguments={
                        "statistic": "max",
                        "input_is_height": input_is_height,
                        "field": "max_h_m",
                        "minimum_height": task.parameters.get("minimum_height", 0),
                        "auto_height_scale": task.parameters.get("auto_height_scale", True),
                        "all_touched": task.parameters.get("all_touched", True),
                        **{
                            key: task.parameters[key]
                            for key in (
                                "height_scale",
                                "height_offset",
                                "height_unit",
                                "ground_scale",
                                "ground_offset",
                            )
                            if task.parameters.get(key) is not None
                        },
                        "format": "shp",
                    },
                    title="林地最高高度统计",
                )
            )
            intents.append("计算林地最高高度")
            plan.name = "林地提取与最高高度计算"
            plan.summary = "自动识别目录中的光学影像与 LiDAR 高度栅格，提取林地并统计每个林地图斑最高高度。"

        plan.nodes = nodes
        plan.intents = list(dict.fromkeys(intents))
        plan.missing_requirements = []
        plan.tool_requests = []
        height_label = "nDSM/CHM" if input_is_height else "DSM-DTM"
        assumptions.append(
            f"已按目录文件名自动识别 {height_label} 高度数据 "
            f"{Path(next(asset.uri for asset in task.inputs if asset.id == surface_id)).name}"
        )
        if input_is_height and "chm" in prompt:
            assumptions.append("输入 nDSM/CHM 已是相对地面高度栅格，本任务直接作为 CHM 使用，无需再减 DTM")
        plan.assumptions = assumptions

    @staticmethod
    def _accept_default_floor_parameters(task: TaskRequest, plan: WorkflowPlan) -> None:
        """Treat valid exploratory floor defaults as assumptions instead of execution blockers."""
        floor_nodes = [node for node in plan.nodes if node.tool == "building_floor_estimate"]

        def valid(node: WorkflowNode) -> bool:
            try:
                floor_height = float(node.arguments.get("floor_height_m") or 0)
                low_max = int(node.arguments.get("low_max_floors") or 0)
                mid_max = int(node.arguments.get("mid_max_floors") or 0)
            except (TypeError, ValueError):
                return False
            return floor_height > 0 and low_max >= 1 and mid_max > low_max

        valid_nodes = [node for node in floor_nodes if valid(node)]
        if not valid_nodes:
            return
        floor_terms = (
            "floor_height_m",
            "low_max_floors",
            "mid_max_floors",
            "平均层高",
            "楼层分类",
            "低层/多层/高层",
            "高层/多层/低层",
            "分类标准",
        )
        retained = [
            requirement
            for requirement in plan.missing_requirements
            if not any(term in requirement for term in floor_terms)
        ]
        if len(retained) != len(plan.missing_requirements):
            plan.missing_requirements = retained
            node = valid_nodes[0]
            plan.assumptions.append(
                "楼层参数已具有可执行默认值，不再阻断任务："
                f"平均层高 {float(node.arguments['floor_height_m']):g}m、"
                f"低层≤{int(node.arguments['low_max_floors'])}层、"
                f"多层≤{int(node.arguments['mid_max_floors'])}层；该口径属于探索性估算，需结合当地标准复核"
            )

    @staticmethod
    def _accept_executable_default_parameters(task: TaskRequest, plan: WorkflowPlan) -> None:
        """Convert scientifically defensible defaults from blockers into report assumptions."""
        removable_terms: set[str] = set()
        default_notes: list[str] = []
        for node in plan.nodes:
            if node.tool == "vegetation_zonal_metrics":
                metric = str(node.arguments.get("classification_metric", "closure")).lower()
                if metric == "closure":
                    cover = node.arguments.setdefault(
                        "cover_height_threshold",
                        task.parameters.get("canopy_height_threshold", 2.0),
                    )
                    thresholds = node.arguments.get("class_thresholds")
                    if thresholds is None and any(term in task.prompt for term in ("分级", "等级", "出图")):
                        thresholds = task.parameters.get("canopy_closure_thresholds", [0.4, 0.7])
                        node.arguments["class_thresholds"] = thresholds
                        node.arguments.setdefault("class_labels", ["低郁闭度", "中郁闭度", "高郁闭度"])
                        node.arguments.setdefault("class_field", "close_cls")
                    try:
                        valid = float(cover) >= 0
                        if thresholds is not None:
                            valid = (
                                valid
                                and len(thresholds) == 2
                                and 0 <= float(thresholds[0]) < float(thresholds[1]) <= 1
                            )
                    except (TypeError, ValueError):
                        valid = False
                    if valid:
                        removable_terms.update(
                            {
                                "cover_height_threshold",
                                "class_thresholds",
                                "canopy_height_threshold",
                                "canopy_closure_thresholds",
                                "郁闭度分级",
                                "冠层最低高度",
                            }
                        )
                        threshold_text = (
                            f"、分级阈值 {float(thresholds[0]):g}/{float(thresholds[1]):g}"
                            if thresholds is not None
                            else ""
                        )
                        default_notes.append(
                            f"郁闭度采用可执行探索性口径：冠层最低高度 {float(cover):g}m"
                            f"{threshold_text}；结果按本地树种和物候期复核"
                        )
            elif node.tool == "cropland_slope_classify":
                thresholds = node.arguments.setdefault(
                    "slope_thresholds",
                    task.parameters.get("slope_thresholds", [15, 25]),
                )
                try:
                    valid = len(thresholds) == 2 and 0 <= float(thresholds[0]) < float(thresholds[1])
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    removable_terms.update({"slope_thresholds", "坡度阈值", "陡坡耕地"})
                    default_notes.append(
                        f"耕地坡度采用通用三级阈值：<{float(thresholds[0]):g}°、"
                        f"{float(thresholds[0]):g}–{float(thresholds[1]):g}°、>{float(thresholds[1]):g}°"
                    )
            elif node.tool == "raster_height_strata":
                thresholds = node.arguments.setdefault(
                    "height_thresholds",
                    task.parameters.get("vegetation_height_thresholds", [0.5, 3.0]),
                )
                try:
                    valid = len(thresholds) == 2 and 0 <= float(thresholds[0]) < float(thresholds[1])
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    removable_terms.update({"vegetation_height_thresholds", "height_thresholds", "乔木/灌木/草地", "高度分层"})
                    default_notes.append(
                        f"乔灌草采用探索性高度阈值：草地<{float(thresholds[0]):g}m、"
                        f"灌木<{float(thresholds[1]):g}m、乔木≥{float(thresholds[1]):g}m"
                    )

        if removable_terms:
            retained: list[str] = []
            removed: list[str] = []
            for requirement in plan.missing_requirements:
                lowered = requirement.lower()
                if any(term.lower() in lowered for term in removable_terms):
                    removed.append(requirement)
                else:
                    retained.append(requirement)
            if removed:
                plan.missing_requirements = retained
        plan.assumptions.extend(default_notes)

    @staticmethod
    def _preserve_batch_model_artifacts(plan: WorkflowPlan) -> None:
        """Pass every classified raster to vectorization instead of only artifact zero."""
        by_id = {node.id: node for node in plan.nodes}
        for node in plan.nodes:
            if node.tool != "categorical_mask_to_vector":
                continue
            reference = node.inputs.get("input")
            if not isinstance(reference, str) or not reference.startswith("node:") or "#" in reference:
                continue
            source_id = reference.split(":", 1)[1]
            source = by_id.get(source_id)
            if source is not None and source.tool == "model_inference":
                node.inputs["input"] = f"{reference}#artifacts"

    @classmethod
    def _normalize_single_artifact_inputs(cls, plan: WorkflowPlan) -> None:
        """Only batch-aware tools may receive a list from the artifacts selector."""
        batch_aware_tools = {"categorical_mask_to_vector", "cropland_ndvi_classify"}

        def rewrite(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str) and value.startswith("node:") and value.endswith("#artifacts"):
                return value.removesuffix("#artifacts")
            return value

        for node in plan.nodes:
            if node.tool not in batch_aware_tools:
                node.inputs = rewrite(node.inputs)

    @staticmethod
    def _vector_optimization_requested(prompt: str) -> bool:
        lowered = prompt.lower()
        return any(
            word in lowered
            for word in ("矢量优化", "优化工具箱", "轮廓优化", "道格拉斯", "douglas", "加强平滑", "平滑效果", "矢量平滑")
        )

    @classmethod
    def _remove_unsolicited_vector_optimization(cls, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Do not let an LLM add optional, expensive vector optimization without user intent."""
        if task.workflow or cls._vector_optimization_requested(task.prompt):
            return
        optimization_capabilities = {"building_vector_optimization", "vector_optimization"}
        replacements: dict[str, str] = {}
        removed: set[str] = set()
        for node in plan.nodes:
            if node.tool != "model_inference":
                continue
            if str(node.arguments.get("capability") or "") not in optimization_capabilities:
                continue
            source = node.inputs.get("input")
            if isinstance(source, str) and (source.startswith("node:") or source.startswith("asset:")):
                replacements[node.id] = source
                removed.add(node.id)
        if not removed:
            return

        def rewrite(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str) and value.startswith("node:"):
                reference = value.split(":", 1)[1]
                node_id, separator, selector = reference.partition("#")
                if node_id in replacements:
                    replacement = replacements[node_id]
                    if separator and replacement.startswith("node:"):
                        return f"{replacement}#{selector}"
                    return replacement
            return value

        remaining = [node for node in plan.nodes if node.id not in removed]
        valid_ids = {node.id for node in remaining}
        for node in remaining:
            node.inputs = rewrite(node.inputs)
            inferred = {
                value.split(":", 1)[1].partition("#")[0]
                for value in cls._walk_values(node.inputs)
                if isinstance(value, str) and value.startswith("node:")
            }
            node.depends_on = sorted((set(node.depends_on) - removed) & valid_ids | inferred)
        plan.nodes = remaining
        plan.intents = [item for item in plan.intents if "vector_optimization" not in item]
        plan.assumptions.append(
            f"用户未明确要求矢量优化，已移除规划器自行添加的节点：{', '.join(sorted(removed))}"
        )

    @classmethod
    def _separate_unrequested_class_outputs(cls, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Keep different interpreted classes as separate layers unless the user asks to merge them."""
        if task.workflow or "合并" in task.prompt:
            return
        by_id = {node.id: node for node in plan.nodes}
        used_ids = set(by_id)
        removals: set[str] = set()
        replacements: dict[str, list[WorkflowNode]] = {}
        separated: list[str] = []

        for merge in plan.nodes:
            if merge.tool != "vector_merge":
                continue
            values = merge.inputs.get("inputs")
            if values is None:
                values = merge.inputs.get("input")
            if not isinstance(values, list) or len(values) < 2:
                continue
            references = [value for value in values if isinstance(value, str) and value.startswith("node:")]
            sources = [by_id.get(value.split(":", 1)[1].partition("#")[0]) for value in references]
            if len(sources) != len(values) or any(source is None or source.tool != "categorical_mask_to_vector" for source in sources):
                continue
            class_values = {source.arguments.get("class_value") for source in sources if source is not None}
            if len(class_values) < 2:
                continue

            consumers = [
                node
                for node in plan.nodes
                if node.id != merge.id
                and any(
                    isinstance(value, str)
                    and value.startswith(f"node:{merge.id}")
                    for value in cls._walk_values(node.inputs)
                )
            ]
            if any(consumer.tool != "vector_export" for consumer in consumers):
                continue
            consumer_ids = {consumer.id for consumer in consumers}
            if any(
                node.id not in consumer_ids | {merge.id}
                and any(
                    isinstance(value, str)
                    and value.split(":", 1)[1].partition("#")[0] in consumer_ids
                    for value in cls._walk_values(node.inputs)
                    if isinstance(value, str) and value.startswith("node:")
                )
                for node in plan.nodes
            ):
                continue

            removals.add(merge.id)
            removals.update(consumer_ids)
            separated.extend(str(source.arguments.get("class_name") or source.id) for source in sources if source is not None)
            for consumer in consumers:
                exports: list[WorkflowNode] = []
                for source in sources:
                    assert source is not None
                    base = f"{consumer.id}_{source.id}"
                    export_id = base
                    suffix = 2
                    while export_id in used_ids:
                        export_id = f"{base}_{suffix}"
                        suffix += 1
                    used_ids.add(export_id)
                    class_name = str(source.arguments.get("class_name") or source.id)
                    exports.append(
                        WorkflowNode(
                            id=export_id,
                            tool="vector_export",
                            depends_on=[source.id],
                            inputs={"input": f"node:{source.id}"},
                            arguments=dict(consumer.arguments),
                            title=f"分别导出{class_name}矢量",
                        )
                    )
                replacements[consumer.id] = exports

        if not removals:
            return
        rewritten: list[WorkflowNode] = []
        for node in plan.nodes:
            if node.id in replacements:
                rewritten.extend(replacements[node.id])
            elif node.id not in removals:
                rewritten.append(node)
        plan.nodes = rewritten
        plan.assumptions.append(
            f"用户未要求合并不同地物类别，已分别保留并导出：{', '.join(dict.fromkeys(separated))}"
        )

    @staticmethod
    def _normalize_size_classification(plan: WorkflowPlan) -> None:
        automatic_nodes: list[str] = []
        for node in plan.nodes:
            if node.tool != "vector_size_classify" or str(node.arguments.get("measure", "")).lower() != "area":
                continue
            small_max = node.arguments.get("small_max")
            medium_max = node.arguments.get("medium_max")
            if small_max is None and medium_max is None:
                node.arguments.pop("small_max", None)
                node.arguments.pop("medium_max", None)
                node.arguments.setdefault("classification_method", "quantile")
                node.arguments.setdefault("quantiles", [1 / 3, 2 / 3])
                automatic_nodes.append(node.id)
        if not automatic_nodes:
            return
        retained: list[str] = []
        for requirement in plan.missing_requirements:
            lowered = requirement.lower()
            mentions_threshold = any(term in lowered for term in ("small_max", "medium_max", "面积阈值", "分类阈值"))
            is_building_threshold = mentions_threshold and any(
                term in requirement for term in ("建筑", "面积", "尺寸分类节点")
            )
            if not is_building_threshold:
                retained.append(requirement)
        plan.missing_requirements = retained
        plan.assumptions.append(
            f"节点 {', '.join(automatic_nodes)} 未提供建筑面积阈值，按本批面积33%和67%分位数自动分类"
        )

    @staticmethod
    def _enrich_asset_metadata(task: TaskRequest) -> None:
        """Read lightweight metadata that planners need instead of asking the user to confirm it."""
        for asset in task.inputs:
            if asset.crs or asset.kind.value != "raster":
                continue
            path = Path(asset.uri)
            if not path.is_file():
                continue
            try:
                import rasterio
            except ImportError:
                continue
            try:
                with rasterio.open(path) as source:
                    if source.crs:
                        asset.crs = str(source.crs)
                    asset.metadata.setdefault("band_count", source.count)
                    asset.metadata.setdefault("dtypes", list(source.dtypes))
            except (OSError, ValueError, rasterio.errors.RasterioError):
                continue

    @staticmethod
    def _normalize_crs_planning(task: TaskRequest, plan: WorkflowPlan) -> None:
        centerline_nodes = [node for node in plan.nodes if node.tool in {"vector_centerline", "vector_width_analysis"}]
        if not centerline_nodes:
            return

        explicit_working_crs = task.parameters.get("working_crs")
        for node in centerline_nodes:
            guessed = node.arguments.get("working_crs")
            if explicit_working_crs:
                node.arguments["working_crs"] = explicit_working_crs
            elif guessed:
                node.arguments.pop("working_crs", None)
                plan.assumptions.append(
                    f"忽略规划器未获用户确认的 working_crs={guessed}；运行时根据成果 CRS 自动选择局部米制投影"
                )

        verified = [f"{asset.id}={asset.crs}" for asset in task.inputs if asset.crs]
        if not verified:
            return
        confirmation_terms = ("未知", "不明", "确认", "匹配", "unknown", "confirm", "verify")
        crs_terms = ("crs", "坐标系", "投影")
        retained: list[str] = []
        removed: list[str] = []
        for requirement in plan.missing_requirements:
            lowered = requirement.lower()
            if any(term in lowered for term in crs_terms) and any(term in lowered for term in confirmation_terms):
                removed.append(requirement)
            else:
                retained.append(requirement)
        if removed:
            plan.missing_requirements = retained
            plan.assumptions.append(f"已从输入数据读取 CRS（{'、'.join(verified)}），无需人工确认")

    def _expand_categorical_model_outputs(self, task: TaskRequest, plan: WorkflowPlan) -> None:
        """Turn registered categorical-mask model outputs into class-specific vectors."""
        explicit_sources = {
            value.split(":", 1)[1].partition("#")[0]
            for candidate in plan.nodes
            if candidate.tool == "categorical_mask_to_vector"
            for value in self._walk_values(candidate.inputs)
            if isinstance(value, str) and value.startswith("node:")
        }
        used_ids = {node.id for node in plan.nodes}
        replacements: dict[str, str] = {}
        direct_raster_replacements: dict[str, str] = {}
        expanded: list[WorkflowNode] = []
        inserted_ids: set[str] = set()
        for node in plan.nodes:
            if node.tool != "model_inference":
                expanded.append(node)
                continue
            capability = str(node.arguments.get("capability") or "")
            if not capability:
                expanded.append(node)
                continue
            try:
                spec = self.models.select(
                    capability=capability,
                    arch=self.settings.machine_arch,
                    accelerator=str(node.arguments.get("accelerator") or self.settings.accelerator),
                    model_id=str(node.arguments["model_id"]) if node.arguments.get("model_id") else None,
                )
            except LookupError:
                expanded.append(node)
                continue
            class_values = spec.metadata.get("class_values") or {}
            if spec.output_kind.value != "raster" or not class_values:
                expanded.append(node)
                continue
            existing_mask = self._categorical_mask_input(task, node, spec.metadata, plan)
            if existing_mask is not None and node.id in explicit_sources:
                mask_reference, mask_uri = existing_mask
                # DeepSeek may already have added one or more vectorization nodes.
                # Remove the redundant inference node and point every consumer at
                # the existing classified raster. This also covers the aggregate
                # landcover_classification capability, which has no single class value.
                direct_raster_replacements[node.id] = mask_reference
                plan.assumptions.append(
                    f"输入栅格 {mask_uri} 经内容检查为已分类掩膜；跳过模型 {spec.id} 的重复推理"
                )
                continue
            class_config = class_values.get(capability)
            if class_config is None:
                expanded.append(node)
                continue
            if isinstance(class_config, dict):
                class_value = int(class_config["value"])
                class_name = str(class_config.get("name") or capability)
            else:
                class_value = int(class_config)
                class_name = capability
            if existing_mask is not None:
                mask_reference, mask_uri = existing_mask
                node.tool = "categorical_mask_to_vector"
                node.inputs = {"input": mask_reference}
                node.arguments = {
                    "class_value": class_value,
                    "class_name": class_name,
                    "band": int(spec.metadata.get("mask_band", 1)),
                    "merge_adjacent": True,
                    "minimum_pixels": int(node.arguments.get("minimum_pixels", 1)),
                    "format": str(node.arguments.get("vector_format", "gpkg")),
                }
                node.title = f"从已有分类掩膜提取{class_name}矢量"
                node.depends_on = []
                expanded.append(node)
                plan.assumptions.append(
                    f"输入栅格 {mask_uri} 经内容检查为已分类掩膜；跳过模型 {spec.id}，"
                    f"{class_name}使用像元值 {class_value} 矢量化"
                )
                continue
            expanded.append(node)
            if node.id in explicit_sources:
                continue
            vector_id = f"{node.id}_class_{class_value}"
            suffix = 2
            while vector_id in used_ids:
                vector_id = f"{node.id}_class_{class_value}_{suffix}"
                suffix += 1
            used_ids.add(vector_id)
            inserted_ids.add(vector_id)
            expanded.append(
                WorkflowNode(
                    id=vector_id,
                    tool="categorical_mask_to_vector",
                    depends_on=[node.id],
                    inputs={"input": f"node:{node.id}"},
                    arguments={
                        "class_value": class_value,
                        "class_name": class_name,
                        "band": int(spec.metadata.get("mask_band", 1)),
                        "merge_adjacent": True,
                        "minimum_pixels": int(node.arguments.get("minimum_pixels", 1)),
                        "format": str(node.arguments.get("vector_format", "gpkg")),
                    },
                    title=f"从全分类掩膜提取{class_name}矢量",
                )
            )
            replacements[node.id] = vector_id
            plan.assumptions.append(
                f"模型 {spec.id} 输出全分类掩膜；{class_name}使用像元值 {class_value} 矢量化"
            )
        if not replacements and not direct_raster_replacements:
            return

        def rewrite(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str) and value.startswith("node:") and "#" not in value:
                node_id = value.split(":", 1)[1]
                if node_id in direct_raster_replacements:
                    return direct_raster_replacements[node_id]
                if node_id in replacements:
                    return f"node:{replacements[node_id]}"
            return value

        valid_ids = {node.id for node in expanded}
        for node in expanded:
            if node.id in inserted_ids:
                continue
            node.inputs = rewrite(node.inputs)
            inferred = {
                value.split(":", 1)[1].partition("#")[0]
                for value in self._walk_values(node.inputs)
                if isinstance(value, str) and value.startswith("node:")
            }
            node.depends_on = sorted((set(node.depends_on) & valid_ids) | inferred)
        plan.nodes = expanded

    @staticmethod
    def _categorical_mask_input(
        task: TaskRequest,
        node: WorkflowNode,
        metadata: dict[str, Any],
        plan: WorkflowPlan,
    ) -> tuple[str, str] | None:
        """Return an asset reference only when raster content matches the registered class domain."""
        class_values = metadata.get("class_values") or {}
        known_values: set[int] = set()
        for config in class_values.values():
            try:
                known_values.add(int(config["value"] if isinstance(config, dict) else config))
            except (KeyError, TypeError, ValueError):
                continue
        if not known_values:
            return None

        assets = {asset.id: asset for asset in task.inputs}
        nodes = {item.id: item for item in plan.nodes}

        def asset_references(value: Any, visited: set[str] | None = None) -> list[str]:
            seen = visited or set()
            references: list[str] = []
            for item in Planner._walk_values(value):
                if not isinstance(item, str):
                    continue
                if item.startswith("asset:"):
                    references.append(item)
                    continue
                if not item.startswith("node:"):
                    continue
                source_id = item.split(":", 1)[1].partition("#")[0]
                source = nodes.get(source_id)
                if source is None or source.id in seen or source.tool != "inspect_asset":
                    continue
                references.extend(asset_references(source.inputs, seen | {source.id}))
            return references

        references = list(dict.fromkeys(asset_references(node.inputs)))
        for reference in references:
            asset_id = reference.split(":", 1)[1]
            asset = assets.get(asset_id)
            if asset is None or asset.kind.value != "raster":
                continue
            explicitly_classified = bool(
                task.parameters.get("input_is_classified_mask")
                or asset.metadata.get("categorical_mask")
                or asset.metadata.get("is_classified_mask")
            )
            if explicitly_classified:
                return reference, asset.uri
            path = Path(asset.uri)
            if not path.is_file():
                continue
            try:
                import numpy as np
                import rasterio
                from rasterio.enums import Resampling

                with rasterio.open(path) as source:
                    if source.count != 1 or not np.issubdtype(np.dtype(source.dtypes[0]), np.integer):
                        continue
                    scale = min(1.0, 1024.0 / max(source.width, source.height))
                    height = max(1, int(round(source.height * scale)))
                    width = max(1, int(round(source.width * scale)))
                    sample = source.read(
                        1,
                        out_shape=(height, width),
                        masked=True,
                        resampling=Resampling.nearest,
                    )
                values = {int(value) for value in np.unique(sample.compressed())}
            except (OSError, ValueError, TypeError, rasterio.errors.RasterioError):
                continue
            allowed_values = known_values | {0}
            if values and values <= allowed_values and values & known_values:
                return reference, asset.uri
        return None

    @staticmethod
    def _primary_vector(task: TaskRequest) -> str | None:
        vectors = [asset for asset in task.inputs if asset.kind.value == "vector"]
        preferred = [
            asset
            for asset in vectors
            if not any(word in asset.role.lower() for word in ("buffer", "mask", "aoi", "boundary", "缓冲", "范围"))
        ]
        return (preferred or vectors)[0].id if vectors else None

    @staticmethod
    def _mask_vector(task: TaskRequest, primary_id: str | None) -> str | None:
        vectors = [asset for asset in task.inputs if asset.kind.value == "vector" and asset.id != primary_id]
        preferred = [
            asset
            for asset in vectors
            if any(word in f"{asset.id} {asset.role}".lower() for word in ("buffer", "mask", "aoi", "boundary", "缓冲", "范围"))
        ]
        return (preferred or vectors)[0].id if vectors else None

    @staticmethod
    def _aoi_vector(task: TaskRequest) -> str | None:
        vectors = [asset for asset in task.inputs if asset.kind.value == "vector"]
        preferred = [
            asset
            for asset in vectors
            if any(word in f"{asset.id} {asset.role}".lower() for word in ("aoi", "boundary", "parking", "mask", "范围", "停车"))
        ]
        return (preferred or vectors)[0].id if vectors else None

    @staticmethod
    def _asset_by_role(task: TaskRequest, keywords: tuple[str, ...], kinds: set[str] | None = None) -> str | None:
        candidates = [asset for asset in task.inputs if not kinds or asset.kind.value in kinds]
        preferred = [
            asset
            for asset in candidates
            if any(keyword in f"{asset.id} {asset.role}".lower() for keyword in keywords)
        ]
        return preferred[0].id if preferred else None

    @staticmethod
    def _segmentation_asset(task: TaskRequest, capability: str) -> str | None:
        keyword_map = {
            "building_instance_segmentation": ("building", "house", "房屋", "建筑", "rizhao", "日照"),
            "road_segmentation": ("road", "道路"),
            "forest_segmentation": ("forest", "woodland", "林地", "森林", "jiexiu", "介休"),
            "water_body_segmentation": ("water", "river", "水体", "河道", "dongying", "东营"),
            "cultivated_land_segmentation": ("cropland", "farmland", "耕地", "农田"),
            "greenhouse_segmentation": ("greenhouse", "大棚"),
            "color_steel_building_segmentation": ("color_steel", "彩钢房"),
        }
        raster_candidates = [
            asset
            for asset in task.inputs
            if asset.kind.value in {"raster", "directory"}
            and not any(word in f"{asset.id} {asset.role}".lower() for word in ("lidar", "dsm", "dtm", "ndsm", "chm", "dem", "点云", "高程"))
        ]
        keywords = keyword_map.get(capability, ())
        preferred = [asset for asset in raster_candidates if any(word in f"{asset.id} {asset.role}".lower() for word in keywords)]
        if preferred:
            return preferred[0].id
        raster_files = [asset for asset in raster_candidates if asset.kind.value == "raster"]
        return (raster_files or raster_candidates)[0].id if (raster_files or raster_candidates) else None

    @staticmethod
    def _walk_values(value: Any) -> list[Any]:
        if isinstance(value, dict):
            return [leaf for item in value.values() for leaf in Planner._walk_values(item)]
        if isinstance(value, list):
            return [leaf for item in value for leaf in Planner._walk_values(item)]
        return [value]

    @staticmethod
    def _capabilities_from_prompt(prompt: str) -> list[str]:
        rules = [
            (("风力发电", "风机"), "wind_turbine_detection"),
            (("高压线塔", "电力塔"), "utility_tower_detection"),
            (("灯杆", "井盖"), "urban_object_detection"),
            (("建筑物单体", "建筑物数量"), "building_instance_segmentation"),
            (("汽车", "车辆"), "vehicle_detection"),
            (("耕地", "农田"), "cultivated_land_segmentation"),
            (("林地", "森林"), "forest_segmentation"),
            (("河道水体", "提取水体", "东营水体"), "water_body_segmentation"),
            (("火点", "热异常"), "thermal_hotspot_detection"),
            (("土地利用",), "landcover_classification"),
            (("养殖",), "aquaculture_segmentation"),
            (("水质",), "water_quality_retrieval"),
            (("叶面积指数", "lai"), "lai_inversion"),
            (("屋顶", "光伏"), "roof_plane_extraction"),
            (("dem", "土方", "填方", "挖方"), "lidar_earthwork"),
            (("建筑高度", "建筑体量"), "lidar_building_height"),
            (("生物量", "碳储量"), "biomass_estimation"),
            (("生态环境", "生态状态"), "ecological_assessment"),
        ]
        capabilities = [capability for keywords, capability in rules if any(keyword in prompt for keyword in keywords)]
        if re.search(r"(?:提取|预测|识别)[^，,。；;]{0,16}(?:建筑|房屋)", prompt) or ("矢量优化" in prompt and "房屋" in prompt):
            capabilities.append("building_instance_segmentation")
        if re.search(r"(?:提取|预测|识别)[^，,。；;]{0,16}道路", prompt):
            capabilities.append("road_segmentation")
        if "水体" in prompt and any(word in prompt for word in ("提取", "预测", "识别", "解译", "分类")):
            capabilities.append("water_body_segmentation")
        if "大棚" in prompt:
            capabilities.append("greenhouse_segmentation")
        if "彩钢房" in prompt:
            capabilities.append("color_steel_building_segmentation")
        if any(word in prompt for word in ("全分类", "全部类别", "七分类", "7类")):
            capabilities.extend(
                [
                    "building_instance_segmentation",
                    "road_segmentation",
                    "water_body_segmentation",
                    "forest_segmentation",
                    "cultivated_land_segmentation",
                    "greenhouse_segmentation",
                    "color_steel_building_segmentation",
                ]
            )
        if any(word in prompt for word in ("船只", "船舶")):
            capabilities.append("ship_detection_fusion" if "sar" in prompt and any(word in prompt for word in ("光学", "航空")) else "ship_detection")
        if any(word in prompt for word in ("海岸线", "岸线")):
            capabilities.append("shoreline_change" if any(word in prompt for word in ("变化", "对比", "退缩", "侵蚀")) else "coastline_extraction")
        return list(dict.fromkeys(capabilities))

    def _validate_tools(self, plan: WorkflowPlan) -> None:
        pending = {request.id for request in plan.tool_requests}
        unknown = sorted({node.tool for node in plan.nodes if not self.tools.contains(node.tool) and node.tool not in pending})
        if unknown:
            raise PlanningError(f"plan contains unregistered tools: {unknown}")
