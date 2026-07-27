# 遥感智能分析 Agent

这是一个 Python 后台服务：从 Kafka 接收自然语言遥感任务，使用 DeepSeek 进行多意图识别、受约束工作流规划和缺失工具开发，调度本地命令、HTTP/Docker 解译模型以及 GIS 原子工具，最后通过 Kafka 返回进度、空间成果和结构化报告。

## 当前版本完成的能力

- Kafka 请求消费、进度回传、结果回传、手动提交 offset、SQLite 任务去重。
- DeepSeek OpenAI 兼容接口；没有 API Key 时使用可测试的规则规划器。
- 类型化工具注册和 DAG 执行。现有工具不足时，DeepSeek 可提出 `tool_requests`，生成开发计划、源码和测试，通过隔离验证后动态注册并重新规划任务。
- command、HTTP、`docker_job`、`docker_service` 四种模型适配器；按 capability、CPU/CUDA/NPU、x86_64/aarch64 和优先级选择模型。
- 智能体容器可通过 Docker Socket 自动拉起、检查、复用后台推理服务，也可运行一次性模型容器。
- 矢量平滑、合并、面积筛选、缓冲套合、面积字段、拓扑修复、重投影、数量/面积统计、停车利用率。
- 支持直接按带 CRS 影像的地理中心点生成米制缓冲区；如果 DeepSeek 错把
  `inspect_asset` 的栅格检查结果传给 `vector_buffer`，规划收尾阶段会自动改写为
  `raster_center_buffer`，避免把 GeoTIFF 当成矢量文件读取。
- NDVI 分块计算及 `<0.2`、`0.2–0.5`、`>0.5` 分级统计。
- 耕地坡度/NDVI 任务会自动区分多景 Tile、地面 DEM/DTM、nDSM 和预计算 NDVI：七分类模型只接收
  光学 Tile；坡度优先使用地面 DEM/DTM，并按 `<15°`、`15–25°`、`>25°` 输出分级 Shapefile 和面积；
  NDVI 只在提取出的耕地范围内按 `<0.2`、`0.2–0.5`、`>0.5` 统计长势并输出 Shapefile。
- 耕地坡度优先使用 DEM/DTM；只有 DSM 时自动采用降级策略，默认执行约10m、2次地表均值平滑后
  计算近似坡度，并在 `slope_src`、指标、成果标题和报告中标记“DSM估算”。同时输出平滑后的 DSM
  便于复核；该结果仅用于探索性筛查。nDSM/CHM 不包含地形趋势，仍不会用于坡度估算。
- 未上传预计算 NDVI 时，可从单景或多景多光谱 Tile 批量计算；红光/近红外优先读取波段描述和颜色
  解释自动识别，无法可靠识别时才要求 `red_band`/`nir_band`。预计算 NDVI 支持标准 `[-1,1]` 值域、
  栅格 Scale/Offset 以及常见 `DN×0.0001` 整数编码，换算依据写入报告。
- 七分类模型支持一次输入多景影像；模型返回的全部分类 TIFF 会逐景完成建筑、道路等按值矢量化，再汇总并分别导出带 `source` 影像来源字段的完整矢量成果。
- 单目录两个 TIFF 可自动检查覆盖范围是否相交，输出相交区矢量、面积及相对双方的覆盖比例。
- 同一输入目录同时包含光学影像和 `nDSM/CHM/DSM/DTM` 时，会按文件名自动识别数据角色；例如
  `Tile_9_wgs84.tif` 用于林地解译，`N-DSM-all.tif` 直接作为归一化高度栅格统计林地最高高度，
  `.aux.xml` 和 `.ovr` 辅助文件不会被当作输入影像。
- 混合目录内有多景光学影像时，会建立只包含这些光学影像的轻量输入目录并全部送入解译模型，
  不会只处理第一景，也不会把 nDSM 误送入七分类模型；光学影像单独位于一个文件夹时则直接批量使用该目录。
- 建筑、林地等 `N-DSM/CHM` 高度统计若遇到无 Scale/Offset/Unit 的 `uint8` 0–255 编码，会按分米自动换算为米
  （`高度(m)=DN×0.1`，例如 `220→22.0m`），并把推断条件和换算依据写入报告；可用
  `height_scale`、`height_offset` 显式覆盖。
- 高度分区统计会先裁到高度栅格范围，并默认使用 `all_touched` 覆盖小图斑，减少小建筑和边缘图斑漏算。
- 建筑楼层反演未提供业务口径时采用可执行的探索性默认值：平均层高3m、低层≤3层、
  多层≤9层、高层>9层；默认值写入报告但不再触发 `needs_input`。混合目录中的批量建筑模型
  只接收已识别的光学影像，自动排除 nDSM/DSM/DTM。
- 参数缺失采用分层协商策略：郁闭度默认使用2m冠层最低高度和0.4/0.7分级阈值，耕地坡度默认
  使用15°/25°，乔灌草默认使用0.5m/3m；作物株高长势和建筑面积大中小在没有业务阈值时
  按本批数据33%/67%分位数自适应分级。默认值和换算依据会写入报告但不阻断执行；洪水设计
  水位、土方基准面、船只固定尺寸口径等无法从数据可靠推定的关键参数仍会返回 `needs_input`。
- 多景光学影像汇集优先使用符号链接或硬链接；平台禁止链接或输入、输出处于不同挂载点时，
  自动复制选中的光学影像和附属文件继续执行，并在报告中记录额外磁盘占用提示。
- 楼层反演会保留 nDSM 无有效高度的建筑并标记 `floors=0`、`floor_cls=无有效高度`；
  高层、多层、低层占比仅按具有有效高度的建筑计算，避免空值中断整个长时间任务。
- 每个成功节点会在输出目录写入 `.agent-checkpoints`；同一输出目录、输入和参数再次运行时自动
  从失败节点后续跑。设置 `AGENT_RESUME_ENABLED=false` 或任务参数 `resume=false` 可强制重算。
- 对检查点功能上线前的旧任务，只要输出目录中的确定性中间成果完整可读且不早于当前源数据，
  也可直接恢复；恢复不依赖可能被后续任务覆盖的 `error.log` 或临时影像目录。
- 面积计算默认使用 `ESRI:102025`（Asia North Albers Equal Area Conic），也可通过 `area_crs` 覆盖。
- 解译成果统计、面积占比、船只尺寸分类、建筑体量、屋顶光伏潜力等领域工具。
- 每次成功任务输出 `report.json`、`report.md`、空间成果和错误/模型日志。

模型本身不在本项目中。城市目标、船舶、耕地、火点、土地利用、水质、海岸线、LiDAR、屋顶等能力需要在 `config/models.json` 注册你的模型。

## 运行架构

```text
Kafka request
  -> 任务协议归一化
  -> DeepSeek/规则多意图规划
  -> 前置条件与工具完备性检查
       -> 缺工具：生成开发计划/源码/unittest
       -> 静态策略扫描
       -> 隔离 Docker 测试
       -> 通过后注册工具并二次规划
  -> DAG 执行器
       -> GeoPandas/Rasterio 原子工具
       -> command 模型（本机、CUDA、NPU）
       -> HTTP 模型服务
       -> docker run --rm 一次性模型
       -> 自动启动/复用常驻模型容器
  -> 结构化指标与报告
  -> Kafka progress/result
```

## 快速开始

Windows 本地开发：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[geo,test]"
Copy-Item .env.example .env
.\.venv\Scripts\python.exe main.py --print-config
.\.venv\Scripts\python.exe main.py --once examples\vector_smooth_task.json
.\.venv\Scripts\python.exe -m pytest
```

Kafka 服务：

```powershell
$env:KAFKA_BOOTSTRAP_SERVERS="192.168.1.10:9092"
$env:DEEPSEEK_API_KEY="your-key"
$env:MODEL_REGISTRY_PATH="config/models.json"
.\.venv\Scripts\python.exe main.py
```

Docker：

```bash
cp .env.example .env
# 编辑 .env，把 DATA_HOST_DIR、MODEL_HOST_DIR、DOCKER_GID 改为部署机真实值
mkdir -p /srv/rs-analysis/data /srv/rs-analysis/models
docker compose build
docker compose up -d
```

`DATA_HOST_DIR` 和 `MODEL_HOST_DIR` 必须是 Docker 主机绝对路径。智能体和它启动的模型容器使用相同挂载，因此 Kafka 任务中的 `/data/...` 路径在各容器中保持一致。

ARM64 构建：

```bash
docker buildx build --platform linux/arm64 -t 192.168.100.41:5005/cangling/rs-analysis-agent:0.5.22-arm64 --load .
```

Agent 主程序本身只依赖通用 CPU 库。NPU 厂商运行时通常和设备、驱动强绑定，推荐以下三种接法：

1. `docker_service`：由 Agent 自动执行后台 `docker run -d`、等待健康检查并通过 HTTP 调用，适合高频模型。
2. `docker_job`：每个任务执行一次 `docker run --rm`，适合 LiDAR、变化检测等耗时批处理。
3. `http`：模型由外部平台管理，Agent 只调用服务地址。

设置 `AGENT_ACCELERATOR=npu` 会只选择声明支持 NPU 的模型；`auto` 的选择顺序为 NPU、CUDA、CPU，并同时检查当前机器架构。

### 平台工具箱 JOB 模式

除常驻 Kafka 消费者外，Agent 也兼容平台按任务执行一次 `docker run` 的工具箱方式。设置
`AGENT_RUN_MODE=platform_job` 后，主程序直接从平台注入的全局环境变量构造任务，完成后通过
`KAFKA_TOPIC` 回传进度和结果并退出，不需要 `KAFKA_REQUEST_TOPIC`。

| 平台变量 | 用途 |
|---|---|
| `AGENT_PROMPT` | 用户输入的自然语言遥感任务，必填 |
| `DATA_INPUT_DIR1`、`DATA_INPUT_DIR2`… | 平台输入文件或目录，可多个 |
| `DATA_OUTPUT_DIR` | 本次任务输出目录 |
| `KAFKA_SERVER_IP_PORT` | Kafka Broker，兼容旧平台变量名 |
| `KAFKA_TOPIC` | 进度和结果回传 Topic |
| `KAFKA_TASK_ID` | Kafka 消息关联任务号 |
| `AI_TASK_ID`、`YC_TASK_ID`、`YC_PROJECT_ID` | 平台业务标识，会写入任务参数 |
| `AGENT_PARAMETERS_JSON` | 可选 JSON 业务参数 |

`AGENT_RUN_MODE=auto` 时，如果同时检测到平台任务号和 `DATA_INPUT*`/`DATA_OUTPUT_DIR`，会自动进入
JOB 模式；设置为 `kafka` 可强制作为常驻消费者运行。

已有完整 Agent 镜像时，可用代码覆盖镜像快速生成工具箱版本，不会重新安装系统和 Python 依赖：

```bash
docker build --pull=false -f Dockerfile.code \
  --build-arg BASE_AGENT_IMAGE=rs-analysis-agent:0.4.0-arm64 \
  -t 192.168.100.41:5005/cangling/rs-analysis-agent:0.5.22-platform-job-arm64 .
```

如果平台不会传 `--env-file`，使用现场专用 Dockerfile，把固定的 DeepSeek、Kafka 和路径配置直接写入镜像：

```bash
docker build --pull=false -f Dockerfile.site-job \
  --build-arg BASE_AGENT_IMAGE=rs-analysis-agent:0.4.0-arm64 \
  -t 192.168.100.41:5005/cangling/rs-analysis-agent:0.5.22-site-job-arm64 .
```

平台仍须按任务注入 `AGENT_PROMPT`、`KAFKA_TASK_ID`、`DATA_INPUT_DIR*` 和 `DATA_OUTPUT_DIR`，固定配置可由同名环境变量覆盖。

## Kafka 消息协议

默认主题：

| 用途 | 环境变量 | 默认主题 |
|---|---|---|
| 请求 | `KAFKA_REQUEST_TOPIC` | `rs.analysis.request` |
| 进度 | `KAFKA_PROGRESS_TOPIC` | `rs.analysis.progress` |
| 结果 | `KAFKA_RESULT_TOPIC` | `rs.analysis.result` |

请求示例：

```json
{
  "messageType": "analysis_task",
  "taskId": "task-20260713-001",
  "messageContent": {
    "prompt": "去除400平米以下建筑图斑并增加面积字段",
    "inputs": [
      {
        "id": "building",
        "uri": "/data/input/building.shp",
        "role": "building",
        "kind": "vector",
        "crs": "EPSG:4326"
      }
    ],
    "parameters": {
      "min_area": 400
    },
    "outputDir": "/data/output/task-20260713-001"
  }
}
```

兼容现有 `messageType/taskId/messageKey/messageContent` 格式，也会把旧消息中的 `DATA_INPUT_DIR1` 等路径自动转成输入资产。

进度消息继续使用旧系统字段：

```json
{
  "messageType": "progress",
  "taskId": "task-20260713-001",
  "messageContent": {
    "progress": 50,
    "runningStatus": "running",
    "runningInfo": "模型推理：vehicle_detection",
    "success": 0,
    "nodeId": "n1"
  }
}
```

结果消息的 `messageContent.status` 为 `completed`、`failed` 或 `needs_input`。其中包含完整工作流、指标、告警和成果 URI。可解释的通用阈值会采用默认值或本批数据分位数并写入假设；`needs_input` 只用于缺少必要数据、停车容量、船长固定口径、土方基准面、设计洪水位、太阳辐照等无法可靠推定的条件。

## 接入你的解译模型

复制示例注册表：

```powershell
Copy-Item config\models.example.json config\models.json
```

常驻 Docker 推理服务示例：

```json
{
  "id": "vehicle-npu-v2",
  "title": "车辆检测 NPU v2",
  "capabilities": ["vehicle_detection"],
  "runtime": "docker_service",
  "image": "registry.example.com/vehicle-npu:v2",
  "container_name": "rs-vehicle-npu-v2",
  "docker_command": ["python", "/app/server.py", "--port", "8080"],
  "docker_args": ["--device=/dev/your-npu0"],
  "endpoint": "http://rs-vehicle-npu-v2:8080/infer",
  "healthcheck_url": "http://rs-vehicle-npu-v2:8080/health",
  "network": "rs-analysis-net",
  "container_environment": {"MODEL_PATH": "/models/vehicle/model.om"},
  "platforms": ["aarch64"],
  "accelerators": ["npu"],
  "priority": 200,
  "output_kind": "vector"
}
```

`docker_service` 行为：

1. 检查 `container_name` 是否存在。
2. 只复用带 `rs.agent.managed=true` 标签的容器；外部容器应使用 `runtime: "http"`，除非显式设置 `adopt_existing: true`。
3. 配置哈希变化时默认拒绝混用；设置 `recreate_on_change: true` 才会替换旧容器。
4. 不存在时按 `pull_policy` 拉取镜像并启动，加入 `rs-analysis-net`。
5. 等待 `healthcheck_url` 成功后发送推理请求。

一次性容器使用 `runtime: "docker_job"`，将参数放在 `docker_command` 中。完整的常驻服务、Ascend NPU 和 LiDAR job 示例见 `config/models.example.json`。

command 和 Docker 模式始终使用参数数组，不经过 shell。占位符包括：

- `{task_id}`、`{output_dir}`
- `{input:input}` 或 `{input:optical}` 等节点输入名
- `{param:threshold}` 等任务参数

HTTP 模式收到：

```json
{
  "taskId": "...",
  "modelId": "...",
  "inputs": {"input": "/data/input.tif"},
  "parameters": {"threshold": 0.45},
  "outputDir": "/data/output/.../n1/model-id"
}
```

HTTP 服务应返回与下面一致的结构：

```json
{
  "success": true,
  "artifacts": [
    {"id": "detections", "uri": "/data/output/detections.gpkg", "kind": "vector"}
  ],
  "metrics": {"feature_count": 286},
  "warnings": [],
  "details": {"model_version": "v2", "threshold": 0.45}
}
```

建议解译模型输出 GeoPackage 而不是 Shapefile：字段名、编码和单文件传输更稳定。检测/分割成果至少保留 `class_name`、`confidence`、`model_id`、`source_image` 字段，便于统计、去重和审计。

## 已约定的模型 capability

- 城市：`wind_turbine_detection`、`utility_tower_detection`、`urban_object_detection`、`building_instance_segmentation`、`vehicle_detection`
- 海洋：`ship_detection`、`ship_detection_fusion`、`aquaculture_segmentation`、`coastline_extraction`、`shoreline_change`
- 农业/生态：`cultivated_land_segmentation`、`landcover_classification`、`water_quality_retrieval`、`biomass_estimation`、`ecological_assessment`
- 应急：`thermal_hotspot_detection`
- LiDAR/能源：`lidar_earthwork`、`lidar_building_height`、`roof_plane_extraction`

可以在一个模型上声明多个 capability，也可以给同一个 capability 注册 CPU、CUDA、NPU 多个版本，由调度器自动选择。

## 自动开发缺失工具

当 DeepSeek 判断已注册工具无法完成某个确定性处理算法时，规划结果会包含：

```json
{
  "tool_requests": [
    {
      "id": "generated.custom_spectral_index",
      "title": "自定义光谱指数",
      "description": "按业务公式生成指数栅格",
      "reason": "现有 NDVI 工具不支持该公式",
      "input_kinds": ["raster"],
      "output_kinds": ["raster"],
      "parameters": {"band_a": "int", "band_b": "int"},
      "acceptance_tests": ["合成栅格公式结果正确", "波段越界时报错"]
    }
  ]
}
```

自动开发流程为：生成开发计划 → 生成 `tool_impl.py` 和 `test_tool.py` → AST 策略扫描 → Docker 内执行 `unittest` → 按源码哈希版本化 → 注册工具 → 重新规划原任务。

生成工具的目录结构：

```text
/data/generated-tools/generated_custom_spectral_index/<hash>/
  development-plan.json
  tool_impl.py
  test_tool.py
  test.log
  manifest.json
```

这些文件会作为任务成果进入报告。未经测试的 staging 目录不会注册。

## 显式工作流与安全边界

上游系统也可以直接在 `messageContent.workflow` 传入 DAG。节点输入引用：

- `asset:building`：上传资产
- `node:n1`：节点 n1 的第一个成果
- `node:n1#metrics`：节点 n1 的指标
- `node:n1#artifact:1`：节点 n1 的第二个成果，索引从 0 开始

生成代码不会在 Agent 进程内导入或执行。生成工具容器默认：`--network none`、只读根文件系统、`--cap-drop ALL`、`no-new-privileges`、PID/CPU/内存限额；共享输入目录只读，仅当前任务输出目录可写，Docker Socket 不会传入子容器。源码还会拒绝进程启动、网络、动态代码执行和删除文件相关 API。

需要注意：把 `/var/run/docker.sock` 挂入 Agent 等同于授予 Agent 管理宿主 Docker 的高权限。生产环境应使用独立节点、最小权限镜像注册表和专用数据目录；如果安全策略不允许 Docker Socket，应关闭 `AGENT_DOCKER_ENABLED`，把模型交给外部平台管理并使用 `runtime: "http"`。

## 科学计算约束

- NDVI 必须明确红光与近红外波段。
- CGCS2000 三度带必须明确中央经线或目标 EPSG/WKT。
- 面积必须在投影坐标中计算；地理坐标会尝试估算局部 UTM，并写入告警。
- 停车利用率需要车位容量或车位检测结果，仅有汽车数不够。
- 船只大中小分类需要业务方确定船长阈值。
- 土方量需要设计/基准表面，或明确基底拟合方法。
- 200 W/m² 只能换算装机容量；年度发电量还需要辐照/气象数据和性能系数。
- 水质、生物量等定量反演需要现场样本或区域标定；没有标定时只输出相对等级并明确告警。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试包括消息兼容、规则规划、显式 DAG、矢量多步骤链、缓冲套合、真实 GeoTIFF NDVI、生成源码安全策略、缺失工具规划和 Docker 命令/常驻服务编排。

## 介休/东营五类任务（0.3.0）

本版本新增五条可确定执行的组合工作流，消息样例见 `examples/five_workflows.json`：

1. 建筑物提取后按实际占地面积分为大、中、小三类，写入 `size_cls` 和 `area_m2` 字段，输出 Shapefile、完整 Shapefile ZIP 包及分组统计。业务方可通过 `building_size_thresholds: [小型上限, 中型上限]` 指定平方米阈值；未给阈值时按本批建筑面积33%/67%分位数自适应分类，并在报告中记录实际阈值。
2. 将影像文件夹内的 GeoTIFF/IMG/VRT/JP2 逐一套 ROI 裁剪，再把裁剪目录交给建筑解译模型。ROI 可作为 `role: roi` 资产显式上传；省略时目录内必须恰好有一个 shp/gpkg/geojson。
3. 以光学影像像元网格为基准，计算光学、SAR、LiDAR 的共同空间交集，生成严格对应的 1024×1024 切片、GeoPackage 空间索引和 JSON 入库清单。LiDAR DSM/DEM GeoTIFF 可直接处理；LAS/LAZ 会优先调度 capability 为 `multimodal_overlap_tiling` 的 PDAL `docker_job`，Agent 镜像本身无需增加依赖。
4. 建筑提取后优先调度 capability 为 `building_density_render` 的外部工具箱；未注册时使用内置高斯核密度渲染，输出密度数值和 RGBA GeoTIFF。
5. 建筑提取后优先调度 capability 为 `building_vector_optimization` 的外部工具箱；未注册时使用内置几何修复和平滑，再统一导出 Shapefile ZIP。

若业务要求必须使用指定外部工具箱，在参数中传 `require_external_toolbox: true`。对应 capability 未注册时会返回 `needs_input`，避免静默改用内置算法。外部容器注册模板已经加入 `config/models.example.json`。

切片入库接口通过以下环境变量设置：

```dotenv
SYSTEM_INGEST_ENDPOINT=http://your-system/api/datasets/import
SYSTEM_INGEST_TOKEN=optional-bearer-token
```

未配置入库地址时，切片任务会停在 `needs_input`，但已生成的切片、索引和 manifest 仍在结果中，补充地址后可以重试入库。

### 不重建现有镜像的代码升级

`docker-compose.code.yml` 将新版 Python 源码只读挂载到现有容器。把补丁覆盖到 MessageClient 目录后，在 Linux 主机执行：

```bash
AGENT_IMAGE=rs-analysis-agent:0.4.0-arm64 \
docker compose -f docker-compose.yml -f docker-compose.code.yml \
  up -d --no-build --force-recreate rs-agent
```

该方式复用已经构建好的镜像及其中的 GIS 依赖，只替换 `/app/agent` 和 `/app/main.py`。模型和工具箱仍按 `models.json` 由 Agent 启动为额外 `docker_service` 或 `docker_job`。

## 水文与 LiDAR 生态扩展（0.4.0）

`examples/extended_scenarios.json` 给出了本轮 15 个场景的完整消息。新增组合包括：河道水体解译→中心线→宽度→边界；道路面中心线；水质反演→最差位置点；建筑/林地解译→LiDAR 分区高度；林地/水体/房屋多地区矢量优化；CHM、树高、郁闭度；耕地坡度；作物株高；乔灌草高度分层；50 年一遇淹没与受影响房屋；建筑楼层反演。

内置工具只负责可确定计算：DSM-DTM、栅格骨架、坡度、分区统计、阈值分类、空间叠加和字段计算。林地/水体/耕地解译、LAI、生物量、点云 CHM/DEM 和水动力模型通过 `models.json` capability 调度。相关注册模板见 `config/models.example.json`。

以下输入缺失时仍返回 `needs_input`：

- 水质指标高值/低值哪个更差，以及反演校准模型；
- DSM 对应的 DTM，或明确输入是 nDSM/CHM；
- 生物量字段、单位、区域标定和碳转换系数；
- 50 年一遇设计洪水位或水文/水动力模型。

郁闭度、耕地坡度、乔灌草和楼层采用可执行的探索性默认值；作物长势采用本批分位数相对分级。
如果任务参数提供了业务阈值，则始终优先使用业务值。所有默认值和自适应阈值都会写入报告，正式
成果仍应结合当地树种、作物物候和业务标准复核。

河道中心线采用栅格骨架近似，复杂分汊、急弯和窄河段应人工复核。给定水位的 DEM 连通淹没是静态筛查方法，不替代正式二维水动力模拟。
