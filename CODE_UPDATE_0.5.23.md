# MessageClient 0.5.23 影像中心点缓冲区修复

## 修复的问题

DeepSeek 在“以影像中心点生成 5km 缓冲区，再提取缓冲区内地物”任务中，可能生成：

```text
inspect_asset(GeoTIFF) -> vector_buffer(node:inspect#metrics)
```

`vector_buffer` 只接受矢量，旧版本会把检查结果中的 GeoTIFF 路径交给
GeoPandas，最终报错 `not recognized as being in a supported file format`。

## 本次更新

- 新增 `raster_center_buffer` 原子工具。
- 根据栅格地理范围计算中心点并生成指定半径的米制缓冲区。
- 投影影像直接使用其投影；地理坐标影像自动估算中心点所在局部 UTM。
- 输出缓冲区矢量，并记录原始 CRS、工作 CRS、中心点坐标和缓冲半径。
- 规划器自动识别并修复
  `inspect_asset(栅格) -> vector_buffer` 错误组合。
- 普通矢量缓冲区仍继续使用原来的 `vector_buffer`，不会改变既有任务。

## 验证

- 规划器改写测试通过。
- 使用真实 GeoTIFF（EPSG:32650）执行 5km 中心点缓冲测试通过。
- 输出面积与 `π × 5000²` 的相对误差小于 1%。

## 现场构建

```bash
docker build --pull=false \
  -f Dockerfile.site-job \
  --build-arg BASE_AGENT_IMAGE=192.168.100.41:5005/cangling/rs-analysis-agent:0.5.22-site-job-arm64 \
  -t 192.168.100.41:5005/cangling/rs-analysis-agent:0.5.23-site-job-arm64 \
  .
```
