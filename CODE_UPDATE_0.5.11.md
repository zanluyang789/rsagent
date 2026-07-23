# MessageClient 0.5.11 光学与 nDSM 目录自动分流

修复平台只传入一个目录，目录内同时包含光学影像和 LiDAR 高度栅格时，智能体仍要求用户手工指定
DSM 文件的问题。

- 自动递归发现目录中的 GeoTIFF/IMG/VRT/JP2，并根据文件名识别 `optical`、`lidar_ndsm`、
  `lidar_dsm`、`lidar_dtm` 和 `sar` 角色；
- `N-DSM-all.tif`、`nDSM`、`CHM` 等文件作为已经归一化的高度栅格，自动设置
  `input_is_height=true`，不再错误要求额外 DTM；
- `Tile_9_wgs84.tif` 等普通影像自动作为林地七分类模型输入；
- 混合目录中有多景光学 TIFF 时，新增 `raster_stage_collection` 节点，以符号链接/硬链接建立
  仅包含光学影像的批量输入目录，所有光学影像都会预测，同时避免复制大图和误用 nDSM；
- 光学数据单独在一个纯光学文件夹、nDSM 作为另一个文件或文件夹输入时，模型直接使用该光学文件夹批量预测；
- 林地最高高度任务被规范为“光学影像林地分割 → 类别值4矢量化 → nDSM 分区最大值统计”，
  高度工具使用正确的 `polygons` 和 `surface` 输入参数；
- `.aux.xml`、`.ovr` 等辅助文件不会被识别为独立输入；
- 仅包含多景普通光学 TIFF 的目录仍保持批量输入，不会被拆散，避免影响已有多景建筑/道路提取流程；
- 未识别出明确的光学与高度数据组合时仍会返回 `needs_input`，不会猜测数据用途。

本次现场目录示例会自动绑定：

```text
Tile_9_wgs84.tif  -> optical -> 林地分割
N-DSM-all.tif     -> lidar_ndsm -> 林地最高高度
```
