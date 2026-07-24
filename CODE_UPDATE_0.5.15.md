# MessageClient 0.5.15 楼层默认值与多景光学分流

修复建筑楼层任务在已经填入默认参数后，仍把“请确认默认值”放入 `missing_requirements`，
导致执行器直接返回 `needs_input`、所有节点均未执行的问题。

## 楼层参数

用户没有提供楼层业务口径时，采用探索性默认值：

```text
平均层高：3.0m
低层：≤3层
多层：4–9层
高层：>9层
```

默认值会作为 assumption/warning 写入报告并提示按当地标准复核，但不再阻断任务。用户通过
`floor_height_m`、`low_max_floors`、`mid_max_floors` 提供的参数仍具有最高优先级。

## 混合目录分流

修复 DeepSeek 生成的 `raster_stage_collection` 引用整个混合目录，可能把 nDSM 也送入七分类
模型的问题。

对于“多景光学 + nDSM/DSM/DTM”建筑高度或楼层任务，规划器固定生成：

```text
只汇集已识别的光学影像
→ 建筑分类模型
→ 类别值1矢量化
→ nDSM建筑平均/最高高度
→ 可选楼层反演与高多低层统计
```

nDSM/DSM/DTM 只参与高度计算，不进入光学解译模型。
