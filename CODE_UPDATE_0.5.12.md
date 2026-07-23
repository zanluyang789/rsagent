# MessageClient 0.5.12 模型子 Pod 数据挂载修复

修复七分类 Kubernetes Job 已成功启动，但读取 `/41/bao1/...` 光学影像时报告
`image_input_dir: 输入路径不存在` 的问题。

- 七分类模型 Job 增加宿主机 `/home/192.168.200.41/bao1` 到容器 `/41/bao1` 的挂载；
- 矢量优化模型同步增加该挂载，支持直接处理 `/41/bao1` 下的用户矢量；
- 保留 `/home/192.168.200.41/share` 到 `/41/share` 的原有挂载，用于模型输出和任务报告；
- Kubernetes Job 提交前检查 `DATA_INPUT_DIR*`、`DATA_OUTPUT_DIR`、`PATH_OUTPUT` 和
  `PATH_WORKING` 是否位于已声明挂载内；
- 路径未覆盖时不再等待模型容器失败，而是直接报告具体变量、路径和当前可见挂载。

现场已确认原错误不是 NPU 或调度失败：模型 Pod 已启动并完成权重加载，失败原因为输入路径在子 Pod
内不可见。
