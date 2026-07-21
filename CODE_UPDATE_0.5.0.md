# MessageClient 0.5.0 现场全分类模型接入

本版本把现场 `v1.5.9-clieseg` 模型注册为 Ascend Kubernetes Job，并支持从模型输出的单波段分类掩膜按值生成矢量。

## 分类约定

- 1：建筑
- 2：道路
- 3：水体
- 4：林地
- 5：耕地
- 6：大棚
- 7：彩钢房

模型对同一输入和同一任务只运行一次；用户同时请求多个类别时，后续类别复用同一张掩膜。

## Kubernetes 权限

现场 Agent 使用 `ars-theme/default` ServiceAccount。应用命名空间级最小权限：

```bash
kubectl apply -f deploy/rs-agent-kubernetes-rbac.yaml
kubectl auth can-i create jobs.batch \
  -n ars-theme \
  --as=system:serviceaccount:ars-theme:default
```

第二条命令必须返回 `yes`。

## 模型 Job 资源

- 镜像：`192.168.100.41:5005/cangling/mindie-gdal-mmdet-mmseg-sam3:v1.5.9-clieseg`
- Ascend 910：1 张
- CPU：16
- 内存：32Gi
- 临时存储：50Gi
- 节点选择：`gpu.type=node42`
- 共享数据：宿主机 `/home/192.168.200.41/share` 挂载至 `/41/share`
- 输出发现：`out_single/*.tif`

## 处理链

```text
自然语言意图
→ Kubernetes 全分类模型 Job
→ out_single/<影像名>.tif
→ 按类别值矢量化
→ 面积/数量/中心线/矢量优化等后处理
→ Kafka 结果与报告
```

分类掩膜是语义分割成果。建筑、大棚和彩钢房按连通区域矢量化时，相互接触的目标可能合并，因此图斑数量不等同于实例检测数量。
