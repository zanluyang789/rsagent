#!/usr/bin/env bash
set -Eeuo pipefail

notify() {
    python /workspace/send_kafka_msg.py "$1" "$2" "$3" || true
}

on_error() {
    local exit_code=$?
    notify 100 "failed" "海岸带变化检测失败，退出码：${exit_code}"
    exit "${exit_code}"
}
trap on_error ERR

echo "海岸带变化检测算法启动"
echo "DATA_INPUT_DIR1=${DATA_INPUT_DIR1:-}"
echo "DATA_INPUT_DIR2=${DATA_INPUT_DIR2:-}"
echo "DATA_INPUT_DIR3=${DATA_INPUT_DIR3:-}"
echo "DATA_OUTPUT_DIR=${DATA_OUTPUT_DIR:-}"

: "${DATA_INPUT_DIR1:?DATA_INPUT_DIR1 未设置}"
: "${DATA_INPUT_DIR2:?DATA_INPUT_DIR2 未设置}"
: "${DATA_OUTPUT_DIR:?DATA_OUTPUT_DIR 未设置}"

[[ -f "${DATA_INPUT_DIR1}" ]] || { echo "文件不存在：${DATA_INPUT_DIR1}"; exit 2; }
[[ -f "${DATA_INPUT_DIR2}" ]] || { echo "文件不存在：${DATA_INPUT_DIR2}"; exit 2; }
if [[ -n "${DATA_INPUT_DIR3:-}" ]]; then
    [[ -f "${DATA_INPUT_DIR3}" ]] || { echo "文件不存在：${DATA_INPUT_DIR3}"; exit 2; }
fi
mkdir -p "${DATA_OUTPUT_DIR}"

if [[ -n "${VECTOR_WKT:-}" && "${VECTOR_WKT}" != "None" && "${VECTOR_WKT}" != "none" ]]; then
    shp_output_dir="${DATA_OUTPUT_DIR}/vector_shp"
    mkdir -p "${shp_output_dir}"
    python /workspace/wkt2shp.py "${VECTOR_WKT}" "${shp_output_dir}"
    DATA_INPUT_DIR3="${shp_output_dir}/output.shp"
fi

notify 10 "running" "步骤1：开始影像配准"
cd /workspace
python step-1-PeiZhun.py \
    --DATA_INPUT_DIR1 "${DATA_INPUT_DIR1}" \
    --DATA_INPUT_DIR2 "${DATA_INPUT_DIR2}" \
    --DATA_INPUT_DIR3 "${DATA_INPUT_DIR3:-}" \
    --DATA_OUTPUT_DIR "${DATA_OUTPUT_DIR}"

notify 30 "running" "步骤2：提取交集区域"
python step-2-JiaoJiQuYuTiQu.py \
    --DATA_INPUT_DIR1 "${DATA_INPUT_DIR1}" \
    --DATA_INPUT_DIR2 "${DATA_INPUT_DIR2}" \
    --DATA_INPUT_DIR3 "${DATA_INPUT_DIR3:-}" \
    --DATA_OUTPUT_DIR "${DATA_OUTPUT_DIR}"

notify 50 "running" "步骤3：ChangeDINO 模型推理"
cd /workspace/model_1_ChangeDINO_CoastCD
python inference_large_img_new.py \
    --DATA_INPUT_DIR1 "${DATA_INPUT_DIR1}" \
    --DATA_INPUT_DIR2 "${DATA_INPUT_DIR2}" \
    --DATA_INPUT_DIR3 "${DATA_INPUT_DIR3:-}" \
    --DATA_OUTPUT_DIR "${DATA_OUTPUT_DIR}"

notify 85 "running" "步骤4：执行后处理"
cd /workspace
python step-4-HouChuLi.py \
    --DATA_INPUT_DIR1 "${DATA_INPUT_DIR1}" \
    --DATA_INPUT_DIR2 "${DATA_INPUT_DIR2}" \
    --DATA_INPUT_DIR3 "${DATA_INPUT_DIR3:-}" \
    --DATA_OUTPUT_DIR "${DATA_OUTPUT_DIR}"

trap - ERR
notify 100 "completed" "海岸带变化分析完成"
