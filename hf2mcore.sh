#!/bin/bash
# HF -> Megatron 转换：使用 TP=1, PP=1 匹配训练配置
set -e
export MEGATRON_PATCH_PATH="/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Pai-Megatron-Patch"

source /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/.venv/bin/activate

export PYTHONPATH="${MEGATRON_PATCH_PATH}:/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM:${PYTHONPATH}"

cd ${MEGATRON_PATCH_PATH}/toolkits/distributed_checkpoints_convertor

# 关键：通过环境变量覆盖默认的并行配置
export MODEL_PARALLEL_ARGS="--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1"

# HF -> Megatron（bf16，用GPU，TP=1 PP=1）
bash scripts/qwen3/run_8xH20.sh \
4B \
/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-4B-Instruct-2507 \
/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-4B-Instruct-mcore \
false \
true \
bf16 \
--debug 

echo "==================================="
echo "✅ HF -> Megatron 转换完成！"
echo "并行配置：TP=1, PP=1"
echo "===================================" 

cd -