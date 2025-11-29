#!/bin/bash
# Megatron -> HF 转换：使用 TP=1, PP=1 匹配训练配置
set -e
export MEGATRON_PATCH_PATH="/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Pai-Megatron-Patch"

source /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/.venv/bin/activate

export PYTHONPATH="${MEGATRON_PATCH_PATH}:/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM:${PYTHONPATH}"

cd ${MEGATRON_PATCH_PATH}/toolkits/distributed_checkpoints_convertor

# 关键：通过环境变量覆盖默认的并行配置
export MODEL_PARALLEL_ARGS="--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1"

# Megatron -> HF（bf16，用GPU，TP=1 PP=1）
bash scripts/qwen3/run_8xH20.sh \
0.6B \
/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM/checkpoints_smoke_test/log/2025.11.27-16.19.30_qwen3-cpt-1124-v1-qwen3-0.6b-cpt-q16-kv8-bf16-mp1-pp1-lr-1e-5-minlr-1e-7-bs-2-gpus-2-seqlen-32768/checkpoint \
/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B-smoke-test \
true \
true \
bf16 \
/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B

echo "==================================="
echo "✅ Megatron -> HF 转换完成！"
echo "并行配置：TP=1, PP=1"
echo "===================================" 

cd -

