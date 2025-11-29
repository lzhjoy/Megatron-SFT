#!/bin/bash
# 冒烟测试脚本 - 小规模token训练验证
# 基于参考脚本 referense_qwen3.sh 和 plan.md 的建议

set -e

# 切换到训练脚本目录
cd /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Pai-Megatron-Patch/examples/qwen3

# 激活虚拟环境
source /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/.venv/bin/activate

# ==================== 训练参数配置 ====================
# 参考 referense_qwen3.sh 和 plan.md 的建议

ENV=dsw                    # 单机环境
MODEL_SIZE=0.6B            # 模型大小

# 基础训练参数（参考 referense_qwen3.sh）
BATCH_SIZE=1               # 每卡 micro-batch size
GLOBAL_BATCH_SIZE=2      # 全局 batch size (8卡 * 32 accumulation steps)
LR=1e-5                    # 学习率（参考值）
MIN_LR=1e-6                # 最小学习率
SEQ_LEN=1024               # 序列长度（冒烟测试用较小值，正式训练用8192）
PAD_LEN=1024               # Padding 长度
PR=bf16                    # 精度类型（A800支持bf16）

# 并行策略（单机8卡，参考plan.md建议）
TP=1                       # Tensor Parallel
PP=1                       # Pipeline Parallel
CP=1                       # Context Parallel
ETP=1                      # Expert Tensor Parallel (非MoE)
EP=false                   # Expert Parallel (非MoE)
SP=false                   # Sequence Parallel (TP=1时关闭)
DO=true                    # Distributed Optimizer (多卡建议开启)
FL=true                    # Flash Attention (A800支持)
SFT=false                  # 预训练模式

# 激活检查点与优化器
AC=sel                     # 激活检查点策略：sel=选择性重计算
OPTIMIZER_OFFLOAD=false    # 优化器offload

# Token规模（冒烟测试）
TRAIN_TOKENS=10000000     # 100M tokens（冒烟测试）
WARMUP_TOKENS=1000000      # 1M tokens warmup
SAVE_TOKENS=5000000       # 每50M tokens保存一次
SAVE_INTERVAL=$(( ${SAVE_TOKENS} / ${SEQ_LEN} / ${GLOBAL_BATCH_SIZE} ))  # 计算保存间隔（iterations）

# 数据路径（使用单个worker快速测试）
# 注意：Megatron会自动添加.bin/.idx扩展名，所以路径不包含扩展名
DATASET_PATH=/opt/aps/workdir/input/data/agent-clean/yulan_input_ids_document
VALID_DATASET_PATH=/opt/aps/workdir/input/data/agent-clean/yulan_input_ids_document

# 预训练checkpoint路径（HF转Megatron后的权重，必须使用TP=1 PP=1版本）
PRETRAIN_CHECKPOINT_PATH=/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B-mcore

# 输出路径
OUTPUT_BASEPATH=/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/output

# ==================== 执行训练 ====================
echo "======================================"
echo "开始冒烟测试训练"
echo "======================================"
echo "配置信息："
echo "  模型: ${MODEL_SIZE}"
echo "  并行策略: TP=${TP}, PP=${PP}, CP=${CP}, SP=${SP}"
echo "  精度: ${PR}"
echo "  激活检查点: ${AC}"
echo "  序列长度: ${SEQ_LEN}"
echo "  Batch Size: micro=${BATCH_SIZE}, global=${GLOBAL_BATCH_SIZE}"
echo "  学习率: ${LR} -> ${MIN_LR}"
echo "  训练规模: ${TRAIN_TOKENS} tokens"
echo "  数据路径: ${DATASET_PATH}"
echo "  输出路径: ${OUTPUT_BASEPATH}"
echo "======================================"

bash run_mcore_qwen3.sh \
  ${ENV} \
  ${MODEL_SIZE} \
  ${BATCH_SIZE} \
  ${GLOBAL_BATCH_SIZE} \
  ${LR} \
  ${MIN_LR} \
  ${SEQ_LEN} \
  ${PAD_LEN} \
  ${PR} \
  ${TP} \
  ${PP} \
  ${CP} \
  ${ETP} \
  ${EP} \
  ${SP} \
  ${DO} \
  ${FL} \
  ${SFT} \
  ${AC} \
  ${OPTIMIZER_OFFLOAD} \
  ${SAVE_INTERVAL} \
  ${DATASET_PATH} \
  ${VALID_DATASET_PATH} \
  ${PRETRAIN_CHECKPOINT_PATH} \
  ${TRAIN_TOKENS} \
  ${WARMUP_TOKENS} \
  ${OUTPUT_BASEPATH}

echo "======================================"
echo "✅ 冒烟测试完成！"
echo "======================================"
echo "查看tensorboard:"
echo "  tensorboard --logdir=${OUTPUT_BASEPATH}/tensorboard/"
echo ""
echo "检查checkpoint:"
echo "  ls -lh ${OUTPUT_BASEPATH}/checkpoint/"
echo "======================================"

cd -