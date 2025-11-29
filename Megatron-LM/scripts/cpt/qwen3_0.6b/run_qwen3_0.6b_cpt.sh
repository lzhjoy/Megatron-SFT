#!/bin/bash
# ------------------
# Qwen3-0.6B Continued Pretraining Runner
# ------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USER=whoami
# Activate conda environment
source /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/.venv/bin/activate
# ------------------

set -eo pipefail
# ------------------

export SUFFIX="qwen3_cpt_formal_agent_general"  # Dataset identifier

OUTPUT_CHECKPOINT_PATH="/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM/checkpoints_smoke_test" \
DATA_PATH="/opt/aps/workdir/input/data/agent-clean/yulan_input_ids_document" \
BATCH_SIZE=1 GLOBAL_BATCH_SIZE=2 \
TRAIN_TOKENS=999_000 LR_WARMUP_TOKENS=1_000 \
SAVE_TOKENS=999_000 \
LR_DECAY_STYLE='cosine' LR_DECAY_TOKENS=999_000 \
LR=1e-5 MIN_LR=1e-7 \
MP_SIZE=1 PP_SIZE=1 \
TOKENIZER_TYPE="hf_tokenizer_qwen3" \
ACTIVATION_CHECKPOINT='true' \
RESET_POSITION_IDS='true' \
RESET_ATTENTION_MASK='true' \
EOD_MASK_LOSS='true' \
DOCUMENT_PACKING_ALGORITHM='ffd' \
NAME_PREFIX="qwen3-cpt-1124-v1-" \
EXTRA_ARGS="" \
bash /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM/scripts/cpt/qwen3_0.6b/qwen3_0.6b_pretrain_template.sh

# TRAIN_ITERS=1953 LR_WARMUP_ITERS=49 LR_DECAY_ITERS=1904 SAVE_INTERVAL=244 \
# LR_DECAY_STYLE='cosine' \

# ATTENTION_BACKEND='unfused' \

# NAME_PREFIX as name
# LOG_ROOT_OVERRIDE="/home/wangshuo/wangshuo09/chenjie/chenjie_bak_qiyuan_1022/cpt_1120/log" \
