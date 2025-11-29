#!/bin/bash
# Qwen3-0.6B Continued Pretraining Template
# Based on dense_0.5b template, adapted for Qwen3-0.6B architecture
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=4

# Dir Arguments
DIR=`pwd`
PRETRAINED_CKPT_ROOT_PATH=${PRETRAINED_CKPT_ROOT_PATH:-"/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen"}
PRETRAINED_CKPT_ID=${PRETRAINED_CKPT_ID:-"NOT_EXISTS"}
PRETRAINED_CKPT_NAME=${PRETRAINED_CKPT_NAME:-"Qwen3-0.6B-mcore"}
OUTPUT_CHECKPOINT_PATH=${OUTPUT_CHECKPOINT_PATH:-"/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM/checkpoints_smoke_test"}

# Training Arguments
SEQ_LEN=${SEQ_LEN:-32768}
BATCH_SIZE=${BATCH_SIZE:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-512}
MP_SIZE=${MP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
ACTIVATION_CHECKPOINT=${ACTIVATION_CHECKPOINT:-"true"}
LOG_INTERVAL=${LOG_INTERVAL:-1}

# Learning Rate Arguments
LR=${LR:-"1e-5"}
MIN_LR=${MIN_LR:-"1e-7"}
LR_DECAY_STYLE=${LR_DECAY_STYLE:-"cosine"}
TRAIN_TOKENS=${TRAIN_TOKENS:-1_000_000_000}
LR_WARMUP_TOKENS=${LR_WARMUP_TOKENS:-25_000_000}
LR_DECAY_TOKENS=${LR_DECAY_TOKENS:-950_000_000}
SAVE_TOKENS=${SAVE_TOKENS:-250_000_000}
TRAIN_ITERS=${TRAIN_ITERS:-""}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-""}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-""}
SAVE_INTERVAL_OVERRIDE=${SAVE_INTERVAL:-""}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-"auto"}

# Sample-based training
TRAIN_SAMPLES=$(( ${TRAIN_TOKENS//_/}  / ${SEQ_LEN} ))
LR_DECAY_SAMPLES=$(( ${LR_DECAY_TOKENS//_/}  / ${SEQ_LEN} ))
LR_WARMUP_SAMPLES=$(( ${LR_WARMUP_TOKENS//_/}  / ${SEQ_LEN} ))
DEFAULT_SAVE_INTERVAL=$(( ${SAVE_TOKENS//_/} / ${SEQ_LEN} / ${GLOBAL_BATCH_SIZE} ))
if [ -n "${SAVE_INTERVAL_OVERRIDE}" ]; then
    SAVE_INTERVAL=${SAVE_INTERVAL_OVERRIDE}
else
    SAVE_INTERVAL=${DEFAULT_SAVE_INTERVAL}
fi

# Qwen3-0.6B Model Arguments
INIT_STD=${INIT_STD:-0.02}
NUM_LAYERS=${NUM_LAYERS:-28}
HIDDEN_SIZE=${HIDDEN_SIZE:-1024}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-3072}
NUM_ATTN_HEADS=16
NUM_QUERY_GROUPS=8
KV_CHANNELS=128
ROTARY_BASE=${ROTARY_BASE:-"1000000"}
VOCAB_SIZE=${VOCAB_SIZE:=151680}  # Model embedding capacity (sufficient for 151674 tokenizer tokens)
TIE_EMBEDDING=${TIE_EMBEDDING:-"true"}

# Multi-node Arguments
GPUS_PER_NODE=${GPUS_PER_NODE:-2}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"6000"}
NNODES=${PET_NNODES:-"1"}
NODE_RANK=${PET_NODE_RANK:-"0"}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

EXTRA_ARGS=${EXTRA_ARGS:-""}

# ###################################################
# ################# Process Arguments
# ###################################################

current_time=$(date "+%Y.%m.%d-%H.%M.%S")
JOB_ID=${TASK_UUID:-$current_time}
MODEL_SIZE='qwen3-0.6b'
NAME="${NAME_PREFIX}${MODEL_SIZE}-cpt-q${NUM_ATTN_HEADS}-kv${NUM_QUERY_GROUPS}-bf16-mp${MP_SIZE}-pp${PP_SIZE}-lr-${LR}-minlr-${MIN_LR}-bs-${GLOBAL_BATCH_SIZE}-gpus-${WORLD_SIZE}-seqlen-${SEQ_LEN}"
CHECKPOINT_PATH="${OUTPUT_CHECKPOINT_PATH}/checkpoint/${NAME}"
LOG_ROOT_OVERRIDE=${LOG_ROOT_OVERRIDE:-""}
if [ -n "${LOG_ROOT_OVERRIDE}" ]; then
    LOG_DIR="${LOG_ROOT_OVERRIDE}/${JOB_ID}_${NAME}"
else
    LOG_DIR="${OUTPUT_CHECKPOINT_PATH}/log/${JOB_ID}_${NAME}"
fi
mkdir -p ${CHECKPOINT_PATH}
mkdir -p ${LOG_DIR}
ln -s $CHECKPOINT_PATH $LOG_DIR/checkpoint
echo $JOB_ID >> $CHECKPOINT_PATH/linked_runs.txt
cp $0 ${LOG_DIR}

# check continual-pretrain or from-scratch
if [ -f "$CHECKPOINT_PATH/latest_checkpointed_iteration.txt" ]; then
    LOAD_CHECKPOINT_PATH="${CHECKPOINT_PATH}"
    CONTINUE_TRAIN=${CONTINUE_TRAIN:-'true'}
    echo -e "\033[32mFind existing checkpoint $CHECKPOINT_PATH\033[0m"
else
    LOAD_CHECKPOINT_PATH="${PRETRAINED_CKPT_ROOT_PATH}/${PRETRAINED_CKPT_NAME}"
    CONTINUE_TRAIN=${CONTINUE_TRAIN:-'false'}
    echo -e "\033[32mCheckpoint '$CHECKPOINT_PATH' does not exists. Try to load from '$LOAD_CHECKPOINT_PATH'\033[0m"
fi

# setup tokenizer for Qwen3
TOKENIZER_TYPE=${TOKENIZER_TYPE:-'hf_tokenizer_qwen3'}
DATA_PATH_CACHE="/home/wangshuo/wangshuo09/chenjie/cache"
if [[ ${TOKENIZER_TYPE} == "hf_tokenizer_qwen3" ]]; then
    [ -z "${DATA_PATH_TOKENIZED}" ] && DATA_PATH_TOKENIZED="${DATA_PATH}"
    TOKENIZER_ARGS="--tokenizer-type HuggingFaceTokenizer --tokenizer-model /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B-mcore"
elif [[ ${TOKENIZER_TYPE} == "mock" ]]; then
    TOKENIZER_ARGS="--tokenizer-type HuggingFaceTokenizer --tokenizer-model /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B-mcore"
else
    echo "ERROR: Unknown tokenizer type ${TOKENIZER_TYPE}"
    exit 1
fi

# Use the generated dataset path
if [ -z "${DATA_PATH_TOKENIZED}" ]; then
    DATA_PATH_TOKENIZED="/home/wangshuo/wangshuo09/chenjie/data/data_final_train_qwen3/formal-0_6-agent-0_2-general-0_2/stage_1/yulan_input_ids_document"
fi

if [ ! -z "${DATA_PATH_TOKENIZED}" ] && [ ! -f "${DATA_PATH_TOKENIZED}.idx" ]; then
    echo "ERROR: ${DATA_PATH_TOKENIZED}.idx is not found"
    exit 1
fi

if [[ ${TOKENIZER_TYPE} == "mock" ]]; then
    DATA_PATH_ARGS='--mock-data'
else
    DATA_PATH_ARGS="--data-path ${DATA_PATH_TOKENIZED} --data-cache-path ${DATA_PATH_CACHE}"
fi

# setup embedding tying
if [[ "1${TIE_EMBEDDING}" == "1false" ]]; then
    EXTRA_ARGS="${EXTRA_ARGS} \
        --untie-embeddings-and-output-weights
    "
fi

# ###################################################
# ################# models
# ###################################################

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --disable-bias-linear
    --seq-length ${SEQ_LEN}
    --max-position-embeddings ${SEQ_LEN}
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN_SIZE}
    --ffn-hidden-size ${FFN_HIDDEN_SIZE}
    --num-attention-heads ${NUM_ATTN_HEADS}
    --init-method-std 0.008
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --position-embedding-type rope
    --swiglu
    --group-query-attention
    --num-query-groups ${NUM_QUERY_GROUPS}
    --kv-channels ${KV_CHANNELS}
    --qk-layernorm
    --no-masked-softmax-fusion
    --no-rope-fusion
    --rotary-base ${ROTARY_BASE}
    --vocab-size ${VOCAB_SIZE}
    --use-flash-attn
    --ckpt-format torch_dist
)
MODEL_ARGS+=(--attention-backend ${ATTENTION_BACKEND})

TRAINING_ARGS=(
    --micro-batch-size ${BATCH_SIZE}
    --global-batch-size ${GLOBAL_BATCH_SIZE}
    --lr ${LR}
    --lr-decay-style ${LR_DECAY_STYLE}
    --min-lr ${MIN_LR}
    --split 100,0,0
    --weight-decay 0.01
    --clip-grad 1.0
    --num-workers 8
    --bf16
    --save ${CHECKPOINT_PATH}
    --load ${LOAD_CHECKPOINT_PATH}
    --no-load-optim
    --no-load-rng
    --adam-beta1 0.9
    --adam-beta2 0.95
)
if [ -n "${TRAIN_ITERS}" ]; then
    TRAINING_ARGS+=(--train-iters ${TRAIN_ITERS})
    if [ -n "${LR_WARMUP_ITERS}" ]; then
        TRAINING_ARGS+=(--lr-warmup-iters ${LR_WARMUP_ITERS})
    fi
    if [ -n "${LR_DECAY_ITERS}" ]; then
        TRAINING_ARGS+=(--lr-decay-iters ${LR_DECAY_ITERS})
    fi
else
    TRAINING_ARGS+=(--train-samples ${TRAIN_SAMPLES})
    TRAINING_ARGS+=(--lr-warmup-samples ${LR_WARMUP_SAMPLES})
    TRAINING_ARGS+=(--lr-decay-samples ${LR_DECAY_SAMPLES})
fi

# Data arguments with attention isolation and packing algorithm
DATA_ARGS=(
    --no-create-attention-mask-in-dataloader \
    --load-complemental-dataset loss_mask
)

# Document packing algorithm (similar to use-pad-packing concept)
DOCUMENT_PACKING_ALGORITHM=${DOCUMENT_PACKING_ALGORITHM:-"ffd"}
DATA_ARGS+=(--document-packing-algorithm ${DOCUMENT_PACKING_ALGORITHM})

# Add attention isolation arguments
if [[ "${RESET_POSITION_IDS}" == "true" ]]; then
    DATA_ARGS+=(--reset-position-ids)
fi
if [[ "${RESET_ATTENTION_MASK}" == "true" ]]; then
    DATA_ARGS+=(--reset-attention-mask)
fi
if [[ "${EOD_MASK_LOSS}" == "true" ]]; then
    DATA_ARGS+=(--eod-mask-loss)
fi

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size ${MP_SIZE}
    --pipeline-model-parallel-size ${PP_SIZE}
    --context-parallel-size 2
    --use-distributed-optimizer
    --sequence-parallel
)

LOGGING_ARGS=(
    --log-interval ${LOG_INTERVAL}
    --log-throughput
    --save-interval ${SAVE_INTERVAL}
    --eval-interval 1000
    --eval-iters 0
    --tensorboard-dir ${LOG_DIR}
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
)

if [ -n "${WANDB_API_KEY}" ]; then
    LOGGING_ARGS+=(
        --wandb-project ${WANDB_PROJECT:-"Qwen3-CPT"}
        --wandb-exp-name ${NAME}
    )
fi

if [ "1${ACTIVATION_CHECKPOINT}" = "1true" ]; then
EXTRA_ARGS="${EXTRA_ARGS} \
        --recompute-granularity selective
        "
fi

if [ $NODE_RANK == "0" ]; then
    which torchrun >> ${LOG_DIR}/ENV-${HOSTNAME}.log
    python -V >> ${LOG_DIR}/ENV-${HOSTNAME}.log
    pip list >> ${LOG_DIR}/ENV-${HOSTNAME}.log
    env >> ${LOG_DIR}/ENV-${HOSTNAME}.log
    echo $(which torchrun) ${DISTRIBUTED_ARGS[@]} ../../pretrain_gpt.py ${MODEL_ARGS[@]} ${DATA_PATH_ARGS[@]} ${DATA_ARGS[@]} ${TRAINING_ARGS[@]} ${MODEL_PARALLEL_ARGS[@]} ${LOGGING_ARGS[@]} ${TOKENIZER_ARGS} ${EXTRA_ARGS} >> ${LOG_DIR}/ENV-${HOSTNAME}.log
fi
set -x

torchrun ${DISTRIBUTED_ARGS[@]} /opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/Megatron-LM/pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${DATA_PATH_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${TOKENIZER_ARGS} \
    ${EXTRA_ARGS} 2>&1 | tee ${LOG_DIR}/LOG_NODE_RANK_${NODE_RANK}.log
