iter_checkpoint_path=/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/megatron-for-agent/output/checkpoint/qwen3-cpt-1124-v1-qwen3-0.6b-cpt-q32-kv8-bf16-mp1-pp1-lr-2e-5-minlr-1e-6-bs-16-gpus-8-seqlen-65536/iter_0000760
hf_tokenizer_path=/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-4B-Instruct-2507

SCRIPT_DIR=$(dirname $(realpath $0))
cd $SCRIPT_DIR

python torchdist2hf.py \
    --iter-dir $iter_checkpoint_path \
    --tokenizer-path $hf_tokenizer_path