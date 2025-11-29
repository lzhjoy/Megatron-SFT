import os
import torch
import logging
import shutil
from contextlib import contextmanager
from typing import Dict
from transformers import Qwen3ForCausalLM, Qwen3Config
from traceback import format_exc

# Context manager to suspend neural network initializations
@contextmanager
def suspend_nn_inits():
    """
    Temporarily disable torch.nn.init functions to prevent initialization during model loading.
    See https://github.com/huggingface/transformers/issues/26258
    """
    skip = lambda *args, **kwargs: None
    saved_inits = torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_
    torch.nn.init.kaiming_uniform_ = torch.nn.init.uniform_ = torch.nn.init.normal_ = skip
    try:
        yield
    finally:
        torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_ = saved_inits

# Conversion functions for different parameter types
def convert_embedding(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    embedding.word_embeddings.weight: [151936, 2560]
    -> model.embed_tokens.weight: [151936, 2560]
    """
    return {"model.embed_tokens.weight": tensor}

def convert_mlp_fc1(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.mlp.linear_fc1.weight: [36, 19456, 2560]
    -> model.layers.i.feed_forward.gate_proj.weight: [9728, 2560]
    -> model.layers.i.mlp.up_proj.weight: [9728, 2560]
    """
    hf_params = {}
    for i in range(config['num_hidden_layers']):
        slice_tensor = tensor[i, :, :]
        gate_weight, up_weight = slice_tensor.chunk(2, dim=0)
        hf_params[f"model.layers.{i}.mlp.gate_proj.weight"] = gate_weight
        hf_params[f"model.layers.{i}.mlp.up_proj.weight"] = up_weight
    return hf_params

def convert_mlp_fc2(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.mlp.linear_fc2.weight: [36, 2560, 9728]
    -> model.layers.i.mlp.down_proj.weight: [9728, 2560]
    """
    hf_params = {}
    for i in range(config['num_hidden_layers']):
        hf_params[f"model.layers.{i}.mlp.down_proj.weight"] = tensor[i, :, :]
    return hf_params

def convert_self_attention_qkv(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.self_attention.linear_qkv.weight: [36, 6144, 2560]
    -> model.layers.i.self_attn.q_proj.weight: [4096, 2560]
    -> model.layers.i.self_attn.k_proj.weight: [1024, 2560]
    -> model.layers.i.self_attn.v_proj.weight: [1024, 2560]
    """
    hf_params = {}
    for i in range(config['num_hidden_layers']):
        slice_tensor = tensor[i, :, :]
        qkv_weight = slice_tensor.view(config['num_key_value_heads'], -1, config['hidden_size'])
        qkv_weight = torch.split(qkv_weight, [
            config['head_dim'] * (config['num_attention_heads'] // config['num_key_value_heads']),  # q_proj
            config['head_dim'] * 1,  # k_proj
            config['head_dim'] * 1,  # v_proj
        ], dim=1)
        hf_params[f"model.layers.{i}.self_attn.q_proj.weight"] = qkv_weight[0].reshape(-1, config['hidden_size'])
        hf_params[f"model.layers.{i}.self_attn.k_proj.weight"] = qkv_weight[1].reshape(-1, config['hidden_size'])
        hf_params[f"model.layers.{i}.self_attn.v_proj.weight"] = qkv_weight[2].reshape(-1, config['hidden_size'])
    return hf_params

def convert_self_attention_proj(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.self_attention.linear_proj.weight: [36, 2560, 4096]
    -> model.layers.i.self_attn.o_proj.weight: [2560, 4096]
    """
    return {f"model.layers.{i}.self_attn.o_proj.weight": tensor[i, :, :] 
            for i in range(config['num_hidden_layers'])}

def convert_qkv_layernorm(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.self_attention.linear_qkv.layer_norm_weight: [36, 2560]
    -> model.layers.i.input_layernorm.weight: [2560]
    """
    return {f"model.layers.{i}.input_layernorm.weight": tensor[i, :] 
            for i in range(config['num_hidden_layers'])}

def convert_pre_mlp_layernorm(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.mlp.linear_fc1.layer_norm_weight: [36, 2560]
    -> model.layers.i.post_attention_layernorm.weight: [2560]
    """
    return {f"model.layers.{i}.post_attention_layernorm.weight": tensor[i, :] 
            for i in range(config['num_hidden_layers'])}

def convert_final_layernorm(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.final_layernorm.weight: [2560]
    -> model.norm.weight: [2560]
    """
    return {"model.norm.weight": tensor}

def convert_q_layernorm(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.self_attention.q_layernorm.weight: [36, 128]
    -> model.layers.i.self_attn.q_norm.weight: [128]
    """
    return {f"model.layers.{i}.self_attn.q_norm.weight": tensor[i, :] 
            for i in range(config['num_hidden_layers'])}

def convert_k_layernorm(config: dict, tensor: torch.Tensor, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    decoder.layers.self_attention.k_layernorm.weight: [36, 128]
    -> model.layers.i.self_attn.k_norm.weight: [128]
    """
    return {f"model.layers.{i}.self_attn.k_norm.weight": tensor[i, :] 
            for i in range(config['num_hidden_layers'])}

# Mapping of parameter names to conversion functions
PARAM_TO_CONVERTER = {
    'embedding.word_embeddings.weight': convert_embedding,
    'decoder.layers.mlp.linear_fc1.weight': convert_mlp_fc1,
    'decoder.layers.mlp.linear_fc2.weight': convert_mlp_fc2,
    'decoder.layers.self_attention.linear_qkv.weight': convert_self_attention_qkv,
    'decoder.layers.self_attention.linear_proj.weight': convert_self_attention_proj,
    'decoder.layers.self_attention.linear_qkv.layer_norm_weight': convert_qkv_layernorm,
    'decoder.layers.mlp.linear_fc1.layer_norm_weight': convert_pre_mlp_layernorm,
    'decoder.final_layernorm.weight': convert_final_layernorm,
    'decoder.layers.self_attention.q_layernorm.weight': convert_q_layernorm,
    'decoder.layers.self_attention.k_layernorm.weight': convert_k_layernorm,
}

def trim_vocab_size(hf_state_dict: Dict[str, torch.Tensor], vocab_size: int, logger: logging.Logger) -> Dict[str, torch.Tensor]:
    """
    Trim padding vocab size
    model.embed_tokens.weight: [151936, 2560] -> [151936, 2560]
    """
    return hf_state_dict
    # for key in ['model.embed_tokens.weight', 'lm_head.weight']:
    #     if key in hf_state_dict:
    #         current_size = hf_state_dict[key].shape[0]
    #         if current_size >= vocab_size:
    #             logger.info(f"Dropping padding vocab size from {current_size} to {vocab_size}")
    #             hf_state_dict[key] = hf_state_dict[key][:vocab_size, :]
    #         else:
    #             logger.error(f"{key} vocab size {current_size} is less than target {vocab_size}")
    #             raise ValueError(f"{key} vocab size too small")
    #     else:
    #         logger.warning(f"{key} not found in state dict, skipping vocab size trimming")
    # return hf_state_dict

def validate_state_dict(hf_state_dict: Dict[str, torch.Tensor], hf_model: Qwen3ForCausalLM, logger: logging.Logger) -> None:
    """
    Validate that the constructed state dict contains exactly the keys required by the HF model.
    """
    model_state_dict = hf_model.state_dict()
    provided_keys = set(hf_state_dict.keys())
    required_keys = set(model_state_dict.keys())
    
    missing_keys = required_keys - provided_keys
    extra_keys = provided_keys - required_keys
    if missing_keys:
        raise ValueError(f"Missing required keys: {sorted(missing_keys)}")
    if extra_keys:
        raise ValueError(f"Extra keys not required: {sorted(extra_keys)}")
    
    shape_mismatches = [
        f"{key}: expected {model_state_dict[key].shape}, got {hf_state_dict[key].shape}"
        for key in required_keys if model_state_dict[key].shape != hf_state_dict[key].shape
    ]
    if shape_mismatches:
        raise ValueError(f"Shape mismatches:\n" + "\n".join(shape_mismatches))
    
    logger.info(f"[INFO] State dict validation passed. All {len(required_keys)} required keys are present with correct shapes.")

def create_hf_config(m_config: dict) -> Qwen3Config:
    """Create Hugging Face model configuration from model config."""
    return Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        # auto_map={
        #     "AutoConfig": "configuration_qwen3_moe.Qwen3MoeConfig",
        #     "AutoModel": "modeling_qwen3_moe.Qwen3MoeForCausalLM",
        #     "AutoModelForCausalLM": "modeling_qwen3_moe.Qwen3MoeForCausalLM"
        # },
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=151643,
        eos_token_id=151645,
        head_dim=128,
        hidden_act="silu",
        hidden_size=m_config['hidden_size'],
        initializer_range=0.02,
        intermediate_size=m_config['ffn_hidden_size'],
        max_position_embeddings=m_config['max_position_embeddings'],
        max_window_layers=m_config['num_layers'],
        model_type="qwen3",
        num_attention_heads=m_config['num_attention_heads'],
        num_hidden_layers=m_config['num_layers'],
        num_key_value_heads=m_config['num_query_groups'],
        rms_norm_eps=m_config['norm_epsilon'],
        rope_scaling=None,
        rope_theta=m_config['rotary_base'],
        sliding_window=None,
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
        transformers_version="4.51.0",
        use_cache=True,
        use_sliding_window=False,
        vocab_size=151680,
    )

def convert_to_hf(m_config: dict, m_state_dict: dict, output_dir: str, script_path: str, logger: logging.Logger) -> None:
    """Convert model to Hugging Face format and save to output directory."""
    # Create HF configuration
    hf_config = create_hf_config(m_config)
    hf_config_dict = hf_config.to_dict()

    # Convert state dict
    hf_state_dict = {}
    for param_name, tensor in m_state_dict.items():
        if param_name in PARAM_TO_CONVERTER:
            logger.info(f"Converting {param_name}, shape: {tensor.shape}")
            try:
                hf_state_dict.update(PARAM_TO_CONVERTER[param_name](hf_config_dict, tensor.clone(), logger))
            except Exception as e:
                logger.error(f"Error converting {param_name}: {format_exc()}")
                raise
        else:
            logger.warning(f"Unknown parameter: {param_name}")

    # Trim vocab size
    hf_state_dict = trim_vocab_size(hf_state_dict, hf_config_dict['vocab_size'], logger)

    # Initialize HF model and load state dict
    with suspend_nn_inits():
        hf_model = Qwen3ForCausalLM._from_config(hf_config)
        if 'lm_head.weight' not in hf_state_dict:
            hf_state_dict['lm_head.weight'] = hf_state_dict['model.embed_tokens.weight']
        
        validate_state_dict(hf_state_dict, hf_model, logger)
        hf_model.load_state_dict(hf_state_dict)
        hf_model.to(torch.bfloat16)
        hf_model.save_pretrained(output_dir, safe_serialization=True)

"""
qwen3-4b m2hf

megatron state dict:
 1. embedding.word_embeddings.weight -> shape: [151936, 2560], dtype: torch.bfloat16
 4. decoder.layers.mlp.linear_fc1.weight -> shape: [36, 19456, 2560], dtype: torch.bfloat16
 5. decoder.layers.mlp.linear_fc2.weight -> shape: [36, 2560, 9728], dtype: torch.bfloat16
 2. decoder.layers.self_attention.linear_proj.weight -> shape: [36, 2560, 4096], dtype: torch.bfloat16
 3. decoder.layers.self_attention.linear_qkv.weight -> shape: [36, 6144, 2560], dtype: torch.bfloat16
 6. decoder.layers.self_attention.linear_qkv.layer_norm_weight -> shape: [36, 2560], dtype: torch.bfloat16
 7. decoder.layers.self_attention.q_layernorm.weight -> shape: [36, 128], dtype: torch.bfloat16
 8. decoder.layers.self_attention.k_layernorm.weight -> shape: [36, 128], dtype: torch.bfloat16
 9. decoder.layers.mlp.linear_fc1.layer_norm_weight -> shape: [36, 2560], dtype: torch.bfloat16
10. decoder.final_layernorm.weight -> shape: [2560], dtype: torch.bfloat16
"""