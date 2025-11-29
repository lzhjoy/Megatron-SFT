import argparse
import logging
import os
import torch
import torch.distributed.checkpoint as dist_cp
from typing import Optional
from typing_extensions import override
import pickle
import time
from utils import convert_to_hf
from transformers import AutoTokenizer

# Custom Unpickler to handle megatron/glm classes
class UnpicklerWrapper(pickle.Unpickler):
    @override
    def find_class(self, mod_name, name):
        class DummyClass:
            def __init__(self, *args, **kwargs):
                pass
        if mod_name.startswith("megatron") or mod_name.startswith("glm"):
            return DummyClass
        return super().find_class(mod_name, name)

pickle.Unpickler = UnpicklerWrapper

# Custom storage reader for metadata
class WrappedStorageReader(dist_cp.FileSystemReader):
    @override
    def read_metadata(self):
        path = self.fs.concat_path(self.path, ".metadata")
        with self.fs.create_stream(path, "rb") as metadata_file:
            metadata = UnpicklerWrapper(metadata_file).load()
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = type("StorageMeta", (), {})()
        metadata.storage_meta.load_id = self.load_id
        if metadata.planner_data is None:
            metadata.planner_data = {}
        return metadata

# Custom planner for state dict loading
class EmptyStateDictLoadPlanner(dist_cp.default_planner.DefaultLoadPlanner):
    @override
    def set_up_planner(
        self,
        state_dict: dist_cp.metadata.STATE_DICT_TYPE,
        metadata: Optional[dist_cp.metadata.Metadata] = None,
        is_coordinator: bool = False,
    ) -> None:
        for k, v in metadata.state_dict_metadata.items():
            if "optimizer" in k or "_state" in k:
                continue
            if isinstance(v, dist_cp.metadata.TensorStorageMetadata):
                v = torch.empty(v.size, dtype=v.properties.dtype)
            state_dict[k] = v
        super().set_up_planner(state_dict, metadata, is_coordinator)

def setup_logging(output_dir: str, script_name: str) -> logging.Logger:
    """Set up logging configuration without timestamp"""
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{script_name}-{time.strftime('%Y%m%d-%H%M%S')}.log")
    
    logger = logging.getLogger(output_dir)
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_formatter = logging.Formatter("%(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (always enabled)
    console_handler = logging.StreamHandler()
    console_formatter = logging.Formatter("%(levelname)s - %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Logging initialized. Log file: {log_file}")
    
    return logger

def load_model_args(iter_dir: str, logger: logging.Logger) -> Optional[dict]:
    """Load model arguments from common.pt"""
    try:
        common_pt_path = os.path.join(iter_dir, "common.pt")
        if not os.path.exists(common_pt_path):
            logger.warning("common.pt file not found")
            return None
        megatron_args = torch.load(common_pt_path, weights_only=False)
        return megatron_args.get("args")
    except Exception as e:
        logger.error(f"Error loading model args: {e}")
        return None

def load_state_dict_keys(iter_dir: str, logger: logging.Logger) -> Optional[dict]:
    """Load state dictionary keys and their tensor shapes"""
    try:
        state_dict = {}
        storage_reader = WrappedStorageReader(iter_dir)
        planner = EmptyStateDictLoadPlanner()
        dist_cp.state_dict_loader._load_state_dict(
            state_dict,
            storage_reader=storage_reader,
            planner=planner,
            no_dist=True,
        )
        return state_dict
    except Exception as e:
        logger.error(f"Error loading state dict keys: {e}")
        return None

def main(iter_dir: str, script_path: str, script_name: str, tokenizer_path: str):
    """Main analysis function with formatted output"""
    logger = setup_logging(iter_dir, script_name)
    
    # Load and print state dict keys with shapes
    state_dict = load_state_dict_keys(iter_dir, logger)
    if state_dict:
        logger.info("State Dictionary Keys and Shapes:")
        logger.info("-" * 30)
        for key, value in state_dict.items():
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else "Non-Tensor"
            logger.info(f"{key:<40} : {shape}")
        logger.info("-" * 30)

    # Load and print model arguments
    model_args = load_model_args(iter_dir, logger)
    if model_args:
        logger.info("Model Arguments:")
        logger.info("-" * 30)
        for key, value in vars(model_args).items():
            logger.info(f"{key:<20} : {value}")
        logger.info("-" * 30)
        
    # convert torch dist ckpt to hf ckpt
    output_dir = os.path.join(iter_dir, "hf_ckpt")
    os.makedirs(output_dir, exist_ok=True)
    convert_to_hf(model_args.__dict__, state_dict, output_dir, script_path, logger)
    logger.info(f"HF checkpoint saved to {output_dir}")
    
    # save tokenizer if it exists
    if os.path.exists(tokenizer_path) and 'tokenizer.json' in os.listdir(tokenizer_path):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Tokenizer saved to {output_dir}")
        
    logger.info("Conversion completed successfully")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Torch Distributed Checkpoint")
    parser.add_argument("--iter-dir", type=str, required=True, help="Iteration checkpoint directory such as iter_0000000")
    parser.add_argument("--tokenizer-path", type=str, required=False, help="Tokenizer path")
    args = parser.parse_args()

    script_path = os.path.dirname(os.path.abspath(__file__))
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    
    main(args.iter_dir, script_path, script_name, args.tokenizer_path)