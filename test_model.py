#!/usr/bin/env python3
"""测试转换后的模型是否正常工作"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_model(model_path):
    print(f"\n{'='*60}")
    print(f"测试模型: {model_path}")
    print(f"{'='*60}\n")
    
    # 加载模型和tokenizer
    print("加载 tokenizer 和模型...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True
    )
    model.eval()
    
    # 测试问题
    test_prompts = [
        "你好，请介绍一下你自己。",
        "什么是人工智能？"
    ]
    
    print("\n开始测试生成...\n")
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"问题 {i}: {prompt}")
        
        # 编码输入
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        
        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1
            )
        
        # 解码输出
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"回答: {response}")
        print(f"\n{'-'*60}\n")
    
    print("✅ 测试完成！")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "/opt/aps/workdir/input/file/pretrain-linear-moe/lvzhihao/Qwen/Qwen3-0.6B-smoke-test"
    
    test_model(model_path)

