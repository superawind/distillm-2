from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
import os
import argparse
import torch

def main(args):
    try: 
        base_model = AutoModelForCausalLM.from_pretrained(args.base_model_name, torch_dtype=torch.bfloat16) # LLMs
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_name) # LLMs
    except: 
        base_model = AutoModelForVision2Seq.from_pretrained(args.base_model_name) # VLMs
        tokenizer = AutoProcessor.from_pretrained(args.base_model_name) # VLMs
    
    # 
    # for name, params in base_model.named_parameters():
    #     if 'layers.0.' in name:
    #         print(params.dtype)
    
    # return 

    lora_model = PeftModel.from_pretrained(base_model, args.lora_model_name)
    merged_model = lora_model.merge_and_unload()
    save_path = f"{args.lora_model_name}/merged_bf16"
    save_path = f"{args.save_path}"
    merged_model.save_pretrained(save_path); tokenizer.save_pretrained(save_path)

if __name__ == "__main__":
    # For vllm 0.5.4, inference with the LoRA model is less accurate than with the merged model.
    parser = argparse.ArgumentParser(description="Merging the Base and LoRA models for accurate inference")
    parser.add_argument('--base-model-name', type=str, required=True)
    parser.add_argument('--lora-model-name', type=str, required=True)
    parser.add_argument('--save-path', type=str, required=True)
    args = parser.parse_args()
    main(args)