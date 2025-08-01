#!/usr/bin/env python3

import torch
import sys
from transformers import T5Tokenizer, T5ForConditionalGeneration

def main():
    model_path = "./final_model"
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    
    input_text = sys.stdin.read().strip()
    
    input_text = "transform: " + input_text
    input_ids = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=1024,
            num_beams=4,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sys.stdout.write(result)

if __name__ == "__main__":
    main()
