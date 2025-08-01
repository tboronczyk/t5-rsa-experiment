import os
import glob
from datasets import Dataset
from transformers import (
    T5Tokenizer, 
    T5ForConditionalGeneration,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
import torch

def load_data(data_dir="./keys"):
    inputs = []
    outputs = []
    
    subdirs = glob.glob(os.path.join(data_dir, "*"))
    subdirs = [d for d in subdirs if os.path.isdir(d)]
    subdirs = sorted(subdirs)
    
    print(f"Found {len(subdirs)} subdirectories")
    
    for subdir in subdirs:
        pub_files = glob.glob(os.path.join(subdir, "*.pub"))
        
        for pub_file in sorted(pub_files):
            base_name = os.path.splitext(os.path.basename(pub_file))[0]
            private_key_file = os.path.join(subdir, base_name)
            
            if os.path.exists(private_key_file):
                try:
                    # Read public key file (input)
                    with open(pub_file, 'r', encoding='utf-8') as f:
                        input_text = f.read().strip()
                    
                    # Read private key file (output)
                    with open(private_key_file, 'r', encoding='utf-8') as f:
                        output_text = f.read().strip()
                    
                    inputs.append(input_text)
                    outputs.append(output_text)
                    
                except Exception as e:
                    print(f"Error reading {pub_file}: {e}")
            else:
                print(f"Warning: No private key file found for {pub_file}")
        
        if len(inputs) % 5000 == 0:
            print(f"Loaded {len(inputs)} samples so far...")
    
    return inputs, outputs

def preprocess_function(examples, tokenizer, max_input_length=512, max_target_length=1024):
    # T5 expects a task prefix, you can customize this
    inputs = ["transform: " + text for text in examples["input_text"]]
    
    model_inputs = tokenizer(
        inputs, 
        max_length=max_input_length, 
        truncation=True, 
        padding=True
    )
    
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples["target_text"], 
            max_length=max_target_length, 
            truncation=True, 
            padding=True
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Metal Performance Shaders)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    print("Loading data...")
    inputs, outputs = load_data("./keys")
    print(f"Loaded {len(inputs)} training examples")
    
    # Split data (70% train, 15% validation, 15% test)
    total_samples = len(inputs)
    train_split = int(0.7 * total_samples)
    val_split = int(0.85 * total_samples)  # 70% + 15% = 85%
    
    train_inputs = inputs[:train_split]
    train_outputs = outputs[:train_split]
    val_inputs = inputs[train_split:val_split]
    val_outputs = outputs[train_split:val_split]
    test_inputs = inputs[val_split:]
    test_outputs = outputs[val_split:]
    
    train_dataset = Dataset.from_dict({
        "input_text": train_inputs,
        "target_text": train_outputs
    })
    
    val_dataset = Dataset.from_dict({
        "input_text": val_inputs,
        "target_text": val_outputs
    })
    
    test_dataset = Dataset.from_dict({
        "input_text": test_inputs,
        "target_text": test_outputs
    })
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    model_name = "t5-small"
    print(f"Loading {model_name} model and tokenizer...")
    
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    model = model.to(device)
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    tokenized_val = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    tokenized_test = test_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=test_dataset.column_names
    )
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,  # Reduced epochs since you have lots of data
        per_device_train_batch_size=2,  # Reduced for memory
        per_device_eval_batch_size=2,   # Reduced for memory
        gradient_accumulation_steps=4,  # Simulate larger batch size
        warmup_steps=500,  # More warmup steps for larger dataset
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,  # Log less frequently
        eval_strategy="steps",
        eval_steps=1000,  # Evaluate less frequently to save time
        save_steps=2000,  # Save less frequently
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=None,
        dataloader_pin_memory=False,
        fp16=False,  # Keep disabled for stability
        dataloader_num_workers=0,  # Disable multiprocessing for MPS compatibility
        max_grad_norm=1.0,  # Gradient clipping for stability
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Saving model...")
    trainer.save_model("./final_model")
    tokenizer.save_pretrained("./final_model")
    
    print("Training completed!")
    
    # Test inference
    print("\nTesting inference...")
    test_input = train_inputs[0]  # Use first training example for testing
    
    input_text = "transform: " + test_input
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=1024,
            num_beams=4,
            early_stopping=True
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"Input: {test_input[:100]}...")
    print(f"Generated: {generated_text[:100]}...")
    print(f"Expected: {test_outputs[0][:100]}...")

if __name__ == "__main__":
    main()
