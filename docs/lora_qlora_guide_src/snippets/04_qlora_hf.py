import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

MODEL_ID = "meta-llama/Llama-3.1-8B"        # any causal LM on the Hub

# 1) 4-bit NF4 base model with double quantisation, BF16 compute
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",               # NormalFloat4 (vs "fp4")
    bnb_4bit_use_double_quant=True,          # quantise the constants too
    bnb_4bit_compute_dtype=torch.bfloat16,   # dequantise to BF16 for matmuls
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto",
    torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

# 2) casts norms to FP32, enables input grads + gradient checkpointing
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# 3) LoRA on *all* linear projections (key finding of the QLoRA paper)
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],   # or "all-linear"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: ~42M || all params: ~8.07B || trainable%: ~0.52

# 4) data + trainer
dataset = load_dataset("timdettmers/openassistant-guanaco", split="train")

args = SFTConfig(
    output_dir="qlora-llama",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,           # effective batch 16
    learning_rate=2e-4,                      # LoRA tolerates ~10x full-FT LR
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    num_train_epochs=1,
    max_grad_norm=0.3,
    bf16=True,
    optim="paged_adamw_8bit",                # paged optimiser (QLoRA trick #3)
    logging_steps=10,
    save_strategy="steps", save_steps=200,
    dataset_text_field="text",
    max_length=1024,                         # "max_seq_length" in older TRL
    packing=False,
)
trainer = SFTTrainer(model=model, args=args, train_dataset=dataset,
                     processing_class=tokenizer)
trainer.train()
trainer.model.save_pretrained("qlora-llama/adapter")   # only a few MB-100 MB
