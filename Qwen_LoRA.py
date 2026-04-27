import os 
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model,PeftModel
from datasets import load_dataset
from tool.math_evaluate import *
from tool.format import *
from functools import partial
import json


# =================配置区域=================
model_name = "Qwen/Qwen3.5-0.8B"
dataset_name = "openai/gsm8k"
output_dir = "./qwen-LoRA"
device = "cuda" if torch.cuda.is_available() else "cpu"

# =================模型超参数=================
LEARNING_RATE = 5e-5
BATCH_SIZE = 2
EPOCH = 1
WEIGHT_DECAY = 0.01
MAX_LENGTH = 512
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
THINKING = False
# =================LoRA参数=================
RANK = 4
LORA_ALPHA = 16
TARGET_MODULE = ["q_proj", "k_proj", "v_proj", "o_proj"]
LORA_DROPOUT = 0.1
TASK_TYPE = "CAUSAL_LM"

# =================模型加载=================
print("=================加载模型=================")
print(f"Loading model: {model_name}")
#微调大模型必须要加载tokenizer，没有 tokenizer，模型根本无法处理文本数据
tokenizer = AutoTokenizer.from_pretrained(model_name)



#这一段代码是为了填充句子，训练时必须把句子补充到一样长，否则模型无法（批量）训练
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token #给模型一个填充符号
tokenizer.padding_side = "right"              #填充符号往右边加



#自动加载文本生成式大模型
model = AutoModelForCausalLM.from_pretrained(
  model_name,
  dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
  device_map="auto"         #自动把模型的不同层，分配到CPU或GPU上
)


# =================实例化LoRA=================
#这里是实例化LoraConfig类
peft_config = LoraConfig(
  init_lora_weights="gaussian",           #LoRA权重初始化的方式
  r=RANK,                                    #LoRA的秩
  lora_alpha=LORA_ALPHA,                          #缩放系数
  target_modules=TARGET_MODULE,    #微调参数，所有的transformer都要被微调
  lora_dropout=LORA_DROPOUT,                       #防止过拟合
  task_type=TASK_TYPE                   #因果模型
)

#包装基础模型和peft_config
#下面两行代码包含了冻结整个基座模型的代码了
peft_model = get_peft_model(model, peft_config)
peft_model.print_trainable_parameters()



# =================数据加载/处理=================
print("=================加载数据=================")
# 仅加载少量数据用于演示，实际训练请去掉 streaming 或加载完整数据集
dataset = load_dataset(dataset_name, "main")

train_splitted = dataset["train"].train_test_split(test_size=0.1, seed=42)
train_data = train_splitted["train"]
eval_data = train_splitted["test"]
test_data = dataset["test"]

preprocess_train = partial(
    preprocess_function,
    tokenizer=tokenizer,
    max_length=MAX_LENGTH,
    thinking=THINKING
)

train_data = train_data.shuffle(seed=42).select(range(20))
eval_data = eval_data.shuffle(seed=42).select(range(5))
tokenized_train = train_data.map(preprocess_train, batched=True, remove_columns=train_data.column_names)
tokenized_test = test_data.map(preprocess_train, batched=True, remove_columns=test_data.column_names)
tokenized_eval = eval_data.map(preprocess_train, batched=True, remove_columns=eval_data.column_names)

#data_collator 负责把零散、长短不一的数据，打包成模型能接受的整齐批次，并自动生成标签。
#data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)


# =================设置训练参数和实例化训练器=================

# 5. 设置训练参数
training_args = TrainingArguments(
  output_dir=output_dir,
  learning_rate=LEARNING_RATE,               #学习率
  per_device_train_batch_size=BATCH_SIZE,    #每个显卡每次训练时处理多少个数据
  per_device_eval_batch_size=BATCH_SIZE * 16,     #每个显卡每次评估时处理多少个数据
  num_train_epochs=EPOCH,               #一个数据集在这个模型上的训练次数
  weight_decay=WEIGHT_DECAY,                 #参数 = 参数 - lr * 梯度 - lr * weight_decay * 参数
  eval_strategy="epoch",            #评估是在每个epoch后运行一次
  save_strategy="epoch",            #保存模型是在每个epoch后保存
  load_best_model_at_end=True
)


trainer = Trainer(
  model=peft_model,
  args=training_args,
  train_dataset=tokenized_train,
  eval_dataset=tokenized_eval,
  #data_collator=data_collator,
  #compute_metrics=compute_metrics,      #评估函数，用来评估大模型训练的怎么样
  processing_class=tokenizer,           #为了统一所以较processing
)

# =================训练/保存模型=================
print("=================开始LoRA微调=================")
trainer.train()

print("=================保存LoRA模型=================")
peft_model.save_pretrained(model_name + "_LoRA")
tokenizer.save_pretrained(model_name + "_LoRA")
print("训练完成！")


print("\n==== 测试推理 ====")


dataset = load_eval_dataset("gsm8k", "test", subset_size=1)

print("=================LoRA模型=================")
peft_model.eval()
LoRA_gsm8k_acc = evaluate_dataset("gsm8k", peft_model, dataset, tokenizer, "eval", THINKING, subset_size=1)
print("="*50)
print(LoRA_gsm8k_acc)
print("="*50)

print("=================base模型=================")

del peft_model
del model

model = AutoModelForCausalLM.from_pretrained(
  model_name,
  dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
  device_map="auto"         #自动把模型的不同层，分配到CPU或GPU上
)

model.eval()
base_gsm8k_acc = evaluate_dataset("gsm8k", model, dataset, tokenizer, "eval", THINKING, subset_size=1)
print("="*50)
print(base_gsm8k_acc)
print("="*50)





#加载peft方式微调后的模型流程
#先加载基座模型
#然后加载peft微调权重
#加载分词器
#推理