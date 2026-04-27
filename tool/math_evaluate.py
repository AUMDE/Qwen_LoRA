import torch
import re
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Environment, FileSystemLoader
import os 
from .format import *
import evaluate
from tqdm import tqdm


#这个文件内不能有任何可以直接执行的代码，所有的代码都要封装成函数
#因外在linux中执行python文件会直接运行，所以要保证这个文件内没有任何直接执行的代码，所有的代码都要封装成函数，供外部调用
"""
# ====================== 你只需要改这里 ======================
MODEL_PATH = "Qwen/Qwen3.5-0.8B"  # 基座 / LoRA / ReFT 模型
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 2048 # 生成长度
# ==========================================================


# 1. 加载模型 & 分词器
print(f"Loading model: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
"""

#加载评估数据集（这个函数可能还要改）


def load_eval_dataset(
    dataset_name,
    dataset_split,
    subset_size=None
    ):
    print(f"\n===== Evaluating {dataset_name} {dataset_split} =====")

    # 加载数据集
    """在这里还可以添加其他的测试集"""
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main", split=dataset_split)
    elif dataset_name == "competition_math":
        dataset = load_dataset("qwedsacf/competition_math", split="train")
        dataset = dataset.rename_columns({
            "problem": "question",   # 对应你代码的 example["question"]
            "solution": "answer"     # 对应你代码的 example["answer"]
        })
    elif dataset_name == "math":
        dataset = load_dataset("EleutherAI/hendrycks_math", 'prealgebra',split=dataset_split)
        dataset = dataset.rename_columns({
            "problem": "question",   # 对应你代码的 example["question"]
            "solution": "answer"     # 对应你代码的 example["answer"]
        })
    else:
        raise ValueError("Only dataset in evaluate.py supported")

    if subset_size is not None:
        dataset = dataset.shuffle(seed=42).select(range(subset_size))
    return dataset


def get_gold_answer(example, dataset_name):
    if "final_answer" in example:
        return example

    if dataset_name == "gsm8k":
            example["final_answer"] = extract_gsm8k_answer(example["answer"]).strip()
    elif dataset_name in ["competition_math", "math"]:
            example["final_answer"] = extract_boxed_answer(example["answer"]).strip()
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}") 
    print(example) 
    return example        



def evaluate_dataset(dataset_name, model, dataset, tokenizer, mode="eval", thinking=True, subset_size=None):
    metric = evaluate.load("exact_match")
    predictions = []
    references = []

    if subset_size is not None:
        dataset = dataset.shuffle(seed=42).select(range(min(subset_size, len(dataset))))

    for example in tqdm(dataset, desc=f"Evaluating {dataset_name}"):
        respones, pred_answer = generate_answer(
            example, model, tokenizer, mode, thinking
        )
        predictions.append(pred_answer.strip())
        gold_answer = get_gold_answer(example, dataset_name)["final_answer"]
        references.append(gold_answer.strip())

    return metric.compute(predictions=predictions, references=references)



"""
# ====================== 开始评估 ======================
if __name__ == "__main__":
    # 评估 GSM8K 测试集（资源少可以加 subset_size=50）
    #gsm8k_acc = evaluate_dataset("gsm8k", "test", model, tokenizer, subset_size=10)
    
    # 评估 MATH 测试集
    dataset = load_eval_dataset("math", "test", subset_size=1)
    #print(preprocess_function(dataset,tokenizer=tokenizer))
    math_acc = evaluate_dataset("math", model, dataset, tokenizer, "eval", False, subset_size=10)

    # 输出论文格式结果
    print("\n" + "="*50)
    print(math_acc)
    #print(f"GSM8K Test Accuracy: {gsm8k_acc:.2%}")
    #print(f"MATH Test Accuracy: {math_acc:.2%}")
    print("="*50)
"""