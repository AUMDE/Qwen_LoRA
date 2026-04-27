import torch
import re
from jinja2 import Environment, FileSystemLoader
import os 

debug = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 2048  # 生成长度
MAX_LENGTH = 1024       #这个是最大输入长度
#evaluate_dataset这个函数是评估的核心，传入参数，即可以评估

current_folder = os.path.dirname(os.path.abspath(__file__))
template_folder = os.path.join(current_folder, "templates")

env = Environment(loader=FileSystemLoader(template_folder))
template = env.get_template("0.8_chat_template.jinja")


#下面注释的是格式化输入的模板
"""
messages = [
    {
        "role": "user",
        "content": "9开根号等于多少？"
    }
]
prompt = template.render(messages=messages,add_generation_prompt=True,
tools=None,
enable_thinking=True
)
print(prompt)
"""





#prompt格式化
"""
这里一次只能处理一个个数据
example: 是单个数据包括question和answer
Mode:    是选择模式是微调，还是评估两种格式化的方式不一样
Thinking:思考模式的开关
"""
def format_prompt(example, mode, thinking=False):

    if thinking:
        system_prompt = (
            "You are a mathematics expert. Think step by step and solve the problem. "
            "Use the GSM8K format: write the reasoning first, then put the final answer after ####. "
            "For example:\n#### 3"
        )
    else:
        system_prompt = (
            "You are a mathematics expert. Solve the problem step by step. "
            "Use the GSM8K format: write the reasoning first, then put the final answer after ####. "
            "For example:\n#### 3"
        )
        """
        <system ...>
        <user ...>
        <assistant 开头>
        """
    if mode == "finetuning":
        messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]}
        ]
        Add_generation_prompt = False
    else:
        """
        <system ...>
        <user ...>
        <assistant 开头>真实答案
        """
        messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["question"]},
        ]
        Add_generation_prompt = True

    #这个功能是把上面的messages列表，按照jinja模板的格式，转换成模型输入的字符串
    prompt = template.render(
    messages=messages,
    add_generation_prompt=Add_generation_prompt, #评估时需要在prompt后面加上生成提示，微调时不需要
    tools=None,
    enable_thinking=thinking
    )    
    return prompt




#从模型输出里提取 \boxed{} 答案
#这里是正则表达式，把答案从模型的输出中提取出来
def extract_boxed_answer(text):
    if not text:
        return ""
    #找最后一个\boxed{
    key = r"\boxed{"
    start = text.rfind(key)
    if start == -1:
        return ""
    #i指向的是\boxed{后面的第一个字符
    i = start + len(key)
    depth = 1
    ans = []
    #看括号的深度
    while i < len(text):
        ch = text[i]
        if ch == "{":        
            depth += 1
            ans.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(ans).strip()
            ans.append(ch)
        else:
            ans.append(ch)   #内容字符就加入到列表里
        i += 1
    return ""


def extract_gsm8k_answer(text):
    if "####" in text:
        return text.split("####")[-1].strip()
    return text.strip()


"""
    这个函数是评估模型的时候用的
    也就是模型的输出（模型的推理和评估的tokenizer初始化参数应该是有差别的）

"""
#模型生成回答,并返回回答中的答案
def generate_answer(example, model, tokenizer, mode, thinking=False):
    prompt = format_prompt(example, mode, thinking)
    inputs = tokenizer(
        prompt,
        truncation=True,
        #padding="max_length", #评估时不需要padding，直接丢给模型就行，模型会自己处理
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(DEVICE)


    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,      #评估时不需要采样，直接生成最可能的结果
            pad_token_id=tokenizer.eos_token_id
        )
    #从模型的输出里提取答案,因为模型输出还包含了前面的prompt，所以要把prompt的部分去掉
    prompt_len = inputs["attention_mask"][0].sum().item()
    response = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    print("=====模型回答======\n", response)

    return response, extract_gsm8k_answer(response)


"""
    这里是训练时用的格式化训练数据的函数
"""
def preprocess_function(
        examples,
        tokenizer,
        max_length,
        thinking=False
    ):
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for question, answer in zip(examples["question"], examples["answer"]):
        # 1) 只包含 system + user，用来找“回答从哪里开始”
        prompt_only_example = {
            "question": question,
            "answer": ""
        }
        prompt_only = format_prompt(
            prompt_only_example, 
            mode="eval", 
            thinking=thinking
        )

        # 2) 完整训练样本：system + user + assistant(answer)
        full_example = {
            "question": question,
            "answer": answer
        }
        full_prompt = format_prompt(
            full_example, 
            mode="finetuning", 
            thinking=thinking
        )
        


        # 3) 分别分词
        prompt_only_enc = tokenizer(
            prompt_only,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        full_enc = tokenizer(
            full_prompt,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]

        # 4) 先复制一份 labels
        labels = input_ids.copy()

        # assistant 回答开始的位置
        prompt_len = sum(prompt_only_enc["attention_mask"])

        # 5) 把 prompt 部分屏蔽掉，不参与 loss
        for i in range(prompt_len):
            labels[i] = -100

        # 6) 把 padding 部分也屏蔽掉
        labels = [
            tok if mask == 1 and lab != -100 else -100
            for tok, mask, lab in zip(labels, attention_mask, labels)
        ]

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    }







if debug:
    example = {"question":"你是谁？", "answer":"我是模型", "final_answer":"我是模型"}
    print(format_prompt(example, "finetuning", False))
    prompt_only_example = {
    "question": "你是谁？",
    "answer": ""
    }
    prompt_only = format_prompt(
        prompt_only_example, 
        mode="eval", 
        thinking=False
    )
    print(prompt_only)
    print("========================== \n")
    full_example = {
        "question": "你是谁？",
        "answer": "我是模型"
    }
    full_prompt = format_prompt(
        full_example, 
        mode="finetuning", 
        thinking=False
    )
    print(full_prompt)
        