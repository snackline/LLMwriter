import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, \
    DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import json
import os
from teacher_ds import DeepSeekTeacher


class KnowledgeDistillationTrainer:
    def __init__(self, student_model_name="Qwen/Qwen1.5-1.8B", teacher_api=None):
        # 加载模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(student_model_name)

        # 设置pad_token（如果不存在）
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.student_model = AutoModelForCausalLM.from_pretrained(
            student_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        self.teacher_api = teacher_api

        # 配置LoRA参数
        self.lora_config = LoraConfig(
            r=8,  # LoRA秩
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.student_model = get_peft_model(self.student_model, self.lora_config)

    def generate_distillation_data(self, themes, num_samples=500):
        """生成蒸馏训练数据"""
        distillation_data = []

        id = 1
        for theme in themes:
            print(id, ":", theme)
            id += 1
            for _ in range(num_samples // len(themes)):
                # 学生模型生成初始诗歌
                print("--------------------------学生模型生成初始诗歌中...---------------------------")
                student_poem = self.generate_poem(theme)
                # -----debug----
                print(student_poem)
                # 教师模型评估和修正
                print("---------------------------教师模型评估修正中...-----------------------------")
                critique = self.teacher_api.evaluate_poem(student_poem, theme)
                # -----debug----
                print(critique)
                corrected_poem = self.teacher_api.generate_correction(
                    student_poem, theme, critique
                )

                distillation_data.append({
                    "instruction": f"以莎士比亚风格创作关于{theme}的诗歌",
                    "input": "",
                    "output": corrected_poem,
                    "student_output": student_poem,
                    "critique": critique
                })

        return distillation_data

    def generate_poem(self, theme):
        """学生模型生成诗歌"""
        prompt = f"使用英语以莎士比亚风格创作关于{theme}的诗歌，严格遵循莎士比亚诗歌风格特点，并且请直接输出完整诗歌，不需要额外解释："
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.student_model.device)

        with torch.no_grad():
            outputs = self.student_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def load_distillation_data(self, data_file="distillation_data.json"):
        """从JSON文件加载蒸馏训练数据"""
        try:
            with open(data_file, "r", encoding="utf-8") as f:
                distillation_data = json.load(f)
            print(f"成功从 {data_file} 加载数据，共 {len(distillation_data)} 条样本")
            return distillation_data
        except FileNotFoundError:
            print(f"错误: 找不到数据文件 {data_file}")
            print(f"当前目录: {os.getcwd()}")
            print(f"目录内容: {os.listdir('.')}")
            return None
        except Exception as e:
            print(f"加载数据时出错: {e}")
            return None

    def prepare_training_data(self, train_data):
        """准备训练数据并进行标记化"""

        def format_training_example(example):
            """格式化训练样本"""
            # 使用Qwen的聊天格式
            text = f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
            return {"text": text}

        # 格式化所有训练样本
        formatted_data = [format_training_example(example) for example in train_data]

        # 转换为Hugging Face数据集
        dataset = Dataset.from_list(formatted_data)

        # 标记化函数
        def tokenize_function(examples):
            # 标记化文本
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors=None,  # 返回Python列表而不是tensor
            )

            # 对于因果语言模型，labels与input_ids相同
            tokenized["labels"] = tokenized["input_ids"].copy()

            return tokenized

        # 应用标记化
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )

        return tokenized_dataset

    def train(self, train_data, output_dir="./little_shakespeare"):
        """训练学生模型"""

        # 准备训练数据
        print("准备训练数据...")
        tokenized_dataset = self.prepare_training_data(train_data)

        print(f"训练样本数量: {len(tokenized_dataset)}")
        if len(tokenized_dataset) > 0:
            print(f"样本键: {tokenized_dataset[0].keys()}")

        # 设置训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=2,  # 减小batch_size避免内存问题
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            num_train_epochs=10,
            logging_steps=10,
            save_steps=500,
            bf16=True,  # 使用bfloat16而不是fp16，因为模型加载时就是bfloat16 update
            warmup_ratio=0.05,
            remove_unused_columns=True,  # 设置为True，让Trainer自动处理
            dataloader_pin_memory=False,  # 在Windows上设置为False
        )

        # 使用适合语言模型的数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # 对于因果语言模型设置为False
            pad_to_multiple_of=8,
        )

        # 创建训练器
        trainer = Trainer(
            model=self.student_model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )

        print("开始知识蒸馏训练...")
        trainer.train()
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)

        print(f"训练完成！模型已保存到 {output_dir}")


# 执行蒸馏训练
def main():
    # 初始化
    teacher_api = DeepSeekTeacher(api_key="sk-20beccddb0b74744800995adb95e1b4e")
    distiller = KnowledgeDistillationTrainer(teacher_api=teacher_api)

    # 定义训练主题
    themes = ["爱情", "命运", "时间", "权力", "死亡", "自然"]

# 生成蒸馏数据
    print("生成蒸馏训练数据...")
    distillation_data = distiller.generate_distillation_data(themes, 120)
    with open("distillation_data.json", "w", encoding="utf-8") as f:
        json.dump(distillation_data, f, ensure_ascii=False, indent=2)
    print("蒸馏数据已保存到 distillation_data.json")


    # 从文件加载蒸馏数据
    #print("从文件加载蒸馏训练数据...")
    #distillation_data = distiller.load_distillation_data("distillation_data.json")

    # 训练学生模型
    print("开始知识蒸馏训练...")
    distiller.train(distillation_data)

    print("训练完成！小莎士比亚模型已保存。")


if __name__ == "__main__":
    main()




'''

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, \
    DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import json
import os


class KnowledgeDistillationTrainer:
    def __init__(self, student_model_name="Qwen/Qwen1.5-1.8B"):
        # 加载模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(student_model_name)

        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        self.student_model = AutoModelForCausalLM.from_pretrained(
            student_model_name,
            device_map="auto"
        )

        # 配置LoRA参数
        self.lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.student_model = get_peft_model(self.student_model, self.lora_config)

    def load_distillation_data(self, data_file="distillation_data.json"):
        """从JSON文件加载蒸馏训练数据"""
        try:
            with open(data_file, "r", encoding="utf-8") as f:
                distillation_data = json.load(f)
            print(f"✅ 成功从 {data_file} 加载数据，共 {len(distillation_data)} 条样本")
            return distillation_data
        except FileNotFoundError:
            print(f"❌ 错误: 找不到数据文件 {data_file}")
            print(f"当前目录: {os.getcwd()}")
            print(f"目录内容: {os.listdir('.')}")
            return None
        except Exception as e:
            print(f"❌ 加载数据时出错: {e}")
            return None

    def prepare_training_data(self, train_data):
        """准备训练数据并进行标记化"""

        def format_training_example(example):
            """格式化训练样本"""
            # 使用Qwen的聊天格式
            text = f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
            return {"text": text}

        # 格式化所有训练样本
        formatted_data = [format_training_example(example) for example in train_data]

        # 转换为Hugging Face数据集
        dataset = Dataset.from_list(formatted_data)

        # 标记化函数 - 修复版本
        def tokenize_function(examples):
            # 首先进行标记化，不填充
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                padding='max_length',  # 不在这里填充
                max_length=512,  # 限制最大长度
                return_tensors=None,
            )

            # 对于因果语言模型，labels与input_ids相同
            tokenized["labels"] = tokenized["input_ids"].copy()

            return tokenized

        # 应用标记化
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )

        # 检查数据长度分布
        lengths = [len(item["input_ids"]) for item in tokenized_dataset]
        print(f"数据长度统计: 最小={min(lengths)}, 最大={max(lengths)}, 平均={sum(lengths) / len(lengths):.1f}")

        return tokenized_dataset

    def train(self, train_data, output_dir="./little_shakespeare"):
        """训练学生模型"""

        # 准备训练数据
        print("准备训练数据...")
        tokenized_dataset = self.prepare_training_data(train_data)

        print(f"训练样本数量: {len(tokenized_dataset)}")

        # 设置训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            num_train_epochs=10,
            logging_steps=10,
            save_steps=500,
            fp16=False,
            warmup_ratio=0.05,
            remove_unused_columns=True,
            dataloader_pin_memory=False,
            dataloader_drop_last=True,  # 添加：丢弃最后一个不完整的批次
        )

        # 使用适合语言模型的数据整理器 - 修复版本
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8,
            return_tensors="pt",  # 明确指定返回PyTorch张量
        )

        # 创建训练器
        trainer = Trainer(
            model=self.student_model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )

        print("开始知识蒸馏训练...")
        trainer.train()
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)

        print(f"训练完成！模型已保存到 {output_dir}")


# 执行蒸馏训练
def main():
    # 初始化
    distiller = KnowledgeDistillationTrainer()

    # 从文件加载蒸馏数据
    print("从文件加载蒸馏训练数据...")
    distillation_data = distiller.load_distillation_data("distillation_data.json")

    if distillation_data is None:
        print("❌ 无法加载训练数据，程序退出")
        return

    # 显示数据样本示例
    if len(distillation_data) > 0:
        print("\n数据样本示例:")
        print(f"指令: {distillation_data[0]['instruction']}")
        print(f"输出长度: {len(distillation_data[0]['output'])} 字符")
        print(f"输出预览: {distillation_data[0]['output'][:100]}...")

    # 训练学生模型
    print("开始知识蒸馏训练...")
    distiller.train(distillation_data)

    print("训练完成！小莎士比亚模型已保存。")


if __name__ == "__main__":
    main()
'''



'''
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

from teacher_ds import DeepSeekTeacher


class KnowledgeDistillationTrainer:
    def __init__(self, student_model_name="Qwen/Qwen1.5-1.8B", teacher_api=None):
        self.student_model = AutoModelForCausalLM.from_pretrained(
            student_model_name, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(student_model_name)
        self.teacher_api = teacher_api

        # 配置LoRA参数[citation:5][citation:10]
        self.lora_config = LoraConfig(
            r=8,  # LoRA秩
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.student_model = get_peft_model(self.student_model, self.lora_config)

    def generate_distillation_data(self, themes, num_samples=500):
        """生成蒸馏训练数据"""
        distillation_data = []

        id = 1
        for theme in themes:
            print(id, ":", theme)
            id += 1
            for _ in range(num_samples // len(themes)):
                # 学生模型生成初始诗歌b
                print("--------------------------学生模型生成初始诗歌中...---------------------------")
                student_poem = self.generate_poem(theme)
                #-----debug----
                print(student_poem)
                # 教师模型评估和修正
                print("---------------------------教师模型评估修正中...-----------------------------")
                critique = self.teacher_api.evaluate_poem(student_poem, theme)
                # -----debug----
                print(critique)
                corrected_poem = self.teacher_api.generate_correction(
                    student_poem, theme, critique
                )

                distillation_data.append({
                    "instruction": f"以莎士比亚风格创作关于{theme}的诗歌",
                    "input": "",
                    "output": corrected_poem,
                    "student_output": student_poem,
                    "critique": critique
                })

        return distillation_data

    def generate_poem(self, theme):
        """学生模型生成诗歌"""
        prompt = f"使用英语以莎士比亚风格创作关于{theme}的诗歌，严格遵循莎士比亚诗歌风格特点，并且请直接输出完整诗歌，不需要额外解释："
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.student_model.device)

        with torch.no_grad():
            outputs = self.student_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def train(self, train_data, output_dir="./little_shakespeare"):
        """训练学生模型"""

        # 准备训练数据集
        def tokenize_function(examples):
            # 构建提示文本
            prompts = [
                f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
                for example in examples
            ]

            # 令牌化
            tokenized = self.tokenizer(
                prompts,
                truncation=True,
                padding=True,
                max_length=1024,
                return_tensors="pt"
            )
            tokenized["labels"] = tokenized["input_ids"].clone()
            return tokenized

        # 使用ms-swift进行训练[citation:5]
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            num_train_epochs=10,
            logging_steps=10,
            save_steps=500,
            fp16=True,
            warmup_ratio=0.05,
            remove_unused_columns=False
        )

        trainer = Trainer(
            model=self.student_model,
            args=training_args,
            train_dataset=train_data,
            data_collator=lambda data: {'input_ids': torch.stack([d['input_ids'] for d in data]),
                                        'attention_mask': torch.stack([d['attention_mask'] for d in data]),
                                        'labels': torch.stack([d['input_ids'] for d in data])}
        )

        trainer.train()
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)


# 执行蒸馏训练
def main():
    # 初始化
    teacher_api = DeepSeekTeacher(api_key="sk-20beccddb0b74744800995adb95e1b4e")
    distiller = KnowledgeDistillationTrainer(teacher_api=teacher_api)

    # 定义训练主题
    themes = ["爱情", "命运", "时间", "权力", "死亡", "自然"]

    # 生成蒸馏数据
    print("生成蒸馏训练数据...")
    distillation_data = distiller.generate_distillation_data(themes, 6)

    # 训练学生模型
    print("开始知识蒸馏训练...")
    distiller.train(distillation_data)

    print("训练完成！小莎士比亚模型已保存。")


if __name__ == "__main__":
    main()
'''