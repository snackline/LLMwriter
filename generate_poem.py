import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os
from tqdm import tqdm
import time


class RobustPoetryGenerator:
    def __init__(self, model_path, model_name="原始Qwen模型", max_retries=3):
        self.model_name = model_name
        self.max_retries = max_retries
        print(f"正在加载{model_name}...")

        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )

        print(f"{model_name}加载完成！")

    def generate_poem_with_retry(self, theme, max_new_tokens=200):
        """带重试机制的诗歌生成"""
        for attempt in range(self.max_retries):
            try:
                return self.generate_poem(theme, max_new_tokens)
            except Exception as e:
                print(f"生成诗歌失败 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2)  # 等待2秒后重试
                else:
                    return f"生成失败: {str(e)}"

    def generate_poem(self, theme, max_new_tokens=200):
        """生成关于指定主题的诗歌"""
        prompt = f"<|im_start|>user\n使用英语以莎士比亚风格创作关于{theme}的诗歌，严格遵循莎士比亚诗歌风格特点，并且请直接输出完整诗歌，不需要额外解释：<|im_end|>\n<|im_start|>assistant\n"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "assistant" in generated_text:
            poem = generated_text.split("assistant")[-1].strip()
        else:
            poem = generated_text.replace(prompt, "").strip()

        return poem
def generate_paired_poems_with_progress_saving():
    """生成配对诗歌并支持进度保存"""
    themes = ["爱情", "命运", "时间", "权力", "死亡", "自然"]
    poems_per_theme = 20  # 每个主题生成20对诗歌

    # 进度文件
    progress_file = "paired_poems_progress.json"
    output_file = "paired_poems_complete.json"

    # 加载已有进度
    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
        all_poem_pairs = progress.get("poem_pairs", [])
        completed_themes = progress.get("completed_themes", {})
        print(f"检测到已有进度，已生成 {len(all_poem_pairs)} 对诗歌")
    else:
        all_poem_pairs = []
        completed_themes = {theme: 0 for theme in themes}

    try:
        # 初始化模型
        fine_tuned_generator = None
        try:
            fine_tuned_generator = RobustPoetryGenerator(
                "./little_shakespeare",
                "微调后的莎士比亚风格模型"
            )
        except Exception as e:
            print(f"无法加载微调后的模型: {e}")
            return []

        original_generator = RobustPoetryGenerator(
            "Qwen/Qwen1.5-1.8B",
            "原始Qwen模型"
        )

        # 生成配对诗歌
        print(f"\n开始生成配对诗歌...")
        
        for theme in themes:
            # 检查是否已完成该主题
            if completed_themes[theme] >= poems_per_theme:
                print(f"  主题 '{theme}' 已完成，跳过")
                continue

            print(f"  生成关于'{theme}'的配对诗歌...")
            start_count = completed_themes[theme]

            for i in tqdm(range(start_count, poems_per_theme), desc=f"{theme}"):
                try:
                    # 生成原始模型诗歌
                    original_poem = original_generator.generate_poem_with_retry(theme)
                    
                    # 生成微调模型诗歌
                    fine_tuned_poem = fine_tuned_generator.generate_poem_with_retry(theme)
                    
                    # 创建配对记录
                    poem_pair = {
                        "pair_id": f"{theme}_{i+1}",
                        "theme": theme,
                        "original_poem": original_poem,
                        "fine_tuned_poem": fine_tuned_poem,
                        "original_model": original_generator.model_name,
                        "fine_tuned_model": fine_tuned_generator.model_name,
                        "timestamp": time.time()
                    }
                    
                    all_poem_pairs.append(poem_pair)
                    completed_themes[theme] = i + 1

                    # 每生成5对保存一次进度
                    if (i + 1) % 5 == 0:
                        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
                        
                except Exception as e:
                    print(f"生成配对诗歌时严重错误（{theme} 第{i+1}对）: {e}")
                    continue

        # 最终保存
        save_paired_progress(output_file, all_poem_pairs, completed_themes, final=True)
        if os.path.exists(progress_file):
            os.remove(progress_file)  # 删除进度文件

        print(f"\n所有配对诗歌已保存到: {output_file}")
        print(f"总共生成配对诗歌数量: {len(all_poem_pairs)}")

    except KeyboardInterrupt:
        print("\n程序被中断，保存当前进度...")
        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
        print(f"进度已保存到: {progress_file}")
    except Exception as e:
        print(f"程序出错: {e}")
        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
        print(f"进度已保存到: {progress_file}")

    return all_poem_pairs
'''
def generate_paired_poems_with_progress_saving():
    """生成配对诗歌并支持进度保存"""
    themes = ["爱情", "命运", "时间", "权力", "死亡", "自然"]
    poems_per_theme = 10  # 每个主题生成多少对诗歌

    # 进度文件
    progress_file = "paired_poems_progress.json"
    output_file = "paired_poems_complete.json"

    # 加载已有进度
    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
        all_poem_pairs = progress.get("poem_pairs", [])
        completed_themes = progress.get("completed_themes", {})
        print(f"检测到已有进度，已生成 {len(all_poem_pairs)} 对诗歌")
    else:
        all_poem_pairs = []
        completed_themes = {theme: 0 for theme in themes}

    try:
        # 初始化模型
        fine_tuned_generator = None
        try:
            fine_tuned_generator = RobustPoetryGenerator(
                "./little_shakespeare",
                "微调后的莎士比亚风格模型"
            )
        except Exception as e:
            print(f"无法加载微调后的模型: {e}")
            return []

        original_generator = RobustPoetryGenerator(
            "Qwen/Qwen1.5-1.8B",
            "原始Qwen模型"
        )

        # 生成配对诗歌
        print(f"\n开始生成配对诗歌...")
        
        for theme in themes:
            # 检查是否已完成该主题
            if completed_themes[theme] >= poems_per_theme:
                print(f"  主题 '{theme}' 已完成，跳过")
                continue

            print(f"  生成关于'{theme}'的配对诗歌...")
            start_count = completed_themes[theme]

            for i in tqdm(range(start_count, poems_per_theme), desc=f"{theme}"):
                try:
                    # 生成原始模型诗歌
                    original_poem = original_generator.generate_poem_with_retry(theme)
                    
                    # 生成微调模型诗歌
                    fine_tuned_poem = fine_tuned_generator.generate_poem_with_retry(theme)
                    
                    # 创建配对记录
                    poem_pair = {
                        "pair_id": f"{theme}_{i+1}",
                        "theme": theme,
                        "original_poem": original_poem,
                        "fine_tuned_poem": fine_tuned_poem,
                        "original_model": original_generator.model_name,
                        "fine_tuned_model": fine_tuned_generator.model_name,
                        "timestamp": time.time()
                    }
                    
                    all_poem_pairs.append(poem_pair)
                    completed_themes[theme] = i + 1

                    # 每生成5对保存一次进度
                    if (i + 1) % 5 == 0:
                        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
                        
                except Exception as e:
                    print(f"生成配对诗歌时严重错误（{theme} 第{i+1}对）: {e}")
                    continue

        # 最终保存
        save_paired_progress(output_file, all_poem_pairs, completed_themes, final=True)
        if os.path.exists(progress_file):
            os.remove(progress_file)  # 删除进度文件

        print(f"\n所有配对诗歌已保存到: {output_file}")
        print(f"总共生成配对诗歌数量: {len(all_poem_pairs)}")

    except KeyboardInterrupt:
        print("\n程序被中断，保存当前进度...")
        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
        print(f"进度已保存到: {progress_file}")
    except Exception as e:
        print(f"程序出错: {e}")
        save_paired_progress(progress_file, all_poem_pairs, completed_themes)
        print(f"进度已保存到: {progress_file}")

    return all_poem_pairs
'''

def save_paired_progress(filename, poem_pairs, completed_themes, final=False):
    """保存配对诗歌生成进度"""
    progress_data = {
        "poem_pairs": poem_pairs,
        "completed_themes": completed_themes,
        "timestamp": time.time(),
        "is_final": final
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, ensure_ascii=False, indent=2)


def display_sample_pairs(poem_pairs, count=3):
    """显示诗歌对示例"""
    print("\n诗歌对示例:")
    print("=" * 60)
    
    for i, pair in enumerate(poem_pairs[:count]):
        print(f"\n示例 {i+1}:")
        print(f"  主题: {pair['theme']}")
        print(f"  配对ID: {pair['pair_id']}")
        print(f"  原始模型诗歌: {pair['original_poem'][:80]}...")
        print(f"  微调模型诗歌: {pair['fine_tuned_poem'][:80]}...")
        print("-" * 60)


def analyze_paired_poems(poem_pairs):
    """分析配对诗歌数据"""
    print("\n配对诗歌数据分析:")
    print("=" * 50)
    
    # 按主题统计
    by_theme = {}
    for pair in poem_pairs:
        theme = pair["theme"]
        by_theme[theme] = by_theme.get(theme, 0) + 1
    
    print(f"总配对诗歌数: {len(poem_pairs)}")
    print("\n按主题统计:")
    for theme, count in by_theme.items():
        print(f"  {theme}: {count} 对")
    
    # 计算平均长度
    original_lengths = [len(pair["original_poem"]) for pair in poem_pairs]
    fine_tuned_lengths = [len(pair["fine_tuned_poem"]) for pair in poem_pairs]
    
    avg_original = sum(original_lengths) / len(original_lengths)
    avg_fine_tuned = sum(fine_tuned_lengths) / len(fine_tuned_lengths)
    
    print(f"\n诗歌长度统计:")
    print(f"  原始模型平均长度: {avg_original:.1f} 字符")
    print(f"  微调模型平均长度: {avg_fine_tuned:.1f} 字符")


if __name__ == "__main__":
    # 生成配对诗歌
    poem_pairs = generate_paired_poems_with_progress_saving()
    
    if poem_pairs:
        # 显示示例
        display_sample_pairs(poem_pairs)
        
        # 分析数据
        analyze_paired_poems(poem_pairs)
        
        # 保存一个便于人工评价的简化版本
        simplified_pairs = []
        for pair in poem_pairs:
            simplified_pair = {
                "pair_id": pair["pair_id"],
                "theme": pair["theme"],
                "original": pair["original_poem"],
                "fine_tuned": pair["fine_tuned_poem"]
            }
            simplified_pairs.append(simplified_pair)
        
        with open("paired_poems_for_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(simplified_pairs, f, ensure_ascii=False, indent=2)
        
        print(f"\n已创建便于评价的简化文件: paired_poems_for_evaluation.json")
    else:
        print("未能生成任何配对诗歌")