import requests
import json
import os
import time
import re
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any

class PoetryEvaluator:
    def __init__(self, api_key: str):
        """
        初始化诗歌评价器
        
        Args:
            api_key: DeepSeek API密钥
        """
        self.api_key = api_key
        self.api_url = "https://api.deepseek.com/v1/chat/completions"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
    def evaluate_poem_pair(self, poem_pair: Dict[str, Any]) -> Dict[str, Any]:
        """
        评价一对诗歌
        
        Args:
            poem_pair: 包含两首诗歌的字典
            
        Returns:
            包含评价结果的字典
        """
        # 添加类型检查，确保输入是字典
        if not isinstance(poem_pair, dict):
            print(f"错误: poem_pair 不是字典，而是 {type(poem_pair)}")
            return self._create_error_result("输入数据格式错误")
        
        try:
            theme = poem_pair["theme"]
            original_poem = poem_pair["original_poem"]
            fine_tuned_poem = poem_pair["fine_tuned_poem"]
        except KeyError as e:
            print(f"错误: 诗歌对数据缺少必要字段: {e}")
            print(f"诗歌对数据: {poem_pair}")
            return self._create_error_result(f"数据字段缺失: {e}")
        
        prompt = f"""请你作为诗歌评价专家，对以下两首关于【{theme}】的诗歌进行专业评价。

第一首（模型一）：
{original_poem}

第二首（模型二）：
{fine_tuned_poem}

请严格按照以下要求进行评价：
1. 从诗歌的意境深度、语言优美度、情感表达、创意新颖度4个维度分别评分（每项满分10分）
2. 给出每首诗歌的综合评分（满分10分）
3. 明确指出哪首诗歌更好
4. 提供简洁的专业评语

请直接按照以下格式输出，不要有任何额外的文字：

评分：模型一-[综合评分]；模型二-[综合评分]
更好：[模型一/模型二]
意境深度：模型一-[分数]；模型二-[分数]
语言优美度：模型一-[分数]；模型二-[分数]
情感表达：模型一-[分数]；模型二-[分数]
创意新颖度：模型一-[分数]；模型二-[分数]
评语：[你的专业评语]"""
        
        data = {
            "model": "deepseek-chat",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.3,  # 较低的温度以保证评价的一致性
            "max_tokens": 500
        }
        
        try:
            response = requests.post(self.api_url, headers=self.headers, json=data, timeout=30)
            response.raise_for_status()
            result = response.json()
            evaluation_text = result["choices"][0]["message"]["content"]
            
            # 解析评价结果
            evaluation_result = self._parse_evaluation(evaluation_text)
            evaluation_result["raw_evaluation"] = evaluation_text
            
            return evaluation_result
            
        except Exception as e:
            print(f"评价诗歌对 {poem_pair.get('pair_id', '未知')} 时出错: {e}")
            return self._create_error_result(f"API调用失败: {e}")
    
    def _create_error_result(self, error_msg: str) -> Dict[str, Any]:
        """创建错误结果"""
        return {
            "original_score": 0,
            "fine_tuned_score": 0,
            "better_model": "error",
            "dimension_scores": {
                "意境深度": {"original": 0, "fine_tuned": 0},
                "语言优美度": {"original": 0, "fine_tuned": 0},
                "情感表达": {"original": 0, "fine_tuned": 0},
                "创意新颖度": {"original": 0, "fine_tuned": 0}
            },
            "critique": error_msg,
            "raw_evaluation": ""
        }
    
    def _parse_evaluation(self, evaluation_text: str) -> Dict[str, Any]:
        """
        解析API返回的评价文本
        
        Args:
            evaluation_text: API返回的评价文本
            
        Returns:
            解析后的评价结果字典
        """
        result = {
            "original_score": 0,
            "fine_tuned_score": 0,
            "better_model": "",
            "dimension_scores": {},
            "critique": ""
        }
        
        try:
            # 解析综合评分
            score_match = re.search(r'评分：模型一-([\d.]+)；模型二-([\d.]+)', evaluation_text)
            if score_match:
                result["original_score"] = float(score_match.group(1))
                result["fine_tuned_score"] = float(score_match.group(2))
            
            # 解析更好的模型
            better_match = re.search(r'更好：([^\n]+)', evaluation_text)
            if better_match:
                result["better_model"] = better_match.group(1).strip()
            
            # 解析维度评分
            dimensions = ["意境深度", "语言优美度", "情感表达", "创意新颖度"]
            result["dimension_scores"] = {}
            
            for dimension in dimensions:
                dim_match = re.search(f'{dimension}：模型一-([\d.]+)；模型二-([\d.]+)', evaluation_text)
                if dim_match:
                    result["dimension_scores"][dimension] = {
                        "original": float(dim_match.group(1)),
                        "fine_tuned": float(dim_match.group(2))
                    }
            
            # 解析评语
            critique_match = re.search(r'评语：([^\n]+)', evaluation_text)
            if critique_match:
                result["critique"] = critique_match.group(1).strip()
                
        except Exception as e:
            print(f"解析评价结果时出错: {e}")
            
        return result


def load_poem_pairs(input_file: str) -> List[Dict[str, Any]]:
    """
    安全加载诗歌对数据
    
    Args:
        input_file: 输入文件路径
        
    Returns:
        诗歌对列表
    """
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 检查数据格式
        if isinstance(data, list):
            print(f"成功加载 {len(data)} 对诗歌")
            return data
        elif isinstance(data, dict) and "poem_pairs" in data:
            # 如果是包含 poem_pairs 字段的字典
            print(f"成功加载 {len(data['poem_pairs'])} 对诗歌")
            return data["poem_pairs"]
        else:
            print(f"错误: 未知的数据格式: {type(data)}")
            return []
            
    except FileNotFoundError:
        print(f"找不到文件: {input_file}")
        return []
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        return []
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return []


def evaluate_all_poem_pairs(api_key: str, input_file: str = "paired_poems_complete.json", 
                          output_file: str = "evaluated_poems_with_scores.json"):
    """
    评价所有诗歌对并生成统计分析
    
    Args:
        api_key: DeepSeek API密钥
        input_file: 输入的诗歌对文件
        output_file: 输出的评价结果文件
    """
    # 安全加载诗歌对数据
    poem_pairs = load_poem_pairs(input_file)
    
    if not poem_pairs:
        print("没有找到可评价的诗歌对数据")
        return []
    
    # 验证数据格式
    valid_pairs = []
    for i, pair in enumerate(poem_pairs):
        if not isinstance(pair, dict):
            print(f"跳过第 {i} 条数据: 不是字典格式，而是 {type(pair)}")
            continue
        
        required_fields = ["theme", "original_poem", "fine_tuned_poem"]
        missing_fields = [field for field in required_fields if field not in pair]
        
        if missing_fields:
            print(f"跳过第 {i} 条数据: 缺少必要字段 {missing_fields}")
            continue
            
        valid_pairs.append(pair)
    
    print(f"有效诗歌对数量: {len(valid_pairs)}")
    
    # 初始化评价器
    evaluator = PoetryEvaluator(api_key)
    
    # 评价所有诗歌对
    evaluated_pairs = []
    print("开始评价诗歌对...")
    
    for i, pair in enumerate(tqdm(valid_pairs, desc="评价进度")):
        print(f"\n评价第 {i+1}/{len(valid_pairs)} 对诗歌: {pair.get('pair_id', '未知ID')}")
        
        # 评价当前诗歌对
        evaluation = evaluator.evaluate_poem_pair(pair)
        
        # 合并原始数据和评价结果
        evaluated_pair = {**pair, **evaluation}
        evaluated_pairs.append(evaluated_pair)
        
        # 每评价一对保存一次进度，避免数据丢失
        if (i + 1) % 5 == 0 or i + 1 == len(valid_pairs):
            temp_file = output_file.replace(".json", "_temp.json")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(evaluated_pairs, f, ensure_ascii=False, indent=2)
            print(f"  已保存临时进度到: {temp_file}")
        
        # 添加延迟以避免API限制
        time.sleep(2)
    
    # 最终保存
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(evaluated_pairs, f, ensure_ascii=False, indent=2)
    
    # 删除临时文件
    temp_file = output_file.replace(".json", "_temp.json")
    if os.path.exists(temp_file):
        os.remove(temp_file)
    
    print(f"评价完成！结果已保存到: {output_file}")
    
    # 生成统计分析
    if evaluated_pairs:
        generate_statistical_analysis(evaluated_pairs)
    
    return evaluated_pairs


def generate_statistical_analysis(evaluated_pairs: List[Dict[str, Any]]):
    """
    生成统计分析报告
    
    Args:
        evaluated_pairs: 评价后的诗歌对数据
    """
    if not evaluated_pairs:
        print("没有可分析的数据")
        return
    
    print("\n" + "="*60)
    print("诗歌评价统计分析报告")
    print("="*60)
    
    # 基础统计
    total_pairs = len(evaluated_pairs)
    themes = set(pair["theme"] for pair in evaluated_pairs)
    
    print(f"总评价诗歌对: {total_pairs}")
    print(f"涉及主题: {', '.join(themes)}")
    
    # 模型胜负统计
    better_model_counts = {
        "原始模型": 0,
        "微调模型": 0,
        "error": 0
    }
    
    for pair in evaluated_pairs:
        better_model = pair.get("better_model", "")
        if "原始" in better_model:
            better_model_counts["原始模型"] += 1
        elif "微调" in better_model:
            better_model_counts["微调模型"] += 1
        else:
            better_model_counts["error"] += 1
    
    print(f"\n模型胜负统计:")
    print(f"  原始模型获胜: {better_model_counts['原始模型']} 对 ({better_model_counts['原始模型']/total_pairs*100:.1f}%)")
    print(f"  微调模型获胜: {better_model_counts['微调模型']} 对 ({better_model_counts['微调模型']/total_pairs*100:.1f}%)")
    
    # 平均分统计
    original_scores = [pair["original_score"] for pair in evaluated_pairs if pair["original_score"] > 0]
    fine_tuned_scores = [pair["fine_tuned_score"] for pair in evaluated_pairs if pair["fine_tuned_score"] > 0]
    
    if original_scores and fine_tuned_scores:
        avg_original = sum(original_scores) / len(original_scores)
        avg_fine_tuned = sum(fine_tuned_scores) / len(fine_tuned_scores)
        
        print(f"\n平均分统计:")
        print(f"  原始模型平均分: {avg_original:.2f}")
        print(f"  微调模型平均分: {avg_fine_tuned:.2f}")
        print(f"  分差: {avg_fine_tuned - avg_original:+.2f}")
    
    # 按主题分析
    print(f"\n按主题分析:")
    theme_stats = {}
    
    for theme in themes:
        theme_pairs = [p for p in evaluated_pairs if p["theme"] == theme]
        if not theme_pairs:
            continue
            
        theme_original_wins = len([p for p in theme_pairs if "原始" in p.get("better_model", "")])
        theme_fine_tuned_wins = len([p for p in theme_pairs if "微调" in p.get("better_model", "")])
        
        theme_original_scores = [p["original_score"] for p in theme_pairs if p["original_score"] > 0]
        theme_fine_tuned_scores = [p["fine_tuned_score"] for p in theme_pairs if p["fine_tuned_score"] > 0]
        
        if theme_original_scores and theme_fine_tuned_scores:
            theme_avg_original = sum(theme_original_scores) / len(theme_original_scores)
            theme_avg_fine_tuned = sum(theme_fine_tuned_scores) / len(theme_fine_tuned_scores)
            
            theme_stats[theme] = {
                "count": len(theme_pairs),
                "original_wins": theme_original_wins,
                "fine_tuned_wins": theme_fine_tuned_wins,
                "avg_original": theme_avg_original,
                "avg_fine_tuned": theme_avg_fine_tuned
            }
            
            print(f"  {theme}: {len(theme_pairs)}对, "
                  f"原始胜: {theme_original_wins}, "
                  f"微调胜: {theme_fine_tuned_wins}, "
                  f"原始均分: {theme_avg_original:.2f}, "
                  f"微调均分: {theme_avg_fine_tuned:.2f}")
    
    # 保存详细统计结果
    save_detailed_stats(evaluated_pairs, theme_stats)


def save_detailed_stats(evaluated_pairs: List[Dict[str, Any]], theme_stats: Dict):
    """
    保存详细统计结果
    
    Args:
        evaluated_pairs: 评价后的诗歌对数据
        theme_stats: 主题统计信息
    """
    stats_report = {
        "summary": {
            "total_pairs": len(evaluated_pairs),
            "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "theme_statistics": theme_stats,
        "detailed_scores": [
            {
                "pair_id": pair["pair_id"],
                "theme": pair["theme"],
                "original_score": pair["original_score"],
                "fine_tuned_score": pair["fine_tuned_score"],
                "better_model": pair["better_model"],
                "critique": pair.get("critique", "")
            }
            for pair in evaluated_pairs
        ]
    }
    
    with open("detailed_evaluation_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats_report, f, ensure_ascii=False, indent=2)
    
    print(f"详细统计结果已保存为: detailed_evaluation_statistics.json")


def debug_data_structure(input_file: str):
    """
    调试数据文件结构
    
    Args:
        input_file: 输入文件路径
    """
    print(f"\n调试数据文件: {input_file}")
    print("="*50)
    
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            content = f.read()
            data = json.loads(content)
        
        print(f"数据整体类型: {type(data)}")
        
        if isinstance(data, list):
            print(f"数据是列表，包含 {len(data)} 个元素")
            if data:
                print(f"第一个元素的类型: {type(data[0])}")
                print(f"第一个元素的内容: {data[0]}")
        elif isinstance(data, dict):
            print(f"数据是字典，键: {list(data.keys())}")
            for key, value in data.items():
                print(f"  {key}: 类型={type(value)}")
                if isinstance(value, list):
                    print(f"    {key} 包含 {len(value)} 个元素")
                    if value:
                        print(f"    第一个元素类型: {type(value[0])}")
        else:
            print(f"未知数据类型: {type(data)}")
            
    except Exception as e:
        print(f"调试时出错: {e}")


def main():
    """
    主函数
    """
    # 配置API密钥
    API_KEY = "sk-20beccddb0b74744800995adb95e1b4e"  # 请替换为你的实际API密钥
    
    # 输入输出文件配置
    INPUT_FILE = "paired_poems_complete.json"  # 输入的诗歌对文件
    OUTPUT_FILE = "evaluated_poems_with_scores.json"  # 输出的评价结果文件
    
    print("开始诗歌评价流程...")
    print(f"输入文件: {INPUT_FILE}")
    print(f"输出文件: {OUTPUT_FILE}")
    
    # 首先调试数据文件结构
    debug_data_structure(INPUT_FILE)
    
    # 执行评价
    evaluated_pairs = evaluate_all_poem_pairs(
        api_key=API_KEY,
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE
    )
    
    print("\n评价流程完成！")
    if evaluated_pairs:
        print("生成的文件:")
        print("  1. evaluated_poems_with_scores.json - 包含详细评价结果的诗歌对数据")
        print("  2. detailed_evaluation_statistics.json - 详细统计报告")
    else:
        print("未生成任何评价结果，请检查输入数据和API配置")


if __name__ == "__main__":
    main()