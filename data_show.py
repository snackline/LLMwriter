import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from typing import Dict, List, Any
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class PoetryEvaluationAnalyzer:
    def __init__(self, data_file: str):
        """
        初始化诗歌评价分析器
        
        Args:
            data_file: 评价数据文件路径
        """
        self.data_file = data_file
        self.data = self.load_data()
        
    def load_data(self) -> List[Dict[str, Any]]:
        """
        加载评价数据
        
        Returns:
            评价数据列表
        """
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"成功加载 {len(data)} 条评价数据")
            return data
        except FileNotFoundError:
            print(f"错误: 找不到文件 {self.data_file}")
            return []
        except json.JSONDecodeError as e:
            print(f"错误: JSON解析失败 - {e}")
            return []
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """
        生成数据汇总报告
        
        Returns:
            汇总报告字典
        """
        if not self.data:
            print("没有数据可分析")
            return {}
        
        # 基础统计
        total_pairs = len(self.data)
        themes = list(set(item['theme'] for item in self.data))
        
        # 评分统计
        original_scores = [item['original_score'] for item in self.data]
        fine_tuned_scores = [item['fine_tuned_score'] for item in self.data]
        
        avg_original = np.mean(original_scores)
        avg_fine_tuned = np.mean(fine_tuned_scores)
        
        # 模型偏好统计
        better_model_counts = {'原始模型': 0, '微调模型': 0, '平局': 0}
        for item in self.data:
            better_model = item.get('better_model', '')
            if '原始' in better_model or '模型一' in better_model:
                better_model_counts['原始模型'] += 1
            elif '微调' in better_model or '模型二' in better_model:
                better_model_counts['微调模型'] += 1
            else:
                better_model_counts['平局'] += 1
        
        # 按主题统计
        theme_stats = {}
        for theme in themes:
            theme_items = [item for item in self.data if item['theme'] == theme]
            theme_original_scores = [item['original_score'] for item in theme_items]
            theme_fine_tuned_scores = [item['fine_tuned_score'] for item in theme_items]
            
            theme_stats[theme] = {
                'count': len(theme_items),
                'avg_original': np.mean(theme_original_scores),
                'avg_fine_tuned': np.mean(theme_fine_tuned_scores),
                'score_difference': np.mean(theme_fine_tuned_scores) - np.mean(theme_original_scores)
            }
        
        summary = {
            'total_pairs': total_pairs,
            'themes': themes,
            'score_statistics': {
                'avg_original': avg_original,
                'avg_fine_tuned': avg_fine_tuned,
                'score_difference': avg_fine_tuned - avg_original,
                'std_original': np.std(original_scores),
                'std_fine_tuned': np.std(fine_tuned_scores)
            },
            'preference_statistics': better_model_counts,
            'theme_statistics': theme_stats
        }
        
        return summary
    
    def create_score_comparison_chart(self, save_path: str = 'score_comparison.png'):
        """
        创建评分比较图
        
        Args:
            save_path: 保存路径
        """
        if not self.data:
            print("没有数据可生成图表")
            return
        
        # 准备数据
        themes = list(set(item['theme'] for item in self.data))
        original_scores_by_theme = {}
        fine_tuned_scores_by_theme = {}
        
        for theme in themes:
            theme_items = [item for item in self.data if item['theme'] == theme]
            original_scores_by_theme[theme] = [item['original_score'] for item in theme_items]
            fine_tuned_scores_by_theme[theme] = [item['fine_tuned_score'] for item in theme_items]
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 图表1: 各主题平均分对比
        theme_avg_original = [np.mean(original_scores_by_theme[theme]) for theme in themes]
        theme_avg_fine_tuned = [np.mean(fine_tuned_scores_by_theme[theme]) for theme in themes]
        
        x = np.arange(len(themes))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, theme_avg_original, width, label='原始模型', 
                       color='#FF6B6B', alpha=0.8)
        bars2 = ax1.bar(x + width/2, theme_avg_fine_tuned, width, label='微调模型', 
                       color='#4ECDC4', alpha=0.8)
        
        ax1.set_xlabel('主题')
        ax1.set_ylabel('平均评分')
        ax1.set_title('各主题模型评分对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(themes, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{height:.1f}', ha='center', va='bottom')
        
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{height:.1f}', ha='center', va='bottom')
        
        # 图表2: 整体评分分布
        all_original_scores = [item['original_score'] for item in self.data]
        all_fine_tuned_scores = [item['fine_tuned_score'] for item in self.data]
        
        ax2.hist([all_original_scores, all_fine_tuned_scores], 
                bins=10, alpha=0.7, label=['原始模型', '微调模型'],
                color=['#FF6B6B', '#4ECDC4'])
        ax2.set_xlabel('评分')
        ax2.set_ylabel('频次')
        ax2.set_title('评分分布直方图')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"评分比较图已保存为: {save_path}")
    
    def create_preference_chart(self, save_path: str = 'model_preference.png'):
        """
        创建模型偏好图
        
        Args:
            save_path: 保存路径
        """
        if not self.data:
            print("没有数据可生成图表")
            return
        
        # 统计模型偏好
        better_model_counts = {'原始模型': 0, '微调模型': 0, '平局': 0}
        for item in self.data:
            better_model = item.get('better_model', '')
            if '原始' in better_model or '模型一' in better_model:
                better_model_counts['原始模型'] += 1
            elif '微调' in better_model or '模型二' in better_model:
                better_model_counts['微调模型'] += 1
            else:
                better_model_counts['平局'] += 1
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 图表1: 偏好饼图
        labels = list(better_model_counts.keys())
        sizes = list(better_model_counts.values())
        colors = ['#FF6B6B', '#4ECDC4', '#95A5A6']
        
        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors, 
                                          autopct='%1.1f%%', startangle=90)
        
        # 美化饼图文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax1.set_title('模型偏好分布')
        
        # 图表2: 各主题偏好条形图
        themes = list(set(item['theme'] for item in self.data))
        theme_preferences = {}
        
        for theme in themes:
            theme_items = [item for item in self.data if item['theme'] == theme]
            theme_original_wins = 0
            theme_fine_tuned_wins = 0
            theme_ties = 0
            
            for item in theme_items:
                better_model = item.get('better_model', '')
                if '原始' in better_model or '模型一' in better_model:
                    theme_original_wins += 1
                elif '微调' in better_model or '模型二' in better_model:
                    theme_fine_tuned_wins += 1
                else:
                    theme_ties += 1
            
            theme_preferences[theme] = {
                '原始模型': theme_original_wins,
                '微调模型': theme_fine_tuned_wins,
                '平局': theme_ties
            }
        
        # 准备堆叠条形图数据
        x = np.arange(len(themes))
        original_wins = [theme_preferences[theme]['原始模型'] for theme in themes]
        fine_tuned_wins = [theme_preferences[theme]['微调模型'] for theme in themes]
        ties = [theme_preferences[theme]['平局'] for theme in themes]
        
        ax2.bar(x, original_wins, label='原始模型获胜', color='#FF6B6B')
        ax2.bar(x, fine_tuned_wins, bottom=original_wins, label='微调模型获胜', color='#4ECDC4')
        ax2.bar(x, ties, bottom=np.array(original_wins) + np.array(fine_tuned_wins), 
               label='平局', color='#95A5A6')
        
        ax2.set_xlabel('主题')
        ax2.set_ylabel('数量')
        ax2.set_title('各主题模型偏好分布')
        ax2.set_xticks(x)
        ax2.set_xticklabels(themes, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"模型偏好图已保存为: {save_path}")
    
    def create_detailed_analysis(self, save_path: str = 'detailed_analysis.png'):
        """
        创建详细分析图
        
        Args:
            save_path: 保存路径
        """
        if not self.data:
            print("没有数据可生成图表")
            return
        
        # 创建综合图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 图表1: 评分散点图
        original_scores = [item['original_score'] for item in self.data]
        fine_tuned_scores = [item['fine_tuned_score'] for item in self.data]
        
        ax1.scatter(original_scores, fine_tuned_scores, alpha=0.6, color='#3498DB')
        ax1.plot([0, 10], [0, 10], 'r--', alpha=0.8)  # 对角线
        ax1.set_xlabel('原始模型评分')
        ax1.set_ylabel('微调模型评分')
        ax1.set_title('评分散点图')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 10)
        ax1.set_ylim(0, 10)
        
        # 图表2: 评分提升分布
        score_differences = [item['fine_tuned_score'] - item['original_score'] for item in self.data]
        
        ax2.hist(score_differences, bins=15, color='#9B59B6', alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', label='零分界线')
        ax2.axvline(x=np.mean(score_differences), color='green', linestyle='-', 
                   label=f'平均提升: {np.mean(score_differences):.2f}')
        ax2.set_xlabel('评分提升 (微调 - 原始)')
        ax2.set_ylabel('频次')
        ax2.set_title('评分提升分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 图表3: 各主题评分提升
        themes = list(set(item['theme'] for item in self.data))
        theme_improvements = []
        
        for theme in themes:
            theme_items = [item for item in self.data if item['theme'] == theme]
            improvements = [item['fine_tuned_score'] - item['original_score'] for item in theme_items]
            theme_improvements.append(np.mean(improvements))
        
        colors = ['green' if x > 0 else 'red' for x in theme_improvements]
        bars = ax3.bar(themes, theme_improvements, color=colors, alpha=0.7)
        ax3.set_xlabel('主题')
        ax3.set_ylabel('平均评分提升')
        ax3.set_title('各主题平均评分提升')
        ax3.set_xticklabels(themes, rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height > 0 else -0.3),
                    f'{height:.2f}', ha='center', va='bottom' if height > 0 else 'top',
                    fontweight='bold')
        
        # 图表4: 胜率分析
        themes = list(set(item['theme'] for item in self.data))
        win_rates = []
        
        for theme in themes:
            theme_items = [item for item in self.data if item['theme'] == theme]
            fine_tuned_wins = sum(1 for item in theme_items 
                                if '微调' in item.get('better_model', '') or '模型二' in item.get('better_model', ''))
            win_rate = fine_tuned_wins / len(theme_items) * 100
            win_rates.append(win_rate)
        
        ax4.bar(themes, win_rates, color='#E67E22', alpha=0.7)
        ax4.set_xlabel('主题')
        ax4.set_ylabel('微调模型胜率 (%)')
        ax4.set_title('各主题微调模型胜率')
        ax4.set_xticklabels(themes, rotation=45)
        ax4.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for i, v in enumerate(win_rates):
            ax4.text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"详细分析图已保存为: {save_path}")
    
    def generate_text_report(self, save_path: str = 'evaluation_summary.txt'):
        """
        生成文本报告
        
        Args:
            save_path: 保存路径
        """
        if not self.data:
            print("没有数据可生成报告")
            return
        
        summary = self.generate_summary_report()
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("诗歌评价分析报告\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("基础统计:\n")
            f.write(f"  总评价诗歌对: {summary['total_pairs']}\n")
            f.write(f"  涉及主题: {', '.join(summary['themes'])}\n\n")
            
            f.write("评分统计:\n")
            score_stats = summary['score_statistics']
            f.write(f"  原始模型平均分: {score_stats['avg_original']:.2f}\n")
            f.write(f"  微调模型平均分: {score_stats['avg_fine_tuned']:.2f}\n")
            f.write(f"  平均分差: {score_stats['score_difference']:+.2f}\n")
            f.write(f"  原始模型标准差: {score_stats['std_original']:.2f}\n")
            f.write(f"  微调模型标准差: {score_stats['std_fine_tuned']:.2f}\n\n")
            
            f.write("模型偏好统计:\n")
            pref_stats = summary['preference_statistics']
            total = sum(pref_stats.values())
            f.write(f"  原始模型获胜: {pref_stats['原始模型']} 对 ({pref_stats['原始模型']/total*100:.1f}%)\n")
            f.write(f"  微调模型获胜: {pref_stats['微调模型']} 对 ({pref_stats['微调模型']/total*100:.1f}%)\n")
            f.write(f"  平局: {pref_stats['平局']} 对 ({pref_stats['平局']/total*100:.1f}%)\n\n")
            
            f.write("各主题详细统计:\n")
            theme_stats = summary['theme_statistics']
            for theme, stats in theme_stats.items():
                f.write(f"  {theme}:\n")
                f.write(f"    样本数: {stats['count']}\n")
                f.write(f"    原始模型平均分: {stats['avg_original']:.2f}\n")
                f.write(f"    微调模型平均分: {stats['avg_fine_tuned']:.2f}\n")
                f.write(f"    平均分差: {stats['score_difference']:+.2f}\n\n")
            
            # 结论
            f.write("分析结论:\n")
            if score_stats['score_difference'] > 0:
                f.write("  ✓ 微调模型在整体评分上优于原始模型\n")
            else:
                f.write("  ✗ 原始模型在整体评分上优于微调模型\n")
            
            if pref_stats['微调模型'] > pref_stats['原始模型']:
                f.write("  ✓ 微调模型在偏好比较中更受欢迎\n")
            else:
                f.write("  ✗ 原始模型在偏好比较中更受欢迎\n")
        
        print(f"文本报告已保存为: {save_path}")


def main():
    """
    主函数
    """
    # 配置文件路径
    DATA_FILE = "evaluated_poems_with_scores.json"
    
    # 检查文件是否存在
    if not os.path.exists(DATA_FILE):
        print(f"错误: 找不到数据文件 {DATA_FILE}")
        print("请确保文件存在且路径正确")
        return
    
    # 初始化分析器
    analyzer = PoetryEvaluationAnalyzer(DATA_FILE)
    
    if not analyzer.data:
        print("无法加载数据，程序退出")
        return
    
    # 生成汇总报告
    print("生成数据汇总报告...")
    summary = analyzer.generate_summary_report()
    
    # 生成图表
    print("生成评分比较图...")
    analyzer.create_score_comparison_chart("score_comparison.png")
    
    print("生成模型偏好图...")
    analyzer.create_preference_chart("model_preference.png")
    
    print("生成详细分析图...")
    analyzer.create_detailed_analysis("detailed_analysis.png")
    
    print("生成文本报告...")
    analyzer.generate_text_report("evaluation_summary.txt")
    
    print("\n分析完成！生成的文件:")
    print("  1. score_comparison.png - 评分比较图")
    print("  2. model_preference.png - 模型偏好图")
    print("  3. detailed_analysis.png - 详细分析图")
    print("  4. evaluation_summary.txt - 文本汇总报告")
    
    # 在控制台显示关键统计信息
    print("\n关键统计信息:")
    print(f"总评价诗歌对: {summary['total_pairs']}")
    print(f"原始模型平均分: {summary['score_statistics']['avg_original']:.2f}")
    print(f"微调模型平均分: {summary['score_statistics']['avg_fine_tuned']:.2f}")
    print(f"平均分差: {summary['score_statistics']['score_difference']:+.2f}")
    
    pref_stats = summary['preference_statistics']
    total = sum(pref_stats.values())
    print(f"微调模型胜率: {pref_stats['微调模型']/total*100:.1f}%")


if __name__ == "__main__":
    main()