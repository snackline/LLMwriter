import requests
import json


class DeepSeekTeacher:
    def __init__(self, api_key, base_url="https://api.deepseek.com/v1"):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }

    def evaluate_poem(self, student_poem, theme):
        """使用DeepSeek API评估诗歌质量"""
        prompt = f"""
            作为专业的莎士比亚文学教授，请对以下诗歌进行详细评估并提供结构化反馈。
            
            # 评估诗歌
            主题：{theme}
            学生作品：
            {student_poem}
            
            # 评估维度及标准
            
            ## 1. 时代风格符合度 (0-10分)
            - 是否使用伊丽莎白时代英语词汇和表达
            - 是否符合文艺复兴时期的语言特征
            - 莎士比亚特有的修辞手法运用
            
            ## 2. 诗歌结构与韵律 (0-10分)
            - 韵律模式（推荐抑扬格五音步）
            - 诗行结构和分行合理性
            - 押韵 scheme 的规范性
            
            ## 3. 文学技巧运用 (0-10分)
            - 隐喻、明喻、拟人等修辞手法
            - 意象构建和象征意义
            - 语言的美学价值和创造力
            
            ## 4. 主题表达深度 (0-10分)
            - 主题表达的清晰度和连贯性
            - 情感表达的深度和真实感
            - 思想内涵的丰富性
            
            ## 5. 整体艺术价值 (0-10分)
            - 作品的完整性和统一性
            - 文学价值的综合评价
            - 改进潜力和创作亮点

        请提供具体的详细评分与修改建议（1-10分）。
        """

        data = {
            "model": "deepseek-chat",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.3
        }

        try:
            response = requests.post(f"{self.base_url}/chat/completions",
                                     headers=self.headers, json=data)
            result = response.json()
            return result['choices'][0]['message']['content']
        except Exception as e:
            print(f"API调用失败: {e}")
            return None

    def generate_correction(self, student_poem, theme, critique):
        """生成修正后的诗歌"""
        prompt = f"""
        你是一位莎士比亚诗歌专家，需要根据批评建议为学生诗歌创作改进版本。

        # 任务要求：
        1. 保持原诗的核心主题"{theme}"不变
        2. 严格遵循莎士比亚诗歌风格特点：
           - 使用抑扬格五音步（iambic pentameter）
           - 采用ABAB CDCD EFEF GG的十四行诗结构
           - 使用古典英语词汇和修辞手法（隐喻、拟人、排比等）
           - 体现文艺复兴时期的语言特色

        # 原学生作品：
        {student_poem}

        # 专业批评建议：
        {critique}

        # 改进指导：
        请针对以上批评建议，创作一个符合莎士比亚标准的改进版本。需要确保：
        - 修正原诗中的韵律和节奏问题
        - 提升诗歌的文学性和艺术表达
        - 保持主题的一致性和深度
        - 使用恰当的莎士比亚式语言表达

        请直接输出改进后的完整诗歌，不需要额外解释：
        """

        data = {
            "model": "deepseek-chat",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7
        }

        response = requests.post(f"{self.base_url}/chat/completions",
                                 headers=self.headers, json=data)
        result = response.json()
        return result['choices'][0]['message']['content']