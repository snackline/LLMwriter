
'''
import json
from datasets import load_dataset


# 加载并预处理莎士比亚数据集
def preprocess_shakespeare_data(raw_text):
    """
    预处理原始莎士比亚文本，提取对话和诗歌片段
    基于莎士比亚数据集的特殊格式进行处理[citation:7]
    """
    plays = []
    current_play = {"title": "", "lines": []}

    for line in raw_text.split('\n'):
        # 检测新剧本开始[citation:7]
        if "by William Shakespeare" in line:
            if current_play["title"]:
                plays.append(current_play)
            current_play = {"title": line.strip(), "lines": []}
        # 提取角色对话[citation:7]
        elif re.match(r'^  [A-Z][A-Z ]*\.', line):
            character, dialogue = re.match(r'^  ([A-Z][A-Z ]*)\. (.*)', line).groups()
            current_play["lines"].append({"character": character, "text": dialogue})

    return plays


# 构建训练数据
def build_training_data(plays, num_samples=1000):
    training_data = []

    for play in plays:
        for i, line in enumerate(play["lines"]):
            # 构建instruction-output对
            instruction = f"以莎士比亚风格创作关于{line['character']}情感的诗歌"
            output = line["text"]

            training_data.append({
                "instruction": instruction,
                "input": "",
                "output": output
            })

    return training_data[:num_samples]


# 保存训练数据
def save_training_data(training_data, file_path="train.jsonl"):
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in training_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


# 执行数据处理
with open("shakespeare.txt", "r", encoding="utf-8") as file:
    raw_text = file.read()
plays = preprocess_shakespeare_data(raw_text)
training_data = build_training_data(plays, 1000)
save_training_data(training_data, "shakespeare_train.jsonl")
'''