import os
import pandas as pd
import zipfile
import json

def format_context(content_json):
    data = json.loads(content_json) if isinstance(content_json, str) else content_json
    titles = data['title']
    sentences_list = data['sentences']
    
    context_parts = []
    for title, sentences in zip(titles, sentences_list):
        # 将每个段落拼接成 "Title: ... 内容"
        para = f"{title}: " + " ".join(sentences)
        context_parts.append(para)
    
    return "\n\n".join(context_parts)

def sample_random(
    n_samples=50,
    datasets_dir="./mmlu_data/all/test-00000-of-00001.parquet",
    source="mmlu",
    seed=42,
    sample_all=False,
):
    """
    从整个数据集中随机抽取 n_samples 条记录，使用固定随机种子 seed 保证可复现。
    会根据 output_dir 后缀自动选择输出格式（csv/parquet/jsonl）。
    """
    all_samples = []
    sampled =pd.DataFrame()
    # 读取数据（自动识别 parquet/csv/jsonl 等常见格式也可以按需扩展）
    ext_in = os.path.splitext(datasets_dir)[1].lower()
    if ext_in in (".parquet", ".pq"):
        df = pd.read_parquet(datasets_dir)
    elif ext_in == ".csv":
        df = pd.read_csv(datasets_dir)
    elif ext_in == ".jsonl":
        df = pd.read_json(datasets_dir, lines=True)
    elif ext_in == ".zip":
        # 处理 zip 压缩包，假设里面只有一个文件
        with zipfile.ZipFile(datasets_dir, 'r') as z:
            file_list = z.namelist()
            # 筛选出test文件
            test_files = [f for f in file_list if 'test' in f and f.endswith('.csv')]
            # print(f"找到 {len(test_files)} 个测试文件")
            
            for file_path in test_files:
                try:
                    # 提取科目名（ability）
                    subject = os.path.basename(file_path).replace('_test.csv', '').replace('.csv', '')
                    # 读取CSV
                    with z.open(file_path) as f:
                        df = pd.read_csv(f, encoding='utf-8')
                    # 随机抽样
                    
                    sampled=pd.concat([sampled, df.sample(n=20, random_state=42)], ignore_index=True)
                except Exception as e:
                    print(f"⚠️ {file_path}: {e}")
    else:
        # 默认尝试 parquet
        df = pd.read_parquet(datasets_dir)
    
    # 若样本总数少于 n_samples，按总数抽取（等价于全取）
    if len(sampled)==0  :
        if sample_all:
            sampled = df
        else:
            k = min(n_samples, len(df))
            sampled = df.sample(n=k, random_state=seed)
    # 转换数据格式
    if source.lower() in ['cmmlu','aclue']:
        print(f"Sampling from {source} dataset with {len(sampled)} samples.")
        for _, row in sampled.iterrows():
            # 组合question: 题目 + 选项
                question_text = row['Question'] + '\n'
                question_text += f"A. {row['A']}\n"
                question_text += f"B. {row['B']}\n"
                question_text += f"C. {row['C']}\n"
                question_text += f"D. {row['D']}"
                
                # 提取choices (只保留选项字母)
                answer = row['Answer'].strip().upper()  # 确保是大写字母
                
                all_samples.append({
                    'question': question_text,
                    'choices': answer,  # A, B, C, 或 D
                    'ability': subject,
                    'source': source
                })
    elif source.lower() == 'mmlu':
        for _, row in sampled.iterrows():
            # 构建选项
            options = []
            for i in range(len(row['choices'])):
                option_letter = chr(65 + i)  # A, B, C, D...
                options.append(f"{option_letter}. {row['choices'][i]}")
            
            # 组合问题和选项
            question = row['question'] + "\n" + "\n".join(options)
            all_samples.append({
                'question': question,
                'choices': chr(65 + row['answer']),  # 正确答案（A/B/C/D）
                'source': source
            })
    elif source.lower() == 'gsm8k':
        for _, row in sampled.iterrows():
            answer_text = row['answer']
            
            # 提取####后面的最终答案
            if '####' in answer_text:
                final_answer = answer_text.split('####')[-1].strip()
            else:
                final_answer = ""
            
            all_samples.append({
                'question': row['question'],
                'choices': final_answer,
                'source': source
            })
    elif source.lower() == 'ceval':
        for _, row in sampled.iterrows():
                # 组合question和选项
                question_text = row['question'] + '\n'
                question_text += f"A. {row['A']}\n"
                question_text += f"B. {row['B']}\n"
                question_text += f"C. {row['C']}\n"
                question_text += f"D. {row['D']}"
                
                all_samples.append({
                    'question': question_text,
                    'choices': row['answer'],
                    'source': source
                })
    elif source.lower() == 'squad':
        for _, row in sampled.iterrows():
            # 组合问题和上下文
            
            # 提取答案（取第一个答案）
            if row['answers']['text']:
                answer = row['answers']['text'][0]
            else:
                answer = ""
            
            all_samples.append({
                'question': row['question'],
                'content': row['context'],
                'choices': answer,
                'source': source
            }) 
    elif source.lower() == 'math-500':
        for _, row in sampled.iterrows():
            all_samples.append({
                'question': row['problem'],
                'choices': row['answer'],
                'source': source
            })

    elif source.lower() == 'hotpot_qa':
        for _, row in sampled.iterrows():
            # print(row)
            all_samples.append({
                'question': row['question'],
                'content':  format_context(row['context']),
                'choices': row['answer'],
                'source': source
            })            
    # 保存输出
    # os.makedirs(os.path.dirname(output_dir) or ".", exist_ok=True)
    # ext_out = os.path.splitext(output_dir)[1].lower()
    # if ext_out == ".csv":
    #     sampled.to_csv(output_dir, index=False)
    # elif ext_out in (".parquet", ".pq"):
    #     sampled.to_parquet(output_dir, index=False)
    # elif ext_out == ".jsonl":
    #     sampled.to_json(output_dir, orient="records", lines=True, force_ascii=False)
    # else:
    #     sampled.to_csv(output_dir, index=False)  # 默认 CSV

    return all_samples

# 使用示例
# if __name__ == "__main__":
#     sampled_df = sample_random(
#         n_samples=50,
#         datasets_dir="./mmlu_data/all/test-00000-of-00001.parquet",
#         output_dir="./sampled_data.csv",
#         seed=2024
#     )
#     print("Sampled shape:", sampled_df.shape)