import requests
import math
import random
import time
import json
import utils
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import logging
from openai import OpenAI
from typing import Dict, List, Tuple, Optional
import pdb
import re
import torch.nn as nn
from collections import Counter, deque,defaultdict
import torch
from sklearn.metrics.pairwise import cosine_similarity
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pathlib import Path
# from utils.loop_detector import LoopDetector
from utils.FFT_detector import DualWindowDetector
from utils.experiment_trace import trace_generation, timed_detector
from utils.cra_branch import choose_and_record, select_and_record
# 获取配置好的日志记录器
def find_longest_common_prefix_max_prob(strings_with_probs: List[Tuple[str, float]]) -> Tuple[str, float]:
    """
    找出所有字符串的最长公共前缀，如果有多个相同长度的前缀，选择平均概率最大的
    
    参数:
        strings_with_probs: [(字符串, 概率), ...] 的列表
    
    返回:
        (最长公共前缀, 平均概率)
    """
    if not strings_with_probs:
        return "", 0.0
    
    # 生成所有可能的前缀及其概率
    all_prefixes = []
    
    for string, prob in strings_with_probs:
        prefixes = {}
        # 生成所有前缀（包括空字符串和完整字符串）
        for i in range(len(string) + 1):
            prefix = string[:i]
            prefixes[prefix] = prob
        all_prefixes.append(prefixes)
    
    # 找出所有字符串都包含的前缀（交集）
    common_prefixes = set(all_prefixes[0].keys())
    
    for prefixes in all_prefixes[1:]:
        common_prefixes &= set(prefixes.keys())
    
    if not common_prefixes:
        return "", 0.0
    
    # 按长度分组，找最长的
    max_length = max(len(p) for p in common_prefixes)
    longest_prefixes = [p for p in common_prefixes if len(p) == max_length]
    
    # 如果只有一个最长前缀，直接返回
    if len(longest_prefixes) == 1:
        prefix = longest_prefixes[0]
        probs = [prefixes[prefix] for prefixes in all_prefixes]
        avg_prob = sum(probs) / len(probs)
        return prefix, avg_prob
    
    # 如果有多个相同长度的最长前缀，选择平均概率最大的
    best_prefix = ""
    max_avg_prob = 0.0
    
    for prefix in longest_prefixes:
        probs = [prefixes[prefix] for prefixes in all_prefixes]
        avg_prob = sum(probs) / len(probs)
        
        if avg_prob > max_avg_prob:
            max_avg_prob = avg_prob
            best_prefix = prefix
    
    return best_prefix, max_avg_prob

def calculate_perplexity(model, tokenizer, text):
    """
    计算给定文本的困惑度
    :param model: 预训练模型
    :param tokenizer: 分词器
    :param text: 输入文本
    :return: 困惑度值
    """
    input_ids = tokenizer(text, return_tensors="pt").input_ids
    input_ids = input_ids.to(model.device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    loss = outputs.loss
    perplexity = torch.exp(loss)
    return perplexity.item()

def find_all_common_prefixes_sorted(strings_with_probs: List[Tuple[str, float]]) -> List[Tuple[str, float, int]]:
    """
    返回所有公共前缀，按长度降序、平均概率降序排列
    
    返回:
        [(前缀, 平均概率, 长度), ...] 的列表
    """
    if not strings_with_probs:
        return []
    
    # 生成所有前缀
    all_prefixes = []
    
    for string, prob in strings_with_probs:
        prefixes = {}
        for i in range(len(string) + 1):
            prefix = string[:i]
            prefixes[prefix] = prob
        all_prefixes.append(prefixes)
    
    # 找交集
    common_prefixes = set(all_prefixes[0].keys())
    for prefixes in all_prefixes[1:]:
        common_prefixes &= set(prefixes.keys())
    
    # 计算每个公共前缀的平均概率
    result = []
    for prefix in common_prefixes:
        probs = [prefixes[prefix] for prefixes in all_prefixes]
        avg_prob = sum(probs) / len(probs)
        result.append((prefix, avg_prob, len(prefix)))
    
    # 先按长度降序，再按平均概率降序
    result.sort(key=lambda x: (x[2], x[1]), reverse=True)
    
    return result
# current_dir = os.path.dirname(os.path.abspath(__file__))              # /src/models
# src_dir = os.path.dirname(current_dir)                                # /src
# project_root = src_dir  
# sys.path.insert(0, project_root)
# from utils.prompt import prompts
VOCAB_SIZE = 50257  # GPT-2 的词汇表大小
logger = logging.getLogger(__name__)
args = {
        'n_predict': 5000,
        'temperature': 0.7,
        'top_p': 1,
        'top_k': 10,
        'min_p': 0.0, 
        'max_len': 5000,
        'n_probs': VOCAB_SIZE, 
        'max_tokens': 5000,
        'post_sampling_probs' : True,
        "min_keep":0,
        'stream': False,
        'return_tokens':True,
        'post_sampling_probs': True,
        "stop": [],  # 移除停止词，让模型完整生成
        "ignore_eos": False,
        "repeat_penalty": 1.1,
        # "repeat_last_n": 64,
        # 采样器顺序
        "samplers": ["top_k", "top_p", "temperature"]
    } 

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from models.config import load_models
data_path = os.path.join(project_root, 'data/gsm8k/main', 'train-00000-of-00001.parquet')
# abilities = [
#     "Reasoning", "Understanding", "Generation", "Information retrieval", 
#     "Multidisciplinary knowledge", "Emotion understanding and expression", 
#     "Adaptability and robustness", "Interactive", "Ethical and moral consideration", 
#     "Mathematical calculation", "Data analysis", "Symbolic processing", 
#     "Geometric and spatial reasoning", "Programming and algorithms", 
#     "Scientific knowledge application", "Technical documentation understanding", 
#     "Current affairs and common knowledge", "Cultural understanding", 
#     "Language conversion", "Music and art understanding", 
#     "Editing and proofreading", "Prediction and hypothesis testing", 
#     "Inference", "Decision support", "Content summarization"
# ]
abilities = [
    # 基础能力层
    "Language Processing",        # 语言转换、编辑、语法
    "Mathematical Reasoning",     # 数学计算、逻辑推理
    "Knowledge Retrieval",        # 事实性知识查询
    
    # 理解层
    "Content Comprehension",      # 文本/图像/音频理解
    "Context Reasoning",          # 推理、因果关系
    
    # 应用层
    "Content Generation",         # 创作、生成
    "Data Analysis",              # 数据处理、统计分析
    "Decision Support",           # 建议、预测、规划
    
    # 专业领域
    "Domain Expertise",           # 科学、技术、艺术等专业知识
]
import re

def extract(pred_text, source="gsm8k"):
    """
    提取答案。
    支持：
      0) <boxed>...</boxed>
      1) \\boxed{...}
      2) <answer>...</answer>
      3) 任务相关答案模式
      4) 兜底提取
    """
    if pred_text is None:
        return None

    pred_text = str(pred_text)
    text = pred_text.strip()

    if source in ["cmmlu", "mmlu", "aclue"]:
        # 0) <boxed>...</boxed>
        boxed_tag_match = re.search(
            r'<box(?:ed)?\s*>\s*(.*?)\s*</box(?:ed)?\s*>',
            text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if boxed_tag_match:
            ans = boxed_tag_match.group(1).strip()
            ans = ans.strip(' "\'()[]{}')
            ans = re.sub(r'^\$|\$$', '', ans).strip()
            if ans:
                print(f"✅ 从 <boxed> 标签匹配成功: {ans}")
                return ans
        final_answer_match = re.search(
            r'<final_answer\s*>\s*(.*?)\s*</final_answer\s*>',
            text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if final_answer_match:
            ans = final_answer_match.group(1).strip()
            ans = ans.strip(' "\'()[]{}')
            if ans:
                print(f"✅ 从 <final_answer> 标签匹配成功: {ans}")
                return ans
        # 1) \boxed{...} 严格匹配
        m = re.search(r'\\boxed\s*\{\s*([^{}]+?)\s*\}', text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

        # 1b) \boxed{...} 宽松匹配
        m_relaxed = re.search(r'\\boxed\s*\{\s*(.*?)\s*\}', text, flags=re.IGNORECASE | re.DOTALL)
        if m_relaxed:
            inside = m_relaxed.group(1).strip()
            inside = re.sub(r'\\text\s*\{(.*?)\}', r'\1', inside)
            inside = re.sub(r'\\displaystyle\s*', '', inside)
            inside = inside.strip(' "$\'()[]{}')
            inside = re.sub(r'^\$|\$$', '', inside).strip()
            if inside:
                return inside

        # 2) {answer} 末尾花括号
        m = re.search(r'\{([^}]+)\}[^{]*$', text)
        if m:
            return m.group(1).strip()

        # 3) 'the answer is ...'
        pats = [
            r'(?:[Tt]he )?(?:[Ff]inal )?[Aa]nswer (?:is|should be)[:\s]+(.+?)(?:\.|<end>|$)',
            r'(?:Therefore|Thus|Hence)[,:\s]+(?:the )?(?:final )?answer (?:is|should be)[:\s]+(.+?)(?:\.|<end>|$)',
            r'(?:[Tt]he )?(?:[Ff]inal )?[Aa]nswer[:\s]*(?:is|should be)?[:\s-]*(.+?)(?:\.|<end>|$)',
            r'(?:[Ss]o|[Tt]herefore|[Tt]hus|[Hh]ence|[Cc]onsequently)[,:\s]+(?:the )?(?:final )?answer[:\s]*(?:is|should be)?[:\s-]*(.+?)(?:\.|<end>|$)',
            r'[Aa]nswer[:\s]*(?:is|should be)?[:\s]*["\'`]?(.+?)["\'`]?(?:\.|<end>|$)',
        ]

        for p in pats:
            m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                ans = m.group(1).strip()
                ans = re.sub(r'<end>.*', '', ans, flags=re.IGNORECASE).strip()
                ans = ans.strip(' "\'()[]{}')
                ans = re.sub(r'^\$|\$$', '', ans).strip()
                if ans:
                    return ans

        # 4) <end> 前最后一句
        if '<end>' in text.lower():
            before_end = re.split(r'(?i)<end>', text)[0]
            sentences = [s.strip() for s in re.split(r'[.!?]', before_end) if s.strip()]
            if sentences:
                last = sentences[-1]
                if re.search(r'answer\s+is', last, re.IGNORECASE):
                    parts = re.split(r'(?i)\banswer\s+is\b', last)
                    if parts:
                        cand = parts[-1].strip(' "\'()[]{}')
                        cand = re.sub(r'^\$|\$$', '', cand).strip()
                        if cand:
                            return cand

        # 5) 备选：选择题大写字母
        loc = text.lower().find('answer is')
        if loc != -1:
            tail = text[loc:]
            letters = re.findall(r'\b([A-Z])\b', tail)
            if letters:
                return letters[0]

    elif source in ["gsm8k", "math-500", "mathqa"]:
        # 0) <boxed>...</boxed>，按数学分支规则清洗
        match = re.search(r'<box(?:ed)?\s*>', pred_text, flags=re.IGNORECASE)
        if match:
            start_pos = match.end()
            end_match = re.search(r'<box(?:ed)?\s*>', pred_text[start_pos:], flags=re.IGNORECASE)
            if end_match:
                end_pos = start_pos + end_match.start()
                ans = pred_text[start_pos:end_pos].strip()

                if ans.startswith("\\"):
                    ans = ans.strip(' "\'()[]')
                else:
                    ans = ans.strip(' "\'()[]{}')

                ans = re.sub(r'^\$+|\$+$', '', ans).strip()

                if ans:
                    print(f"✅ 从 <boxed> 匹配成功: {ans}")
                    return ans

        # 1) \boxed{...}，支持嵌套花括号
        match = re.search(r'\\boxed\s*\{', pred_text, flags=re.IGNORECASE)
        if match:
            start_pos = match.end()
            brace_count = 1
            i = start_pos

            while i < len(pred_text) and brace_count > 0:
                if pred_text[i] == "\\":
                    i += 2
                    continue
                elif pred_text[i] == "{":
                    brace_count += 1
                elif pred_text[i] == "}":
                    brace_count -= 1
                i += 1

            if brace_count == 0:
                ans = pred_text[start_pos:i - 1].strip()
                print(f"✅ 从 \\boxed 匹配成功: {ans}")
                return ans

        # 2) <answer>...</answer>
        answer_match = re.search(r'<answer>\s*(.*?)\s*</answer>', pred_text, flags=re.IGNORECASE | re.DOTALL)
        if answer_match:
            ans = answer_match.group(1).strip()
            if ans.startswith("\\"):
                ans = ans.strip(' "\'()[]')
            else:
                ans = ans.strip(' "\'()[]{}')
            ans = re.sub(r'^\$+|\$+$', '', ans).strip()
            if ans:
                print(f"✅ 从 <answer> 标签匹配成功: {ans}")
                return ans

        # 3) </answer> 或 <end> 前最后数字
        if '</answer>' in pred_text and '<answer>' not in pred_text:
            before_answer = pred_text.split('</answer>')[0]
            nums = re.findall(r'([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)', before_answer)
            if nums:
                ans = nums[-1]
                print(f"✅ 从 </answer> 之前匹配成功: {ans}")
                return ans

        if '<end>' in pred_text:
            before_end = pred_text.split('<end>')[0]
            nums = re.findall(r'([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)', before_end)
            if nums:
                ans = nums[-1]
                print(f"✅ 从 <end> 之前匹配成功: {ans}")
                return ans

        # 4) 其他数学答案模式
        patterns = [
            (r'(?:The|Final)?\s*answer\s+is\s+([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)', 'answer is'),
            (r'is\s+([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s*[.,;]|\s*$)', 'is 数字'),
            (r'####\s*\[\s*([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\]', '#### [answer]'),
            (r'(?:Final\s+answer|Answer|Result|Solution)[:：]\s*(.+?)(?=\n|$|[.,;](?:\s|$))', 'Final answer:'),
            (r'"?answer"?\s*[:：]\s*["\']?\s*([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*["\']?', 'JSON-like'),
            (r'(?<!\w)(\d+\s+\d+/\d+|\d+/\d+)(?!\w)', '分数'),
            (r'[\[【(「『]\s*([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\]】)」』]', '括号包裹'),
            (r'\*+\s*([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\*+', '星号强调'),
            (r'^\s*([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$', '单独一行的数字'),
        ]

        for pattern, desc in patterns:
            m = re.search(pattern, pred_text, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)
            if m:
                ans = m.group(1).strip()
                if not ans.startswith("\\"):
                    ans = ans.strip(' "\'()[]{}')
                else:
                    ans = ans.strip(' "\'()[]')
                ans = re.sub(r'^\$+|\$+$', '', ans).strip()
                if ans:
                    print(f"✅ 从 {desc} 匹配成功: {ans}")
                    return ans

        # 5) 兜底：最后一个数字
        last_num = re.findall(r'(?<![\d,])([+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![\d,])', pred_text)
        if last_num:
            ans = last_num[-1]
            print(f"✅ 提取最后的数字: {ans}")
            return ans

    else:
        # 0) <boxed>...</boxed>，按文本答案分支规则清洗
        boxed_tag_match = re.search(
            r'<box(?:ed)?\s*>\s*(.*?)\s*</box(?:ed)?\s*>',
            text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if boxed_tag_match:
            ans = boxed_tag_match.group(1).strip()
            ans = ans.strip(' "\'()[]{}')
            if ans:
                print(f"✅ HotpotQA从 <boxed> 标签匹配成功: {ans}")
                return ans

        # 1) \boxed{...}
        m = re.search(r'\\boxed\s*\{\s*([^{}]+?)\s*\}', text, flags=re.IGNORECASE)
        if m:
            ans = m.group(1).strip()
            print(f"✅ HotpotQA从 \\boxed 匹配成功: {ans}")
            return ans

        # Some models mix the XML opening bracket with LaTeX braces, or omit
        # the closing box tag. Prefer the marked answer over the </answer> line.
        malformed_box = re.search(
            r'<boxed\s*\{\s*([^{}\n]+?)\s*\}', text, flags=re.IGNORECASE)
        if malformed_box:
            ans = malformed_box.group(1).strip()
            if ans:
                return ans
        unclosed_box = re.search(
            r'<box(?:ed)?\s*>\s*([^<>\n]{1,200}?)\s*\}?\s*(?:\n|</answer>)',
            text, flags=re.IGNORECASE)
        if unclosed_box:
            ans = unclosed_box.group(1).strip().rstrip('}').strip()
            if ans:
                return ans

        # Keep boxed answers first; recover a complete final-answer tag when no box exists.
        final_answer_match = re.search(
            r"<final_answer[^>]*>(.*?)</final_answer[^>]*>", text,
            flags=re.IGNORECASE | re.DOTALL
        )
        if final_answer_match:
            ans = final_answer_match.group(1).strip()
            if ans:
                return ans
        # 2) <answer>...</answer>
        answer_match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, flags=re.IGNORECASE | re.DOTALL)
        if answer_match:
            ans = answer_match.group(1).strip()
            ans = ans.strip(' "\'()[]{}')
            if ans:
                print(f"✅ HotpotQA从 <answer> 标签匹配成功: {ans}")
                return ans

        # 3) 各种答案模式
        answer_patterns = [
            r'(?:The\s+)?(?:final\s+)?answer\s+is\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|<end>|\n|$)',
            r'(?:Therefore|Thus|Hence|So)[,\s]+(?:the\s+)?(?:final\s+)?answer\s+is\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|<end>|\n|$)',
            r'(?:In\s+conclusion|To\s+conclude)[,\s]+(?:the\s+)?answer\s+is\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|<end>|\n|$)',
            r'Answer\s*[:：]\s*["\'`]?(.*?)["\'`]?(?:\.|<end>|\n|$)',
            r'Final\s+answer\s*[:：]\s*["\'`]?(.*?)["\'`]?(?:\.|<end>|\n|$)',
            r'(?:最终)?答案是\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|。|<end>|\n|$)',
            r'(?:因此|所以)[，,]?(?:最终)?答案是\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|。|<end>|\n|$)',
            r'答案\s*[:：]\s*["\'`]?(.*?)["\'`]?(?:\.|。|<end>|\n|$)',
            r'(?:answer|答案)\s*(?:is|是)?\s*[:：]?\s*["\'`]?(.*?)["\'`]?(?:\.|。|<end>|\n|$)',
        ]

        for pattern in answer_patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                ans = m.group(1).strip()
                ans = re.sub(r'<end>.*', '', ans, flags=re.IGNORECASE).strip()
                ans = ans.strip(' "\'()[]{}.,;')
                if len(ans) > 1 and not re.match(r'^[.,;:\s]*$', ans):
                    print(f"✅ HotpotQA从答案模式匹配成功: {ans}")
                    return ans

        # 4) <end> 前最后有意义句子
        if '<end>' in text.lower():
            before_end = re.split(r'(?i)<end>', text)[0]
            sentences = [s.strip() for s in re.split(r'[.!?。！？]', before_end) if s.strip()]

            for sentence in reversed(sentences[-3:]):
                if len(sentence.strip()) < 3:
                    continue

                if re.search(r'(?:answer|答案|result|结果)', sentence, re.IGNORECASE):
                    for pattern in [
                        r'(?:answer|答案|result|结果)\s*(?:is|是)?\s*[:：]?\s*(.+)',
                        r'(.+?)\s*(?:is|是)\s*(?:the\s+)?(?:answer|答案)',
                    ]:
                        m = re.search(pattern, sentence, flags=re.IGNORECASE)
                        if m:
                            ans = m.group(1).strip(' "\'()[]{}.,;')
                            if len(ans) > 1:
                                print(f"✅ HotpotQA从<end>前句子匹配成功: {ans}")
                                return ans

                if 3 <= len(sentence) <= 100 and not re.match(r'^(?:Yes|No|是|否|True|False)\.?$', sentence, re.IGNORECASE):
                    if not re.search(r'[?？]', sentence) and not sentence.lower().startswith(('let', 'we', 'first', 'step', '首先', '我们')):
                        print(f"✅ HotpotQA从<end>前短句匹配成功: {sentence}")
                        return sentence.strip()

        # 5) 最后几行
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if lines:
            for line in reversed(lines[-5:]):
                if len(line) < 3 or len(line) > 200:
                    continue

                skip_patterns = [
                    r'^(?:Step\s+\d+|步骤\s*\d+)',
                    r'^(?:Let|We|First|Next|Then|Finally|首先|然后|接下来|最后)',
                    r'^(?:To|In\s+order\s+to|为了)',
                    r'[?？]$',
                ]

                should_skip = any(re.search(pattern, line, re.IGNORECASE) for pattern in skip_patterns)
                if should_skip:
                    continue

                quoted_match = re.search(r'["\'`]([^"\'`]+)["\'`]', line)
                if quoted_match:
                    ans = quoted_match.group(1).strip()
                    if len(ans) > 1:
                        print(f"✅ HotpotQA从引号内容匹配成功: {ans}")
                        return ans

                if not re.search(r'[?？]', line) and 3 <= len(line) <= 100:
                    print(f"✅ HotpotQA从最后行匹配成功: {line}")
                    return line

        # 6) 实体兜底
        entity_patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            r'\b\d{4}(?:-\d{2}-\d{2})?\b',
            r'\b\d+(?:\.\d+)?%?\b',
        ]

        all_entities = []
        for pattern in entity_patterns:
            all_entities.extend(re.findall(pattern, text))

        if all_entities:
            ans = all_entities[-1].strip()
            print(f"✅ HotpotQA从实体匹配成功: {ans}")
            return ans

    print(f"无法从回答中提取答案: {pred_text}")
    return None


def parse(response):
    return response.strip().split(", ")
class MultiModelHandler:
    def __init__(self, max_workers=10):
        """
        初始化多模型处理器。
        :param model_info: 模型的信息
        :param max_workers: 并发线程数
        """
        # 读取模型配置文件
        
        self.data = load_models()
        self.embeddingmodel_path = os.environ.get("EMBEDDING_MODEL_DIR")
        if not self.embeddingmodel_path or not Path(self.embeddingmodel_path).is_dir():
            raise ValueError("Set EMBEDDING_MODEL_DIR to your local sentence embedding model directory.")
        self.embedding_model = SentenceTransformer(self.embeddingmodel_path)
        # 设置模型并行处理数量
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        # 回退机制参数
        self.n_gram=10
        self.base_r_threshold = args.get("r_threshold", 0.25)   # 你原来的固定阈值
        self.r_threshold = self.base_r_threshold
        self.fallback_cooldown = 10     # 冷却剩余轮数
        self.max_threshold = 0.8      # 阈值上限（防止太离谱）
        self.boost_on_fallback = 0.01  # 每次回退后阈值提高多少
        self.cooldown_rounds = 50      # 回退后至少多少轮不再轻易回退
        self.decay = 0.90              # 每轮向 base 衰减（越小恢复越快）
        self.eval_every=12
        self.buf=deque()
        self.window_tokens=150
        self.det=DualWindowDetector()
        self.crab_config = {"candidate_utility": True, "temporal_decay": True}
        # self.tokenizer=AutoTokenizer.from_pretrained("gpt2")
        # 显示相关信息
        # logger.info(f'max_workers:{max_workers}')
        # logger.info('Model list:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.data]))
        self.embedding_args={
        'pooling': 'last'
        }
        # A trained FusionRoute router may be injected after initialization.
        # Callable signature: router(model_prompts, model_choice) ->
        # {"route_weights": [...], "complementary_log_probs": {token: log_p}}.
        self.fusion_router = None

    def configure_experiment(self, budget, full_answer=False):
        args["max_tokens"] = budget
        args["max_len"] = budget
        args["n_predict"] = budget if full_answer else 1

    @trace_generation
    def generate_response_fusionroute(self, model_choice, question, source="gsm8k",
                                      content="", router=None, max_tokens=None):
        """FusionRoute: trained token router plus selected expert log probabilities."""
        from models.new_collaboration import run
        return run(self, "fusionroute", model_choice, question, source, content,
                   router=router or self.fusion_router, max_tokens=max_tokens)

    @trace_generation
    def generate_response_fusionroute_fb(self, model_choice, question, source="gsm8k",
                                         content="", router=None, max_tokens=None,
                                         is_random=False):
        """FusionRoute with repetition detection and trajectory redirection."""
        from models.new_collaboration import run
        return run(self, "fusionroute", model_choice, question, source, content,
                   feedback=True, router=router or self.fusion_router,
                   max_tokens=max_tokens, is_random=is_random)

    @trace_generation
    def generate_response_safe(self, model_choice, question, source="gsm8k",
                               content="", drafter=0, lookahead=5,
                               sharpening_threshold=0.1, max_tokens=None):
        """SAFE selective ensembling; drafter indexes model_choice."""
        from models.new_collaboration import run
        return run(self, "safe", model_choice, question, source, content,
                   drafter=drafter, lookahead=lookahead,
                   sharpening_threshold=sharpening_threshold,
                   max_tokens=max_tokens)

    @trace_generation
    def generate_response_safe_fb(self, model_choice, question, source="gsm8k",
                                  content="", drafter=0, lookahead=5,
                                  sharpening_threshold=0.1, max_tokens=None,
                                  is_random=False):
        """SAFE with repetition detection and trajectory redirection."""
        from models.new_collaboration import run
        return run(self, "safe", model_choice, question, source, content,
                   feedback=True, drafter=drafter, lookahead=lookahead,
                   sharpening_threshold=sharpening_threshold,
                   max_tokens=max_tokens, is_random=is_random)
    def get_answer_confidence(self, token_list) -> float:
        """计算答案的置信度 - 关注 \\boxed{} 内的内容"""
    
        if not token_list:
            return 0.0
        
        # 判断是否为多个响应
        # 修正：更严格的判断条件
        is_multiple = (
            isinstance(token_list, list) and 
            len(token_list) > 1 and 
            isinstance(token_list[0], list) and
            len(token_list[0]) > 10 and  # 单个响应应该有很多 token
            isinstance(token_list[0][0], list) and
            isinstance(token_list[1], list) and
            len(token_list[1]) > 10  # 确保第二个也是完整响应
        )
        
        if is_multiple:
            # 多个响应: 计算每个响应的置信度并取平均
            confidences = []
            for tokens in token_list:
                conf = self._calculate_boxed_confidence(tokens)
                if conf > 0:
                    confidences.append(conf)
            return sum(confidences) / len(confidences) if confidences else 0.0
        else:
            # 单个响应
            return self._calculate_boxed_confidence(token_list)

    def get_score_confidence(self, token_list):
        probs = []
        for item in token_list:
            try:
                token, prob = item[0]  # 解包 [[token, prob]]
            except:
                logger.info(item)
            if token.isdigit():    # 判断是否为纯数字
                # print(f"评分 token: {token}, 概率: {prob}")
                probs.append(prob)
        return probs
    def get_abilities_for_question_mini(self,models,question):
        prompt = f"""
        You will be provided with the following query: {question}\n
        Identify which of the following abilities it requires from the LLM: {', '.join(abilities)}.\n
        Output the abilities as a comma-separated list,maximum 3 abilities.
        """
        response=self.generate_response_ability(models,prompt)[0]
        print(f"能力识别模型输出: {response['output']}")
        return parse(response['output'])
    def _calculate_boxed_confidence(self, tokens) -> float:
        """
        计算所有 \\boxed{} 内容的平均置信度
        
        数据格式: [[[token, prob]], [[token, prob]], ...]
        """
        
        if not tokens:
            return 0.0
        
        try:
            # 步骤1: 展平数据
            token_prob_pairs = []
            for item in tokens:
                if isinstance(item, list) and len(item) > 0:
                    first = item[0]
                    if isinstance(first, list) and len(first) >= 2:
                        token = str(first[0])
                        prob = first[1]
                        if isinstance(prob, (int, float)):
                            token_prob_pairs.append((token, float(prob)))
            
            if not token_prob_pairs:
                return 0.0
            
            # 步骤2: 找到所有 \boxed{...} 的内容
            all_boxed_probs = []
            i = 0
            
            while i < len(token_prob_pairs):
                token, prob = token_prob_pairs[i]
                
                # 检测 \boxed 开始
                if token in ['\\', '\\\\']:
                    if i + 1 < len(token_prob_pairs) and token_prob_pairs[i + 1][0] == 'boxed':
                        # 找到 \boxed，跳过 \ 和 boxed
                        i += 2
                        
                        # 找到 {
                        if i < len(token_prob_pairs) and token_prob_pairs[i][0] == '{':
                            i += 1  # 跳过 {
                            
                            # 收集 { 和 } 之间的概率
                            boxed_probs = []
                            while i < len(token_prob_pairs):
                                t, p = token_prob_pairs[i]
                                if t == '}':
                                    # 找到结束
                                    break
                                elif t.strip():  # 非空 token
                                    boxed_probs.append(p)
                                i += 1
                            
                            # 记录这个 boxed 的概率
                            if boxed_probs:
                                all_boxed_probs.extend(boxed_probs)
                        
                        continue
                
                i += 1
            
            # 步骤3: 计算平均置信度
            if all_boxed_probs:
                avg_confidence = sum(all_boxed_probs) / len(all_boxed_probs)
                # print(f"✅ 找到 {len(all_boxed_probs)} 个 boxed token，平均置信度: {avg_confidence:.4f}")
                return avg_confidence
            
            # 如果没找到 boxed，返回整体平均
            all_probs = [prob for _, prob in token_prob_pairs]
            if all_probs:
                overall = sum(all_probs) / len(all_probs)
                # print(f"⚠️ 未找到 boxed，整体置信度: {overall:.4f}")
                return overall
            
            return 0.0
            
        except Exception as e:
            # print(f"❌ 计算置信度出错: {e}")
            import traceback
            traceback.print_exc()
            return 0.0
    
    def tokenize(self,s: str):
        s = s.lower()
        s = re.sub(r"\s+", " ", s).strip()
        # 简单按词切；中文可换成按字符或接入分词
        return re.findall(r"[a-z0-9']+|[^\s]", s)

    def ngram_repeat_ratio(self,tokens, n=5):
        if len(tokens) < n * 2:
            return 0.0
        ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        c = Counter(ngrams)
        total = len(ngrams)
        repeated = sum(v-1 for v in c.values() if v > 1)
        return repeated / max(1, total)
    def aggreate_answers_simple(self,aggeragater,question,answers):
        user_content=f"Question: {question}\n"
        all_answers=""
        for i, answer in enumerate(answers):
            # print(f"模型{i}的答案是{answer}")
            # answer = answer[0]
            boxed_content = answer.get('boxed_content', '')
            think_content = answer.get('think_content', '')
            all_answers+=f"Model {i} :\n- Answer: {str(boxed_content)}\n- Reasoning: {think_content}\n"
        user_content+=all_answers
        response=self.generate_response([aggeragater],user_content,7)
        # logger.info(f"MAS聚合结果的推理过程:{response[0]['think_content']}\n答案是:{response[0]['boxed_content']}\n置信度是:{response[0]['answer_confidence']}\n")
        return response

    def form_cluster(self, all_model_topk):
        all_tokens = []
        for token_dict in all_model_topk:
            all_tokens.extend(token_dict.keys())

        # Create a 2D matrix to store startswith relationships
        matrix = [[False] * len(all_tokens) for _ in range(len(all_tokens))]

        # Populate the matrix using startswith
        for i, token_a in enumerate(all_tokens):
            for j, token_b in enumerate(all_tokens):
                if token_a != token_b and token_b.startswith(token_a):
                    matrix[i][j] = True

        # Identify atomic tokens by checking if a column is all False
        atomic_tokens = set(token for j, token in enumerate(all_tokens) if not any(matrix[i][j] for i in range(len(all_tokens))))

        # Create the final output dictionary
        cluster = {token: {} for token in atomic_tokens}
        
        # Populate the output dictionary
        for model_index, token_dict in enumerate(all_model_topk):
            for token, prob in token_dict.items():
                for atomic_token in atomic_tokens:
                    if token.startswith(atomic_token):
                        if model_index not in cluster[atomic_token]:
                            cluster[atomic_token][model_index] = {}
                        cluster[atomic_token][model_index][token] = prob
        
        # 修改has_intersection逻辑：检查是否有一半的模型存在交集
        total_models = len(all_model_topk)
        # half_threshold = math.ceil(total_models / 2)

        has_intersection = False
        
        # 检查每个原子token是否在至少一半的模型中出现
        for atomic_token, model_data in cluster.items():
            if len(model_data) == total_models:
                has_intersection = True
                break
        
        return cluster, has_intersection
    def detect_sliding_repeat(
        self,
        tokens,
        min_length=20,
        max_length=100,
        min_occurrences=3,
        require_near_tail=True,
    ):
        """检测最近生成内容是否出现重复模式，更保守版"""
        if len(tokens) < min_length * min_occurrences:
            return False

        upper = min(max_length, len(tokens) // 2)

        for length in range(min_length, upper + 1):
            pattern = tokens[-length:]

            occurrences = 0
            positions = []

            # 不包含最后这一段，所以只扫到 len(tokens)-length
            for i in range(0, len(tokens) - length):
                if tokens[i:i + length] == pattern:
                    occurrences += 1
                    positions.append(i)

            # 加上尾部这一次
            total_occurrences = occurrences + 1

            if total_occurrences < min_occurrences:
                continue

            if require_near_tail:
                # 要求至少有一次重复离尾部很近，避免全文很早出现过一次就误判
                tail_start = len(tokens) - length
                near_tail = any(
                    tail_start - pos <= length * 3
                    for pos in positions
                )
                if not near_tail:
                    continue

            logger.warning(
                f"发现重复模式: length={length}, "
                f"occurrences={total_occurrences}, positions={positions}"
            )
            return True

        return False
    import re
    from collections import Counter

    def tokenize_words(self, text):
        if isinstance(text, str):
            return re.findall(r"\w+|[^\w\s]", text.lower())
        return text


    def detect_window_ngram_repeat(
        self,
        text,
        ns=(4, 5, 6),
        window_size=50,
        ratio_threshold=0.8,
        min_count=4,
    ):
        tokens = self.tokenize_words(text)

        for n in ns:
            if len(tokens) < max(window_size, n):
                continue

            for start in range(0, len(tokens) - window_size + 1):
                window = tokens[start:start + window_size]

                grams = [
                    tuple(window[i:i+n])
                    for i in range(len(window) - n + 1)
                ]

                if not grams:
                    continue

                counter = Counter(grams)
                top_ngram, max_count = counter.most_common(1)[0]
                max_ratio = max_count / len(grams)

                if max_count >= min_count and max_ratio >= ratio_threshold:
                    return {
                        "is_rep": True,
                        "reason": f"{n}-gram dominates local window",
                        "n": n,
                        "window_start": start,
                        "window_end": start + window_size,
                        "top_ngram": " ".join(top_ngram),
                        "max_count": max_count,
                        "max_ratio": max_ratio,
                    }

        return {
            "is_rep": False,
            "reason": "no local n-gram dominance",
        }
    def choose_fallback(self, results, exclude_models, cur_token, info_fft=None,
                        cur_prob=None, is_random=False):
        return choose_and_record(self, results, exclude_models, cur_token,
                                 1e-6 if cur_prob is None else cur_prob,
                                 info_fft, is_random)

    def _legacy_choose_fallback(
            self,
            results: dict,
            exclude_models,
            cur_token,
            info_fft=None,
            cur_prob=None,
            is_random=False
        ):
            """
            统一 fallback 选择函数。

            results:
                {
                    model_idx: [(token, prob), ...],
                    ...
                }

            exclude_models:
                当前 token 的支持模型，需要排除。
                可以是 int、list、set。

            cur_token:
                当前已经选择的 token。

            info_fft:
                重复检测器返回的信息。

            cur_prob:
                当前 token 的协作概率，建议外部传入 prob。

            选择目标：
            1. 排除当前推理来源模型；
            2. 排除与当前 token 相同或近似的 token；
            3. 重复风险越高，越倾向选择语义差异大的 token；
            4. 重复风险越低，越倾向选择概率接近的 token。
            """

            if not results:
                return 0, "", None
            
            if isinstance(exclude_models, int):
                exclude_models = {exclude_models}
            elif exclude_models is None:
                exclude_models = set()
            else:
                exclude_models = set(exclude_models)

            if cur_prob is None:
                cur_prob = 1e-6

            try:
                leader_emb = np.array(
                    self.call_embedding(cur_token)[0]
                ).reshape(1, -1)
            except Exception:
                leader_emb = None
            if is_random:
                fallback_token, fallback_model = random.choice(
                    [
                        (token, model_idx)
                        for model_idx, token_probs in results.items()
                        if model_idx not in exclude_models
                        for token, _ in token_probs
                        if token and token != cur_token and token.strip() != cur_token.strip()
                    ]
                )
                return 0, fallback_token, fallback_model
            autocorrelation = (
                info_fft.get("autocorrelation_value") or 0
            ) if info_fft else 0

            var_short = (
                info_fft.get("var_short")
                if info_fft and info_fft.get("var_short") is not None
                else float("inf")
            )

            def calculate_repeat_risk_v2(autocorr, var_val):
                auto_component = 1 / (1 + np.exp(-8 * (autocorr - 0.55)))

                if var_val == float("inf"):
                    var_component = 0.0
                else:
                    var_component = 1 / (1 + np.exp(8 * (var_val - 0.12)))

                return np.sqrt(auto_component * var_component) * 4

            repeat_risk = calculate_repeat_risk_v2(
                autocorrelation,
                var_short
            )

            sim_weight = np.tanh(repeat_risk)
            prob_weight = 1 - np.tanh(repeat_risk)

            fallback_token = ""
            fallback_model = None
            best_score = -float("inf")

            for model_idx, token_probs in results.items():

                # 核心：排除当前推理来源模型
                if model_idx in exclude_models:
                    continue

                if not token_probs:
                    continue

                # 兼容 dict / list 两种格式
                if isinstance(token_probs, dict):
                    token_probs = list(token_probs.items())

                for token, prob in token_probs:

                    if token is None or token == "":
                        continue

                    # 排除完全相同 token
                    if token == cur_token:
                        continue

                    # 排除 strip 后相同 token
                    if token.strip() == cur_token.strip():
                        continue

                    # 排除明显的前缀近似 token
                    # 例如 cur_token="Step"，candidate="Step 1"
                    # 这种不算明显切换轨迹
                    if token.startswith(cur_token) or cur_token.startswith(token):
                        continue

                    prob_diff = abs(prob - cur_prob)

                    if leader_emb is not None:
                        try:
                            candidate_emb = np.array(
                                self.call_embedding(token)[0]
                            ).reshape(1, -1)

                            sim = cosine_similarity(
                                leader_emb,
                                candidate_emb
                            )[0, 0]

                            # cosine similarity: [-1, 1] -> [0, 1]
                            # 越小表示越不相似
                            sim_norm = (sim + 1) / 2
                            sim_norm = max(0.0, min(1.0, sim_norm))
                        except Exception:
                            sim_norm = 0.5
                    else:
                        sim_norm = 0.5

                    denom = (
                        sim_weight * sim_norm
                        + prob_weight * prob_diff
                        + 0.01
                    )

                    denom = max(denom, 1e-6)
                    score = 1 / denom

                    if score > best_score:
                        best_score = score
                        fallback_token = token
                        fallback_model = model_idx

            if fallback_token == "":
                return 0, "", None

            return best_score, fallback_token, fallback_model
    @trace_generation
    def get_response(self, model_choice, question, source="gsm8k",content="",ngram_detect=False):
        """
        生成最终回答（智能前缀分组策略）
        """
        if source in ["gsm8k","math-500","mathqa"]:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += f"Question: {question}\n"
            prompt += "Answer:\n"
            # prompt = f'''Question:{question}\n"+"Think step by step. Please provide your answer strictly in the format: \\boxed{{X}}, where X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).'''
        elif source in ['cmmlu', 'mmlu','aclue']:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        else:
            prompt = f'''You are given a question and the context. You need to comprehensive the context and then provide your final answer.\n'''
            prompt += f"1. Final Answer: Output only the final answer in the exact format: \\boxed{{<final_answer>}}."+"\n"
            prompt += f"\nQuestion: {question}\n context: {content}\nAnswer:"
        # print(f"prompt:\n{prompt}")
        args['temperature']=0.7
        from collections import defaultdict
        
        self.models_info =self.data[model_choice]
        texts =None
        texts= self.call_template(prompt,self.models_info)
        
        result = self.call_app(model_choice, texts, self.models_info, args)
        ans = result[1].get('sample_result', [])[0]
        prediction_values = result[1].get('prediction_values', [])
        is_loop = True
        forced_stop = False
        # print(f"模型{model_choice}的预测值: {ans}")
        if prediction_values:
            last_candidates = prediction_values[-1]
            if last_candidates:
                top_token = last_candidates[0][0]
                if top_token in ["<end>", "<|end_of_text|>","<|eot_id|>","<|im_end|>"]:
                    is_loop = False
                else:
                    is_loop = True
        boxed_content = extract(ans, source=source)
        if boxed_content is None:
            boxed_content = ""
        
        return {
            "model_id": model_choice,
            "model_name": self.models_info['model_name'],
            "output": ans,
            "boxed_content": boxed_content,
            "confidence": [max((float(p) for _, p in values), default=0.0)
                           for values in prediction_values],
            "token_cost": len(prediction_values),
            "is_rep": is_loop
        }
    @trace_generation
    def get_response_parrallel(self, model_choice, question, source="gsm8k",content="",ngram_detect=False):
        """
        生成最终回答（智能前缀分组策略）
        """
        if source in ["gsm8k","math-500","mathqa"]:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += f"Question: {question}\n"
            prompt += "Answer:\n"
            # prompt = f'''Question:{question}\n"+"Think step by step. Please provide your answer strictly in the format: \\boxed{{X}}, where X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).'''
        elif source in ['cmmlu', 'mmlu','aclue']:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        else:
            prompt = f'''You are given a question and the context. You need to comprehensive the context and then provide your final answer.\n'''
            prompt += f"1. Final Answer: Output only the final answer in the exact format: \\boxed{{<final_answer>}}."+"\n"
            prompt += f"\nQuestion: {question}\n context: {content}\nAnswer:"
        # print(f"prompt:\n{prompt}")
        args['n_predict']=1
        args['temperature']=0.7
        
        from collections import defaultdict
        
        self.models_info = [self.data[i] for i in model_choice]
        texts = [None] * len(self.models_info)

        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)
                # print(texts[i])
        new_word, ans, len_of_tokens = "", "", 0
        cur_token = ""
        round_idx = 0
        leader = [] 
        confidence = []
        cur_token_dict = {model_idx: {} for model_idx in range(len(model_choice))}  # 改为空字典
        is_loop=True
        detect_repeat = False
        while cur_token not in ['<end>', '<|end_of_text|>'] and round_idx < args['max_tokens']:
            round_idx += 1
            
            # 只请求尚未有缓存概率的模型
            target_model_idx = [i for i in range(len(model_choice)) if not cur_token_dict[i]]
            
            # all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) 
            #         for i, info in enumerate(self.models_info) if i in target_model_idx]
            all_task = [
                self.executor.submit(self.call_app, i, texts[i], self.models_info[i], args)
                for i in target_model_idx
            ]
            
            per_model_keyprob = {}
            full_tokens = {}
            
            for future in as_completed(all_task):
                result = future.result()
                prob_clip = 0.05
                
                prediction_values = result[1].get('prediction_values', [])
                full_tokens[result[0]] = result[1].get('sample_result', "")
                
                if prediction_values and len(prediction_values) > 0:
                    pred_values = prediction_values[0]
                    per_model_keyprob[result[0]] = prediction_values[0]
                else:
                    pred_values = []
                    per_model_keyprob[result[0]] = []
                
                model_topk_dict = {
                    token: round(prob, 8) 
                    for token, prob in pred_values 
                    if (token != ' ' and prob > prob_clip) or (token == ' ' and prob >= 0.3)
                }
                
                if not model_topk_dict and pred_values:
                    model_topk_dict = {token: round(prob, 8) for token, prob in pred_values}
                    max_key = max(model_topk_dict, key=model_topk_dict.get)
                    model_topk_dict = {max_key: model_topk_dict[max_key]}
                
                cur_token_dict[result[0]] = model_topk_dict
            
            all_model_topk = [cur_token_dict[model_idx] for model_idx in range(len(model_choice))]
            # print(f"Round {round_idx} - Model Top-K Tokens: {all_model_topk}")
            clusters, has_intersection = self.form_cluster(all_model_topk)
            clusters = defaultdict(dict, clusters) 
            
            if len(clusters) == 0:
                cur_token = ' '
                for model_idx in range(len(model_choice)):
                    texts[model_idx] += cur_token 
                continue
            # 选择概率和最大的token
            max_sum = 0
            final_leader = 0
            cur_prob = 0
            for key, model_dict in clusters.items():
                current_sum = 0
                for model, probabilities in model_dict.items():
                    for token, prob in probabilities.items():
                        current_sum += prob
                        cur_leader = model
                
                if current_sum > max_sum:
                    max_sum = current_sum
                    cur_token = key
                    final_leader = cur_leader
            
            # 检查是否所有模型的最高概率token相同
            max_tokens = []
            for d in all_model_topk:
                if not d:
                    continue
                max_token = max(d, key=d.get)
                max_tokens.append(max_token)
            all_same = all(token == max_tokens[0] for token in max_tokens) if max_tokens else False
            
            if all_same:
                cur_token = max_tokens[0]
            
            ans += cur_token
            if ngram_detect and detect_repeat==False:
                if self.detect_sliding_repeat(ans):
                    logger.warning(f"检测到滑动窗口重复模式")
                    detect_repeat=True
            for model_idx in range(len(model_choice)):
                texts[model_idx] += cur_token 
            len_of_tokens += 1
            # print("当前生成的token:", ans)
            # 计算置信度
            new_prob = 0.0
            cur_token_dict_cluster = clusters[cur_token]
            for model_idx in range(len(model_choice)):
                probabilities = cur_token_dict_cluster.get(model_idx, {})
                if not probabilities:
                    continue
                prob_sum = max(1e-10, sum(probabilities.values()))
                new_prob += prob_sum
            confidence.append(new_prob / len(model_choice))
            
            # 【关键修改】启用概率重归一化逻辑
            if not all_same:
                cur_token_dict = clusters[cur_token]
                cur_token_len = len(cur_token)
                for model_idx in range(len(model_choice)):
                    probabilities = cur_token_dict.get(model_idx, {})
                    new_probabilities = {}
                    if not probabilities:
                        cur_token_dict[model_idx] = {}
                        continue
                    
                    prob_sum = max(1e-10, sum(probabilities.values()))
                    scaling_factor = 1 / prob_sum
                    
                    for token, prob in probabilities.items():
                        new_token = token[cur_token_len:]  # 去除已选择的前缀
                        if not new_token:
                            new_probabilities = {}
                            break
                        new_prob = prob * scaling_factor
                        new_probabilities[new_token] = new_prob
                    
                    cur_token_dict[model_idx] = new_probabilities
            else:
                # 所有模型一致时，清空缓存，下一轮重新计算
                cur_token_dict = {model_idx: {} for model_idx in range(len(model_choice))}
        if cur_token in ['<end>', '<|end_of_text|>']:
            is_loop=False
        boxed_content = extract(ans, source=source)
        if boxed_content is None:
            boxed_content = ""
        think_content = ans.replace(boxed_content, '').strip()
        
        return {
            "model_id": model_choice,
            "model_name": '||'.join([info['model_name'] for info in self.models_info]),
            "output": ans,
            "boxed_content": boxed_content,
            "think_content": think_content,
            "confidence": confidence,
            "leader": leader,
            "detect_repeat": detect_repeat,
            "token_cost": round_idx,
            "is_rep": is_loop
        }
    @trace_generation
    def get_response_parrallel_fb(self, model_choice, question, source="gsm8k", content="",is_random=False):
        """
        生成最终回答（智能前缀分组策略 + fallback）

        协作方式：
        1. 多模型并行生成候选 token；
        2. 使用 form_cluster 做前缀/候选聚类；
        3. 选择聚类后概率和最高的 token；
        4. 若当前选中的 token 不是所有模型共同支持，则记录 fallback 点；
        5. 若检测到重复，则回退到 fallback 点并重定向生成。
        """
        args['repeat_penalty'] = 1.1
        self.det.reset()

        # =========================
        # 1. 构造 prompt
        # =========================
        if source in ["gsm8k", "math-500", "mathqa"]:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += f"Question: {question}\n"
            prompt += "Answer:\n"

        elif source in ["cmmlu", "mmlu", "aclue"]:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}." + "\n"
            prompt += f"\nQuestion: {question}\nAnswer:"

        else:
            prompt = "You are given a question and the context. You need to comprehend the context and then provide your final answer.\n"
            prompt += r"1. Output only the final answer within \boxed{}." + "\n"
            prompt += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"

        args["n_predict"] = 1
        args["temperature"] = 0.7

        from collections import defaultdict

        self.models_info = [self.data[i] for i in model_choice]

        texts = [None] * len(self.models_info)
        texts_temp = [None] * len(self.models_info)

        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)
            texts_temp[i] = texts[i]

        # =========================
        # 2. 初始化状态
        # =========================
        discirminate_token_idx = []
        ans = ""
        cur_token = ""
        round_idx = 0

        leader = []
        fallback_stack = []
        fallback_score = 0.0
        fallback_score_history = []

        tol_token_num = 0
        max_fallbacks = 50

        cur_token_dict = {
            model_idx: {}
            for model_idx in range(len(model_choice))
        }

        confidence = []
        last_fallback_round = 0
        fallback_max_times = 10
        is_loop = True
        forced_stop = False
        is_try = False

        max_tokens = args.get("max_tokens", args.get("max_len", 2048))

        # =========================
        # 3. 工具函数：判断当前 token 支持模型
        # =========================
        def get_active_models(all_model_topk):
            return [
                model_idx
                for model_idx, token_dict in enumerate(all_model_topk)
                if token_dict
            ]

        def get_cluster_support_models(cluster_dict):
            """
            返回当前 cluster / token 被哪些模型真实支持。
            """
            support_models = []

            for model_idx, probabilities in cluster_dict.items():
                if not probabilities:
                    continue

                valid_probs = [
                    p for _, p in probabilities.items()
                    if p is not None and p > 0
                ]

                if valid_probs:
                    support_models.append(model_idx)

            return support_models

        def build_fallback_keyprob(
            all_model_topk,
            candidate_models,
            cur_token,
        ):
            """
            从 candidate_models 中构造 fallback 候选。
            优先使用不支持当前 token 的模型候选。
            """
            fallback_keyprob = {}

            for model_idx in candidate_models:
                if model_idx >= len(all_model_topk):
                    continue

                token_dict = all_model_topk[model_idx]

                if not token_dict:
                    continue

                filtered = []

                for token, p in token_dict.items():
                    if token is None or token == "":
                        continue

                    if token == cur_token:
                        continue

                    if token.strip() == cur_token.strip():
                        continue

                    # 排除前缀近似轨迹，避免只是同一路径的半截 token
                    if token.startswith(cur_token) or cur_token.startswith(token):
                        continue

                    filtered.append((token, p))

                if filtered:
                    fallback_keyprob[model_idx] = filtered

            return fallback_keyprob

        # =========================
        # 4. 主生成循环
        # =========================
        while cur_token not in ["<end>", "<|end_of_text|>"] and round_idx < max_tokens:

            round_idx += 1
            tol_token_num += 1

            target_model_idx = [
                i for i in range(len(model_choice))
                if not cur_token_dict[i]
            ]

            all_task = [
                self.executor.submit(
                    self.call_app,
                    i,
                    texts[i],
                    self.models_info[i],
                    args
                )
                for i in target_model_idx
            ]

            per_model_keyprob = {}
            full_tokens = {}

            # =========================
            # 4.1 并行获取模型候选 token
            # =========================
            for future in as_completed(all_task):
                result = future.result()
                model_idx = result[0]
                model_output = result[1]

                prob_clip = 0.05

                prediction_values = model_output.get("prediction_values", [])
                full_tokens[model_idx] = model_output.get("sample_result", "")

                if prediction_values and len(prediction_values) > 0:
                    pred_values = prediction_values[0]
                    per_model_keyprob[model_idx] = pred_values
                else:
                    pred_values = []
                    per_model_keyprob[model_idx] = []

                model_topk_dict = {
                    token: round(prob, 8)
                    for token, prob in pred_values
                    if (token != " " and prob > prob_clip) or (token == " " and prob >= 0.3)
                }

                # 如果经过 prob_clip 后没有候选，则保留最大概率 token
                if not model_topk_dict and pred_values:
                    temp_dict = {
                        token: round(prob, 8)
                        for token, prob in pred_values
                    }
                    max_key = max(temp_dict, key=temp_dict.get)
                    model_topk_dict = {
                        max_key: temp_dict[max_key]
                    }

                cur_token_dict[model_idx] = model_topk_dict

            all_model_topk = [
                cur_token_dict[model_idx]
                for model_idx in range(len(model_choice))
            ]

            active_models = get_active_models(all_model_topk)

            # =========================
            # 4.2 前缀聚类
            # =========================
            clusters, cluster_has_intersection = self.form_cluster(all_model_topk)
            clusters = defaultdict(dict, clusters)

            if len(clusters) == 0:
                cur_token = " "
                ans += cur_token

                for model_idx in range(len(model_choice)):
                    texts[model_idx] += cur_token

                continue

            # =========================
            # 4.3 选择聚类后概率和最高的 token
            # =========================
            max_sum = -float("inf")
            final_leader = None
            cur_token = ""

            for key, model_dict in clusters.items():
                current_sum = 0.0
                cur_leader = None

                for model, probabilities in model_dict.items():
                    for token, prob in probabilities.items():
                        current_sum += prob
                        cur_leader = model

                if current_sum > max_sum:
                    max_sum = current_sum
                    cur_token = key
                    final_leader = cur_leader

            # =========================
            # 4.4 如果所有模型 top-1 完全一致，直接使用该 token
            # =========================
            max_top1_tokens = []

            for d in all_model_topk:
                if not d:
                    continue

                max_token = max(d, key=d.get)
                max_top1_tokens.append(max_token)

            all_same = len(max_top1_tokens) > 0 and all(
                token == max_top1_tokens[0]
                for token in max_top1_tokens
            )

            if all_same:
                cur_token = max_top1_tokens[0]
                current_models = active_models[:]
                final_leader = current_models[0] if current_models else final_leader

                cur_token_dict_cluster = {
                    model_idx: {
                        cur_token: all_model_topk[model_idx].get(cur_token, 0.0)
                    }
                    for model_idx in current_models
                }

            else:
                cur_token_dict_cluster = clusters[cur_token]

                current_models = get_cluster_support_models(cur_token_dict_cluster)

                # 兜底：如果 cluster 没取到支持模型，则用精确 token 匹配
                if not current_models:
                    current_models = [
                        model_idx
                        for model_idx, token_dict in enumerate(all_model_topk)
                        if cur_token in token_dict and token_dict[cur_token] > 0
                    ]

                # 再兜底：至少保留 leader，避免 choose_fallback 无法工作
                if not current_models and final_leader is not None:
                    current_models = [final_leader]

            # 当前 token 是否只被部分模型支持
            if len(active_models) < 2:
                is_current_disagreement = False
            else:
                is_current_disagreement = len(set(current_models)) < len(set(active_models))

            non_current_models = [
                model_idx
                for model_idx in active_models
                if model_idx not in current_models
            ]

            support_ratio = (
                len(set(current_models)) / max(1, len(set(active_models)))
            )

            # 保存当前 token 之前的前缀
            prefix_ans = ans

            ans += cur_token
            # print(ans)
            # =========================
            # 4.5 计算当前 token 的协作置信度
            # =========================
            new_prob = 0.0

            for model_idx in range(len(model_choice)):
                probabilities = cur_token_dict_cluster.get(model_idx, {})

                if not probabilities:
                    continue

                prob_sum = max(1e-10, sum(probabilities.values()))
                new_prob += prob_sum

            prob = new_prob / len(model_choice)
            confidence.append(prob)

            for model_idx in range(len(model_choice)):
                texts[model_idx] += cur_token

            # =========================
            # 4.6 重复检测
            # =========================
            is_rep, info_fft = timed_detector(
                self.det, getattr(self, "_active_trace", None),
                prob,
                round_idx,
                last_fallback_round
            )

            # if round_idx % 20 == 0:
                # print(
                #     f"[debug] round={round_idx}, "
                #     f"cur_token={repr(cur_token)}, "
                #     f"is_rep={is_rep}, "
                #     f"active_models={len(active_models)}, "
                #     f"current_support={len(set(current_models))}/{len(set(active_models))}, "
                #     f"is_current_disagreement={is_current_disagreement}, "
                #     f"non_current_models={non_current_models}, "
                #     f"fallback_stack={len(fallback_stack)}",
                #     flush=True
                # )
            # print("重复检测信息：", info_fft)
            # =========================
            # 4.7 如果当前 token 存在模型分歧且未重复，加入 fallback 候选池
            # =========================
            if is_current_disagreement and not is_rep:
                discirminate_token_idx.append(round_idx)

                # 优先从不支持当前 token 的模型中选择 fallback
                fallback_keyprob = build_fallback_keyprob(
                    all_model_topk=all_model_topk,
                    candidate_models=non_current_models,
                    cur_token=cur_token,
                )

                # 如果非当前支持模型没有候选，则退化为从非 leader 模型中选
                if not fallback_keyprob:
                    candidate_models = [
                        model_idx
                        for model_idx in active_models
                        if model_idx != final_leader
                    ]

                    fallback_keyprob = build_fallback_keyprob(
                        all_model_topk=all_model_topk,
                        candidate_models=candidate_models,
                        cur_token=cur_token,
                    )

                if not fallback_keyprob:
                    print(
                        f"[FB-SKIP] no fallback candidates at round={round_idx}, "
                        f"cur_token={repr(cur_token)}, "
                        f"current_models={current_models}, "
                        f"active_models={active_models}",
                        flush=True
                    )

                else:
                    try:
                        s, t, l = self.choose_fallback(
                            fallback_keyprob,
                            final_leader,
                            cur_token,
                            info_fft,
                            cur_prob=prob,
                            is_random=is_random
                        )
                    except Exception as e:
                        # logger.warning(f"choose_fallback failed at round {round_idx}: {e}")
                        s, t, l = None, None, None

                    if t is not None and t != "" and t != cur_token:
                        min_distance = 5

                        too_close = any(
                            abs(round_idx - fb["length"]) < min_distance
                            for fb in fallback_stack
                        )

                        if not too_close:
                            fallback_candidate = {
                                "score": s if s is not None else prob,
                                "token": t,

                                # 关键：保存 prefix_ans，而不是 ans
                                "answer": prefix_ans,

                                "length": round_idx,
                                "current_token": cur_token,
                                "current_models": current_models,
                                "non_current_models": non_current_models,
                                "current_leader": final_leader,
                                "fallback_model": l,
                                "support_ratio": support_ratio,
                                "is_visit": False,
                            }

                            fallback_stack.append(fallback_candidate)

                            # print(
                            #     f"[FB-ADD] round={round_idx}, "
                            #     f"current_token={repr(cur_token)}, "
                            #     f"fallback_token={repr(t)}, "
                            #     f"support={len(set(current_models))}/{len(set(active_models))}, "
                            #     f"current_leader={final_leader}, "
                            #     f"fallback_model={l}, "
                            #     f"score={fallback_candidate['score']:.4f}, "
                            #     f"stack_size={len(fallback_stack)}",
                            #     flush=True
                            # )
                        if is_random:
                            if len(fallback_stack) > max_fallbacks:
                                fallback_stack = random.sample(fallback_stack, max_fallbacks)
                        else:
                            half_life = 300
                            MIN_TIME_FACTOR = 0.8

                            for fb in fallback_stack:
                                time_gap = max(0, round_idx - fb["length"])
                                raw_factor = math.exp(
                                    -math.log(2) * time_gap / half_life
                                )
                                time_factor = MIN_TIME_FACTOR + (1 - MIN_TIME_FACTOR) * raw_factor
                                fb["cur_score"] = fb["score"] * time_factor

                            if len(fallback_stack) > max_fallbacks:
                                fallback_stack.sort(
                                    key=lambda x: x["cur_score"],
                                    reverse=True
                                )
                                fallback_stack = fallback_stack[:max_fallbacks]



            # =========================
            # 4.8 前缀分组后的剩余 token 处理
            # =========================
            if not all_same:
                cur_token_dict = cur_token_dict_cluster
                cur_token_len = len(cur_token)

                for model_idx in range(len(model_choice)):
                    probabilities = cur_token_dict.get(model_idx, {})
                    new_probabilities = {}

                    if not probabilities:
                        cur_token_dict[model_idx] = {}
                        continue

                    prob_sum = max(1e-10, sum(probabilities.values()))
                    scaling_factor = 1 / prob_sum

                    for token, prob_value in probabilities.items():
                        new_token = token[cur_token_len:]

                        if not new_token:
                            new_probabilities = {}
                            break

                        new_probabilities[new_token] = prob_value * scaling_factor

                    cur_token_dict[model_idx] = new_probabilities

            else:
                cur_token_dict = {
                    model_idx: {}
                    for model_idx in range(len(model_choice))
                }

            # =========================
            # 4.9 检测到重复后执行 fallback
            # =========================
            if is_rep:
                logger.warning(
                    f"第{round_idx}轮检测到重复，尝试回退到fallback,信息：{info_fft}"
                )
                logger.info(f"当前回答是：{ans}")

                self.det.reset()

                best_fallback = select_and_record(
                    self, fallback_stack, round_idx, last_fallback_round, is_random)
                best_score = best_fallback.get("cur_score", best_fallback["score"]) if best_fallback else -float("inf")

                fallback_max_times -= 1

                if (
                    best_fallback is None
                    or fallback_max_times < 0
                    or tol_token_num + 50 > max_tokens
                ):

                    if best_fallback is None and is_try is False:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：无可用fallback点"
                        )
                        cur_token = "the final answer is"
                        ans += "the final answer is"
                        is_try = True

                    elif best_fallback is None and is_try is True:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：连续遇到无可用fallback点"
                        )
                        cur_token = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    elif fallback_max_times < 0:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：fallback_max_times用尽"
                        )
                        cur_token = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    else:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：token数超限"
                        )
                        cur_token = "<end>"
                        ans += "<end>"
                        forced_stop = True

                else:
                    last_fallback_round = best_fallback["length"]

                    logger.info(
                        f"回退到第{best_fallback['length']}轮，"
                        f"得分：{best_score:.3f},"
                        f"token：{best_fallback['token']}\n"
                        f"重定位到：{best_fallback['answer']} + {best_fallback['token']}"
                    )

                    best_fallback["is_visit"] = True

                    trace = getattr(self, "_active_trace", None)
                    if trace is not None:
                        trace.add_discarded_steps(
                            len(confidence) - (best_fallback["length"] - 1))

                    ans = best_fallback["answer"] + best_fallback["token"]
                    round_idx = best_fallback["length"]
                    cur_token = best_fallback["token"]
                    is_try = False

                    discirminate_token_idx = [
                        idx for idx in discirminate_token_idx
                        if idx < round_idx
                    ]

                    confidence = (
                        confidence[:round_idx - 1]
                        if len(confidence) > round_idx - 1
                        else confidence
                    )
                    confidence.append(best_fallback["score"])

                    cur_token_dict = {
                        model_idx: {}
                        for model_idx in range(len(model_choice))
                    }

                    fallback_stack = [
                        fb for fb in fallback_stack
                        if fb["length"] < round_idx or not fb["is_visit"]
                    ]

                for model_idx in range(len(model_choice)):
                    texts[model_idx] = texts_temp[model_idx] + ans

        # =========================
        # 5. 返回结果
        # =========================
        if cur_token in ["<end>", "<|end_of_text|>"] and not forced_stop:
            is_loop = False

        boxed_content = extract(ans, source=source)

        if boxed_content is None:
            boxed_content = ""

        think_content = ans.replace(boxed_content, "").strip()

        return {
            "model_id": model_choice,
            "model_name": "||".join(
                [info["model_name"] for info in self.models_info]
            ),
            "output": ans,
            "boxed_content": boxed_content,
            "think_content": think_content,
            "confidence": confidence,
            "leader": leader,
            "token_cost": tol_token_num,
            "discirminate_token_idx": discirminate_token_idx,
            "is_rep": is_loop,
            "stop_reason": "fallback_exhausted" if forced_stop else ("eos" if not is_loop else "budget"),
            "fallback_stack_size": len(fallback_stack),
        }
    def generate_response_span(self, model_choice, question, source="gsm8k"):
        """
        生成最终回答。
        :param model_choice: 选择的模型编号列表
        :param question: 输入问题
        :param args: 参数配置
        :return: 最终生成的答案
        """
        args['n_predict']=1
        # 通过数据库获取模型信息
        self.models_info =[self.data[i] for i in model_choice]
        logger.info('selected models:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.models_info]))
        if source=="gsm8k":
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex (e.g., 42, \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"
        else:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        # 初始化temple化字符串
        texts = [None] * len(self.models_info)

        # 初始化主导模型列表
        sent_idx_list = []

        # 初始化自信度数据
        conf_list = [[] for _ in range(len(self.models_info))] 

        # 初始化聚合函数处理时间
        excu_time = 0

        # 利用对应路由服务进行模板化
        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)
            # texts_temp[i]=texts[i]
        # for i, item in enumerate(self.models_info):
        #     texts[i] = self.call_template(question, item)


        # 让思考模型并行独立思考完成之后进行协作
        think_task = [self.executor.submit(self.process_think_task, i, texts[i], info) for i,info in enumerate(self.models_info)]
        for future in as_completed(think_task):
            result = future.result()
            if result[1] is not None:
                texts[result[0]] += result[1]

        # 初始化下一词汇、总回答内容、回答长度
        new_sent, ans, len_of_tokens = "", "", 0
        confidence=[]
        time1 = time.time()
        while new_sent not in ['<end>']:
            
            # 设置长度约束
            if len_of_tokens > args['max_len']:
                break
            # if has_more_than_five_whitespace(ans):
            #     break
            # 初始化词汇预测集合
            next_words = {}
            next_sents = {}
            conf_list = {}
        
            # 并发调用模型
            all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) for i,info in enumerate(self.models_info)]

            # 提取模型结果
            for future in as_completed(all_task):
                full_result = future.result()
                result = full_result[1]
                
                # 获取对词、句的预测结果 
                next_sents[full_result[0]] = result['sample_result'][0]
                next_words[full_result[0]] = result['prediction_values'] 
                conf_list[full_result[0]] = utils.calculate_perplexity(result)

            # 论文中设定的过滤超参数 lambda = 10.0
            lambda_threshold = 10.0
            scores = np.array(list(conf_list.values()))
            N = len(scores)

            # 通过最大值、最小值的计算去除异常值
            max_score = np.max(scores)
            min_score = np.min(scores)        

            if min_score > 0 and (max_score / min_score) > lambda_threshold and N >= 3:
                for key, value in conf_list.items():
                    if value == max_score:
                        key_to_delete = key
                        break
                del conf_list[key_to_delete]
                
                for key, value in conf_list.items():
                    if value == min_score:
                        key_to_delete = key
                        break
                del conf_list[key_to_delete]


            min_confidence_index = min(conf_list, key=conf_list.get)
            new_sent  = next_sents[min_confidence_index]
            confidence.append(conf_list[min_confidence_index])
            # 根据选择的句子，反推主导模型、token数量
            sent_idx = [key for key, value in next_sents.items() if value == new_sent][0]
            sent_idx_list.append(sent_idx)
            len_of_tokens += len(next_words[sent_idx])
            
            # 把文本添加到模板中
            for i, text in enumerate(texts):
                texts[i] += new_sent

            print(f"当前长度：{len(texts[0])}")
            # 把文本添加到答案中
            ans += new_sent
        boxed_content = extract(ans, source=source)
        if boxed_content is None:
            boxed_content = ""
        think_content=ans.replace(boxed_content, '').strip()
        # time2 = time.time()
        # logger.info(f"总耗时比为{len_of_tokens / (time2-time1) }")

        return {
            "model_id": model_choice,
            "model_name": '||'.join([info['model_name'] for info in self.models_info]),
            "output": ans,
            "boxed_content": boxed_content,
            "think_content": think_content,
            "confidence": confidence,
            "token_cost": tol_token_num
        }
    @trace_generation
    def generate_response_gac(self, model_choice, question, source="gsm8k",content="",ngram_detect=False):
        """
        生成最终回答。
        :param model_choice: 选择的模型编号列表
        :param question: 输入问题
        :param args: 参数配置
        :return: 最终生成的答案
        """
        args['n_predict']=1
        # prompt = f'''Question:{question}\n"+"Think step by step. Please provide your answer strictly in the format: \\boxed{{final answer}}.'''
        if source in ["gsm8k","math-500","mathqa"]:
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"
        elif source in ["cmmlu","mmlu","aclue"]:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        else:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the final answer in the exact format: \boxed{<final_answer>}."+"\n"
            prompt += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"
        # 通过数据库获取模型信息
        prompt = getattr(self, "experiment_prompt", None) or prompt
        self.models_info =[self.data[i] for i in model_choice]
        # logger.info('selected models:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.models_info]))

        # 初始化temple化字符串
        texts = [None] * len(self.models_info)

        # 利用对应路由服务进行模板化
        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)  

        # 初始化下一词汇、总回答内容、回答长度
        new_word, ans, len_of_tokens = "", "", 0
        confidence=[]
        tol_token_num=0
        time1 = time.time()
        excu_time = 0
        detect_repeat=False
        is_loop=True
        timeout_policy = getattr(self, "baseline_timeout_policy", None)
        generation_started = time.monotonic()
        detector_timeout_trigger = None
        stop_reason = None
        while new_word not in ['<end>', '<|end_of_text|>']:

            if timeout_policy:
                elapsed = time.monotonic() - generation_started
                hard = timeout_policy["hard_seconds"]
                soft = timeout_policy["soft_seconds"]
                if elapsed >= hard:
                    stop_reason = "wall_timeout"
                    break

            # 设置长度约束
            if len_of_tokens >= args['max_len']:
                stop_reason = "budget"
                break
            else:
                len_of_tokens += 1

            # if has_more_than_five_whitespace(ans):
            #     break
            
            # 初始化词汇预测集合
            next_words = {}
        
            # 并发调用模型
            all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) for i,info in enumerate(self.models_info)]

            # 提取模型结果
            for future in as_completed(all_task):
                result = future.result()
                if len(result) > 1 and len(result[1].get('prediction_values', [])) > 0:
                    topk_token = sorted(result[1]['prediction_values'][0], key=lambda x: x[1], reverse=True)
                else:
                    topk_token = []
                next_words[result[0]] = topk_token
            
            # 预测结果聚合器，用来确定最佳的结果
            # start = time.time()
            def calculate_scores(data):
                """
                根据模型输出计算最终的选择。

                :param data: 模型输出数据
                :param args: 参数配置（包括模式选择）
                :return: （选定的词，得分）
                """
        
                scores = {}
                for _, values in data.items():
                    for word, score in values:
                        scores[word] = scores.get(word, 0) + score

                if not scores:
                    return "<end>", 1.0

                max_score = max(scores.values())
                highest_scoring_words = [word for word, score in scores.items() if score == max_score]
                return random.choice(highest_scoring_words), max_score
            new_word, score =calculate_scores(next_words)
            
                
            # 把文本添加到模板中
            for i, text in enumerate(texts):
                texts[i] += new_word

            # print(new_word)
            # print(len_of_tokens)
            # 把文本添加到答案中
            ans += new_word
            if ngram_detect and detect_repeat==False:
                if self.detect_sliding_repeat(ans):
                    logger.warning(f"检测到滑动窗口重复模式")
                    detect_repeat=True
        
            confidence.append(score)
            if timeout_policy:
                fired, info = timed_detector(self.det, getattr(self, "_active_trace", None),
                                             score, len_of_tokens)
                if fired and time.monotonic() - generation_started >= soft:
                    stop_reason = "detector_wall_timeout"
                    detector_timeout_trigger = {
                        **info, "token_idx": len_of_tokens,
                        "elapsed_s": round(time.monotonic() - generation_started, 3)}
                    break
            # print(f"当前生成的token:{ans}")
        if new_word in ['<end>', '<|end_of_text|>']:
                is_loop=False
                stop_reason = "eos"
        boxed_content = extract(ans, source=source)
        if boxed_content is None:
            boxed_content = ""
        # time2 = time.time()
        # logger.info(f"总耗时比为{len_of_tokens / (time2-time1) }")

        return {
            "model_id": model_choice,
            "model_name": '||'.join([info['model_name'] for info in self.models_info]),
            "output": ans,
            "boxed_content": boxed_content,
            "confidence": confidence,
            "detect_repeat": detect_repeat,
            "token_cost": args['max_len'] if stop_reason in
                          {"detector_wall_timeout", "wall_timeout"} else len_of_tokens,
            "observed_token_cost": len_of_tokens,
            "token_cost_source": ("imputed_5000_cap_after_wall_timeout" if stop_reason in
                                  {"detector_wall_timeout", "wall_timeout"} else "observed"),
            "timeout_seconds": (round(time.monotonic() - generation_started, 3)
                                if stop_reason in {"detector_wall_timeout", "wall_timeout"} else None),
            "detector_timeout_trigger": detector_timeout_trigger,
            "stop_reason": stop_reason or "no_eos",
            "is_rep": is_loop
        }
    @trace_generation
    def generate_response_gac_fb(self, model_choice, question, source="gsm8k", content="",is_random=False):
        """
        GAC + fallback 版本。

        基础协作：
        1. 每轮并行调用多个模型；
        2. 收集各模型 top-k token；
        3. 对相同 token 的概率加和；
        4. 选择聚合分数最高的 token 同步追加到所有模型上下文。

        fallback:
        1. 不再用 is_lap 判断是否保存 fallback；
        2. 改为判断当前被选中的 new_word 是否只被部分模型支持；
        3. 如果当前 token 不是所有模型共同支持，则记录一个 fallback 候选；
        4. 检测到重复后，回退到 fallback 点并切换 token。
        """

        # 建议每次生成前重置检测器，避免上一条样本的状态残留
        self.det.reset()
        args['repeat_penalty'] = 1.1
        args['n_predict'] = 1

        if source in ["gsm8k", "math-500", "mathqa"]:
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"

        elif source in ["cmmlu", "mmlu", "aclue"]:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}." + "\n"
            prompt += f"\nQuestion: {question}\nAnswer:"

        else:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Format constraint: give your final answer within \boxed{} at the last line. Prohibit any prefix, suffix, or explanatory text." + "\n"
            prompt += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"

        prompt = getattr(self, "experiment_prompt", None) or prompt
        self.models_info = [self.data[i] for i in model_choice]

        texts = [None] * len(self.models_info)
        texts_temp = [None] * len(self.models_info)

        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)
            texts_temp[i] = texts[i]

        new_word = ""
        ans = ""
        len_of_tokens = 0
        tol_token_num = 0

        confidence = []
        discirminate_token_idx = []

        last_fallback_round = 0
        fallback_stack = []
        fallback_max_times = 15
        max_fallbacks = 50

        is_loop = True
        forced_stop = False
        is_try = False

        max_len = args.get("max_len", args.get("max_tokens", 2048))
        max_tokens = args.get("max_tokens", max_len)

        def calculate_scores_fb(data):
            """
            根据多个模型的 top-k 输出计算当前 GAC 选择。

            返回：
            selected_word: 当前聚合后选中的 token
            max_score: 当前 token 的聚合得分
            current_models: 支持当前 token 的模型列表
            is_current_disagreement: 当前 token 是否不是所有模型共同支持
            support_ratio: 当前 token 的模型支持比例
            final_leader: 当前 token 的一个支持模型，用于 choose_fallback 排除
            """

            scores = {}
            word_to_models = {}

            for model_idx, values in data.items():
                for word, score in values:
                    if word in ["", "<end>", "<|end_of_text|>"]:
                        continue

                    scores[word] = scores.get(word, 0) + score
                    word_to_models.setdefault(word, []).append(model_idx)

            if not scores:
                return "<end>", 1.0, [], False, 0.0, None

            max_score = max(scores.values())

            highest_scoring_words = [
                word
                for word, score in scores.items()
                if score == max_score
            ]

            selected_word = random.choice(highest_scoring_words)

            current_models = list(set(word_to_models.get(selected_word, [])))

            if not current_models:
                current_models = list(data.keys())

            support_ratio = len(current_models) / max(1, len(data))

            # 核心判断：当前被 GAC 选中的 token 是否没有得到所有模型支持
            is_current_disagreement = len(current_models) < len(data)

            final_leader = random.choice(current_models) if current_models else None

            return (
                selected_word,
                max_score,
                current_models,
                is_current_disagreement,
                support_ratio,
                final_leader,
            )

        while new_word not in ['<end>', '<|end_of_text|>']:

            tol_token_num += 1

            if len_of_tokens > max_len:
                break

            len_of_tokens += 1

            next_words = {}

            all_task = [
                self.executor.submit(
                    self.call_app,
                    i,
                    texts[i],
                    info,
                    args
                )
                for i, info in enumerate(self.models_info)
            ]

            for future in as_completed(all_task):
                result = future.result()
                model_idx = result[0]

                if len(result) > 1 and len(result[1].get('prediction_values', [])) > 0:
                    topk_token = sorted(
                        result[1]['prediction_values'][0],
                        key=lambda x: x[1],
                        reverse=True
                    )
                else:
                    topk_token = []

                next_words[model_idx] = topk_token

            (
                new_word,
                score,
                current_models,
                is_current_disagreement,
                support_ratio,
                final_leader,
            ) = calculate_scores_fb(next_words)

            prob = score / len(self.models_info)

            # 关键：fallback 要保存当前 token 之前的前缀
            # 因为下面马上会 ans += new_word
            prefix_ans = ans

            ans += new_word
            confidence.append(prob)

            for i, text in enumerate(texts):
                texts[i] += new_word

            is_rep, info_fft = timed_detector(
                self.det, getattr(self, "_active_trace", None),
                prob,
                len_of_tokens,
                last_fallback_round
            )

            # if len_of_tokens % 20 == 0:
            #     print(
            #         f"[debug] step={len_of_tokens}, "
            #         f"new_word={repr(new_word)}, "
            #         f"is_rep={is_rep}, "
            #         f"current_support={len(current_models)}/{len(next_words)}, "
            #         f"is_current_disagreement={is_current_disagreement}, "
            #         f"fallback_stack={len(fallback_stack)}"
            #     )

            # 分歧且未重复：保存 fallback 候选
            # 原来是 if not is_lap and not is_rep
            # 现在改为当前 token 是否存在模型分歧
            stack_update_started = None
            if is_current_disagreement and not is_rep:

                discirminate_token_idx.append(len_of_tokens)

                if final_leader is not None:
                    s, t, l = self.choose_fallback(
                        next_words,
                        final_leader,
                        new_word,
                        info_fft,
                        cur_prob=prob,
                        is_random=is_random
                    )

                    if t is not None and t != "" and t != new_word:
                        min_distance = 5

                        too_close = any(
                            abs(len_of_tokens - fb['length']) < min_distance
                            for fb in fallback_stack
                        )

                        if not too_close:
                            fallback_candidate = {
                                'score': s,
                                'token': t,

                                # 关键：保存 prefix_ans，不保存 ans
                                # ans 已经包含当前 new_word，保存 ans 会导致回退时重复拼接
                                'answer': prefix_ans,

                                'length': len_of_tokens,
                                'current_token': new_word,
                                'current_models': current_models,
                                'fallback_model': l,
                                'support_ratio': support_ratio,
                                'is_visit': False
                            }

                            trace = getattr(self, '_active_trace', None)
                            stack_measurement_before = (
                                trace.overhead_measurement_seconds if trace is not None else 0.0)
                            stack_update_started = time.perf_counter()
                            fallback_stack.append(fallback_candidate)
                            if trace is not None:
                                trace.note_branch_stack(fallback_stack)

                            # print(
                            #     f"第{len_of_tokens}轮当前token分歧，加入fallback候选池："
                            #     f"current_token={repr(new_word)}, "
                            #     f"fallback_token={repr(t)}, "
                            #     f"support={len(current_models)}/{len(next_words)}, "
                            #     f"fallback_model={l}, "
                            #     f"score={s:.4f}, "
                            #     f"stack={len(fallback_stack)}"
                            # )
                            if is_random:
                                if len(fallback_stack) > max_fallbacks:
                                    fallback_stack = random.sample(fallback_stack, max_fallbacks)
                            else:
                                half_life = 300
                                MIN_TIME_FACTOR = 0.8

                                for fb in fallback_stack:
                                    time_gap = max(0, len_of_tokens - fb['length'])
                                    raw_factor = math.exp(
                                        -math.log(2) * time_gap / half_life
                                    )
                                    time_factor = MIN_TIME_FACTOR + (1 - MIN_TIME_FACTOR) * raw_factor
                                    fb['cur_score'] = fb['score'] * time_factor

                                if len(fallback_stack) > max_fallbacks:
                                    fallback_stack.sort(
                                        key=lambda x: x['cur_score'],
                                        reverse=True
                                    )
                                    fallback_stack = fallback_stack[:max_fallbacks]

            if stack_update_started is not None and trace is not None:
                measured = trace.overhead_measurement_seconds - stack_measurement_before
                trace.stack_update_seconds += max(
                    0.0, time.perf_counter() - stack_update_started - measured)

            if is_rep:
                rollback_started = None
                logger.warning(
                    f"第{len_of_tokens}轮检测到重复，尝试回退到fallback,信息：{info_fft}"
                )
                logger.info(f"当前回答是：{ans}")

                self.det.reset()

                best_fallback = select_and_record(
                    self, fallback_stack, len_of_tokens, last_fallback_round, is_random)
                best_score = best_fallback.get('cur_score', best_fallback['score']) if best_fallback else -float('inf')

                fallback_max_times -= 1

                if (
                    best_fallback is None
                    or fallback_max_times < 0
                    or tol_token_num + 50 > max_tokens
                ):
                    if best_fallback is None and is_try is False:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：无可用fallback点"
                        )
                        ans += "the final answer is"
                        new_word = "the final answer is"
                        is_try = True

                    elif best_fallback is None and is_try is True:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：无可用fallback点"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    elif fallback_max_times < 0:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：fallback_max_times用尽"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    else:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：token数超限"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                else:
                    last_fallback_round = best_fallback['length']

                    logger.info(
                        f"回退到第{best_fallback['length']}轮，"
                        f"得分：{best_fallback['score']:.3f},"
                        f"token：{best_fallback['token']}\n"
                        f"重定位到：{best_fallback['answer']} + {best_fallback['token']}"
                    )

                    best_fallback['is_visit'] = True
                    trace = getattr(self, "_active_trace", None)
                    if trace is not None:
                        trace.add_discarded_steps(
                            len(confidence) - (best_fallback['length'] - 1))

                    # 因为 fallback_candidate['answer'] 已经是 prefix_ans，
                    # 所以这里不会重复拼接原来的 current_token
                    rollback_started = time.perf_counter()
                    ans = best_fallback['answer'] + best_fallback['token']
                    len_of_tokens = best_fallback['length']
                    new_word = best_fallback['token']
                    is_try = False

                    discirminate_token_idx = [
                        idx
                        for idx in discirminate_token_idx
                        if idx < len_of_tokens
                    ]

                    confidence = (
                        confidence[:len_of_tokens - 1]
                        if len(confidence) > len_of_tokens - 1
                        else confidence
                    )

                    confidence.append(best_fallback['score'])

                    fallback_stack = [
                        fb
                        for fb in fallback_stack
                        if fb['length'] < len_of_tokens or not fb['is_visit']
                    ]

                for model_idx in range(len(model_choice)):
                    texts[model_idx] = texts_temp[model_idx] + ans
                if rollback_started is not None and trace is not None:
                    trace.rollback_context_seconds += time.perf_counter() - rollback_started
                    trace.rollback_context_count += 1

        if new_word in ['<end>', '<|end_of_text|>'] and not forced_stop:
            is_loop = False

        boxed_content = extract(ans, source=source)

        if boxed_content is None:
            boxed_content = ""

        return {
            "model_id": model_choice,
            "model_name": '||'.join(
                [info['model_name'] for info in self.models_info]
            ),
            "output": ans,
            "boxed_content": boxed_content,
            "confidence": confidence,
            "token_cost": tol_token_num,
            "discirminate_token_idx": discirminate_token_idx,
            "is_rep": is_loop,
            "stop_reason": "fallback_exhausted" if forced_stop else ("eos" if not is_loop else "budget"),
            "fallback_stack_size": len(fallback_stack),
        }
    @trace_generation
    def generate_response_unite(self, model_choice, question, source="gsm8k",content="",ngram_detect=False):
        """
        生成最终回答。
        :param model_choice: 选择的模型编号列表
        :param question: 输入问题
        :param args: 参数配置
        :return: 最终生成的答案
        """
        args['n_predict']=1
        args['top_k']=100
        if source in ["gsm8k","math-500","mathqa"]:
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"
        elif source in ["cmmlu","mmlu","aclue"]:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        else:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Format constraint: give your final answer within \boxed{} at the last line. Prohibit any prefix, suffix, or explanatory text."+"\n"
            prompt += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"
        # prompt = f'''Question:{question}\n"+"Think step by step. Please provide your final answer (only number) at the end within \\boxed{{final answer}}.'''
        # 通过数据库获取模型信息
        self.models_info =[self.data[i] for i in model_choice]
        # logger.info('selected models:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.models_info]))

        # 初始化temple化字符串
        texts = [None] * len(self.models_info)

        # 利用对应路由服务进行模板化
        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)

        # 初始化下一词汇、总回答内容、回答长度
        new_word, ans, len_of_tokens = "", "", 0
        confidence=[]
        top_k=10
        tol_token_num=0
        time1 = time.time()
        excu_time = 0
        all_tokens=set()
        detect_repeat=False
        is_loop=True
        data_dict={}
        while new_word not in ['<end>']:

            # 设置长度约束
            if len_of_tokens > args['max_len']:
                break
            else:
                len_of_tokens += 1

            # if has_more_than_five_whitespace(ans):
            #     break
            
            # 初始化词汇预测集合
            next_words = {}
            tokens=defaultdict(list)
            unique_tokens = set()  
            vocab={}
            # 并发调用模型
            all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) for i,info in enumerate(self.models_info)]
            # 提取模型结果
            for future in as_completed(all_task):
                result = future.result()
                if len(result[1]['prediction_values'])==0:
                    continue
                tokens[result[0]]=result[1]['prediction_values'][0]
                # print(len(tokens[result[0]]))
                data_dict[result[0]]={item[0]:item[1] for item in tokens[result[0]]}
                # print(f"Model {result[0]} result:{result[1]}")
                for s,p in tokens[result[0]][:top_k]:
                    all_tokens.add(s)
                    if result[0] not in vocab:
                        vocab[result[0]]={}
                    vocab[result[0]][s]=p
                    unique_tokens.add(s)
                # print(f"当前模型{result[0]}：{vocab[result[0]]}")
            # print(base)
            def update_vocab(v,vu,model_idx):
                exclude_chars = {
                    '\n',   # 换行
                    '\r',   # 回车
                    '\t',   # 制表符
                    ' ',    # 空格
                    '\f',   # 换页
                    '\v',   # 垂直制表
                    '\xa0', # 不换行空格
                    '\t', '\n', '\r', '\f', '\v', '\u2000', '\u2001', '\u2002', '\u2003', '\u2004', '\u2005', '\u2006', '\u2007', '\u2008', '\u2009', '\u200A','\u2028', '\u2029', '\u3000'  # 各种空白字符
                }
               
                # 定义需要排除的完整字符串
                exclude_strings = {
                '<s>', '</s>', '<unk>', '<pad>',
                '<|begin_of_text|>', 
                '<|im_start|>', '<|im_end|>',
                '[MASK]', '[gMASK]', '[sMASK]',
                '<endoftext>', '</tool_response>',
                 '</tool_call>', '<tool_response>',
                '▁'
            }
                for token in vu:
                    token = re.sub(r'[\s\u2000-\u200A\u2028\u2029\u3000]+', ' ', token).strip()
                    if model_idx in [0,7]:
                        token = token.replace('Ġ', '▁')
                    if token in exclude_chars or token in exclude_strings:
                        continue
                    if token not in v.keys():
                        sub_tokens=self.call_tokenizer(token,self.models_info[model_idx]['model_url'][0])
                        if len(sub_tokens)>1:
                            # print(f"模型{model_idx}的token {token}被分解为{sub_tokens}")
                            v[str(sub_tokens[0]['piece'])]=data_dict[model_idx].get(token, 0)
                            # print(f"使用子token {sub_tokens[0]['piece']}的概率{v[str(sub_tokens[0]['piece'])]:.6f}")
                        else:
                            v[token]=data_dict[model_idx].get(token, 0)
                return v
            # base_dict = {token[0]: torch.softmax(token[1]) for token in base}
            
            for vocab_idx,v in vocab.items():
                # print(f"模型{vocab_idx}原始词表：{vocab[vocab_idx]}")
                vocab[vocab_idx]=update_vocab(v,unique_tokens,vocab_idx)
            
            # print(f"当前轮模型输出的词表：{vocab}")
            max_score = -float('inf')
            for vocab_idx in vocab.keys():
                for token in vocab[vocab_idx].keys():
                    # print(f"模型{vocab_idx}词{token}概率：{vocab[vocab_idx][token]:.6f}")
                    if token not in next_words.keys():
                        next_words[token]=vocab[vocab_idx][token]
                    else:
                        next_words[token]+=vocab[vocab_idx][token]
                    if next_words[token]>max_score:
                         max_score=next_words[token]
                         new_word=token
            # print(f"这轮推理出的token是：{new_word}，得分是：{max_score:.6f}")
            
            # 把文本添加到模板中
            for i, text in enumerate(texts):
                texts[i] += new_word
            ans += new_word
            if ngram_detect and detect_repeat==False:
                if self.detect_sliding_repeat(ans):
                    logger.warning(f"检测到滑动窗口重复模式")
                    detect_repeat=True
            # print(f"当前生成的token:{ans}")
            confidence.append(max_score/len(self.models_info))
        boxed_content = extract(ans, source=source)
        if boxed_content is None:
            boxed_content = ""
        # think_content=ans.replace(boxed_content, '').strip()
        # time2 = time.time()
        # logger.info(f"总耗时比为{len_of_tokens / (time2-time1) }")
        if new_word in ['<end>', '<|end_of_text|>']:
                is_loop=False    
        
        return {
            "model_id": model_choice,
            "model_name": '||'.join([info['model_name'] for info in self.models_info]),
            "output": ans,
            "boxed_content": boxed_content,
            "detect_repeat": detect_repeat,
            "confidence": confidence,
            "token_cost": len_of_tokens,
            "is_rep": is_loop
        }
    @trace_generation
    def generate_response_unite_fb(self, model_choice, question, source="gsm8k", content="",is_random=False):
        """
        Unite + fallback 版本。

        基础协作：
        1. 每轮并行调用多个模型；
        2. 收集各模型 top-k token；
        3. 对齐词表；
        4. 对相同 token 的概率加和；
        5. 选择总分最高的 token 同步追加到所有模型上下文。

        fallback:
        1. 不再用“候选集合是否有任意交集”作为 fallback 触发条件；
        2. 改为判断当前 Unite 选中的 token 是否被所有模型共同支持；
        3. 如果当前 token 只被部分模型支持，则保存 fallback 候选；
        4. 检测到重复后，回退到 fallback 点并切换 token。
        """

        self.det.reset()
        args['repeat_penalty'] = 1.1
        args['n_predict'] = 1
        args['top_k'] = 100

        if source in ["gsm8k", "math-500", "mathqa"]:
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"

        elif source in ["cmmlu", "mmlu", "aclue"]:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the option letter choice in the exact format: \boxed{A}." + "\n"
            prompt += f"\nQuestion: {question}\nAnswer:"

        else:
            prompt = "You are given a question. Reason through it step by step, then provide your final answer.\n"
            prompt += "1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Format constraint: give your final answer within \boxed{} at the last line. Prohibit any prefix, suffix, or explanatory text." + "\n"
            prompt += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"

        self.models_info = [self.data[i] for i in model_choice]

        texts = [None] * len(self.models_info)
        texts_temp = [None] * len(self.models_info)

        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(prompt, item)
            texts_temp[i] = texts[i]

        new_word = ""
        ans = ""
        len_of_tokens = 0
        tol_token_num = 0

        confidence = []
        discirminate_token_idx = []

        top_k = 10
        all_tokens = set()

        is_loop = True
        forced_stop = False
        is_try = False

        last_fallback_round = 0
        fallback_stack = []
        fallback_max_times = 15
        max_fallbacks = 50

        max_len = args.get("max_len", args.get("max_tokens", 2048))
        max_tokens = args.get("max_tokens", max_len)

        def update_vocab(v, vu, model_idx):
            exclude_chars = {
                '\n', '\r', '\t', ' ', '\f', '\v', '\xa0',
                '\u2000', '\u2001', '\u2002', '\u2003',
                '\u2004', '\u2005', '\u2006', '\u2007',
                '\u2008', '\u2009', '\u200A',
                '\u2028', '\u2029', '\u3000'
            }

            exclude_strings = {
                '<s>', '</s>', '<unk>', '<pad>',
                '<|begin_of_text|>', 
                '<|im_start|>', '<|im_end|>',
                '[MASK]', '[gMASK]', '[sMASK]',
                '<endoftext>', '</tool_response>',
                 '</tool_call>', '<tool_response>',
                '▁'
            }

            new_v = dict(v)

            for token in vu:
                raw_token = token

                token = re.sub(
                    r'[\s\u2000-\u200A\u2028\u2029\u3000]+',
                    ' ',
                    token
                ).strip()

                # 保留你原来的 tokenizer 差异处理
                if model_idx in [0, 7]:
                    token = token.replace('Ġ', '▁')

                if token == "":
                    continue

                if token in exclude_chars or token in exclude_strings:
                    continue

                if token not in new_v:
                    sub_tokens = self.call_tokenizer(
                        token,
                        self.models_info[model_idx]['model_url'][0]
                    )

                    if len(sub_tokens) > 1:
                        first_piece = str(sub_tokens[0]['piece'])
                        new_v[first_piece] = data_dict.get(model_idx, {}).get(raw_token, 0)
                    else:
                        new_v[token] = data_dict.get(model_idx, {}).get(raw_token, 0)

            return new_v

        while new_word not in ['<end>', '<|end_of_text|>']:

            tol_token_num += 1

            if len_of_tokens > max_len:
                break

            len_of_tokens += 1

            next_words = {}
            tokens = defaultdict(list)
            unique_tokens = set()
            vocab = {}
            data_dict = {}

            all_task = [
                self.executor.submit(
                    self.call_app,
                    i,
                    texts[i],
                    info,
                    args
                )
                for i, info in enumerate(self.models_info)
            ]

            for future in as_completed(all_task):
                result = future.result()
                model_idx = result[0]
                model_result = result[1]

                if len(model_result.get('prediction_values', [])) == 0:
                    continue

                tokens[model_idx] = model_result['prediction_values'][0]

                data_dict[model_idx] = {
                    item[0]: item[1]
                    for item in tokens[model_idx]
                }

                for s, p in tokens[model_idx][:top_k]:
                    all_tokens.add(s)

                    if model_idx not in vocab:
                        vocab[model_idx] = {}

                    vocab[model_idx][s] = p
                    unique_tokens.add(s)

            if len(vocab) == 0:
                new_word = "<end>"
                ans += "<end>"
                forced_stop = True
                break

            # 原始 top-k 词表：用于 debug 和观察真实候选规模
            raw_vocab = {
                model_idx: dict(v)
                for model_idx, v in vocab.items()
            }

            # 对齐后的词表：用于 Unite 概率聚合
            # 注意：补齐出来的 token 概率通常是 0，因此判断“真实支持”时必须 p > 0
            for vocab_idx, v in vocab.items():
                vocab[vocab_idx] = update_vocab(v, unique_tokens, vocab_idx)
            def build_fallback_words(vocab, eos_min_support=2):
                EOS_TOKENS = {"<end>", "<|end_of_text|>", "</s>", "<|im_end|>"}

                eos_support = {}

                for model_idx, v in vocab.items():
                    for token, prob in v.items():
                        if token in EOS_TOKENS and prob > 0:
                            eos_support[token] = eos_support.get(token, 0) + 1

                all_words = {}

                for vocab_idx, v in vocab.items():
                    candidates = []

                    for token, prob in v.items():
                        if prob <= 0:
                            continue

                        if token == "":
                            continue

                        if token in EOS_TOKENS:
                            if eos_support.get(token, 0) >= eos_min_support:
                                candidates.append((token, prob))
                            continue

                        candidates.append((token, prob))

                    all_words[vocab_idx] = sorted(
                        candidates,
                        key=lambda x: x[1],
                        reverse=True
                    )

                return all_words
            # all_words 给 choose_fallback 使用，只保留真实概率 > 0 的候选，避免选到补齐的 0 概率 token
            all_words = build_fallback_words(vocab)

            # 仅用于 debug：是否存在任意共享 token
            # 这个 is_lap 不再作为 fallback 的硬触发条件
            token_support = {}
            for model_idx, v in vocab.items():
                for token, p in v.items():
                    if p > 0:
                        token_support.setdefault(token, set()).add(model_idx)

            if len(vocab) > 1:
                is_lap = any(
                    len(models) >= 2
                    for models in token_support.values()
                )
            else:
                is_lap = True

            # Unite 概率聚合
            max_score = -float('inf')
            new_word = ""

            for vocab_idx in vocab.keys():
                for token, token_prob in vocab[vocab_idx].items():

                    if token not in next_words:
                        next_words[token] = token_prob
                    else:
                        next_words[token] += token_prob

                    if next_words[token] > max_score:
                        max_score = next_words[token]
                        new_word = token

            if new_word == "":
                new_word = "<end>"
                ans += "<end>"
                forced_stop = True
                break

            # 当前 token 的真实支持模型
            # 关键：必须 p > 0，不能只判断 new_word in v
            current_models = [
                model_idx
                for model_idx, v in vocab.items()
                if new_word in v and v[new_word] > 0
            ]

            if not current_models:
                current_models = list(vocab.keys())

            support_ratio = len(current_models) / max(1, len(vocab))

            # 当前 token 是否由所有模型共同支持
            is_current_consensus = len(current_models) == len(vocab)

            # fallback 的真正触发条件：
            # 当前 Unite 选中的 token 不是所有模型共同支持
            is_current_disagreement = not is_current_consensus

            prob = max_score/ len(self.models_info)

            # fallback 应该保存当前 token 之前的前缀
            prefix_ans = ans

            ans += new_word
            confidence.append(prob)

            for i in range(len(texts)):
                texts[i] += new_word

            is_rep, info_fft = timed_detector(
                self.det, getattr(self, "_active_trace", None),
                prob,
                len_of_tokens,
                last_fallback_round
            )
            # print(f"第{len_of_tokens}轮")
            if len_of_tokens % 20 == 0:
                overlap_examples = [
                    tok for tok, models in token_support.items()
                    if len(models) >= 2
                ][:5]

            # 分歧且未重复：保存 fallback 候选
            # 关键修改：这里不再使用 if not is_lap and not is_rep
            if is_current_disagreement and not is_rep:
                discirminate_token_idx.append(len_of_tokens)

                # fallback 尽量从“不支持当前 new_word 的模型”里选
                non_current_models = [
                    model_idx
                    for model_idx in vocab.keys()
                    if model_idx not in current_models
                ]

                if non_current_models:
                    exclude_model = current_models

                    s, t, l = self.choose_fallback(
                        results=all_words,
                        exclude_models=exclude_model,
                        cur_token=new_word,
                        info_fft=info_fft,
                        cur_prob=prob,
                        is_random=is_random
                    )

                    if t is not None and t != "" and t != new_word:
                        min_distance = 5

                        too_close = any(
                            abs(len_of_tokens - fb['length']) < min_distance
                            for fb in fallback_stack
                        )

                        if not too_close:
                            fallback_candidate = {
                                'score': s,
                                'token': t,
                                'answer': prefix_ans,
                                'length': len_of_tokens,
                                'current_token': new_word,
                                'current_models': current_models,
                                'non_current_models': non_current_models,
                                'fallback_model': l,
                                'support_ratio': support_ratio,
                                'is_visit': False
                            }

                            fallback_stack.append(fallback_candidate)

                            # print(
                            #     f"第{len_of_tokens}轮当前token分歧，加入fallback候选池："
                            #     f"current_token={repr(new_word)}, "
                            #     f"fallback_token={repr(t)}, "
                            #     f"support={len(current_models)}/{len(vocab)}, "
                            #     f"fallback_model={l}, "
                            #     f"score={s:.4f}, "
                            #     f"stack={len(fallback_stack)}"
                            # )
                            if is_random:
                                if len(fallback_stack) > max_fallbacks:
                                    fallback_stack = random.sample(fallback_stack, max_fallbacks)
                            else:
                                half_life = 300
                                MIN_TIME_FACTOR = 0.8

                                for fb in fallback_stack:
                                    time_gap = max(0, len_of_tokens - fb['length'])
                                    raw_factor = math.exp(
                                        -math.log(2) * time_gap / half_life
                                    )
                                    time_factor = MIN_TIME_FACTOR + (1 - MIN_TIME_FACTOR) * raw_factor
                                    fb['cur_score'] = fb['score'] * time_factor

                                if len(fallback_stack) > max_fallbacks:
                                    fallback_stack.sort(
                                        key=lambda x: x['cur_score'],
                                        reverse=True
                                    )
                                    fallback_stack = fallback_stack[:max_fallbacks]

            if is_rep:
                logger.warning(
                    f"第{len_of_tokens}轮检测到重复，尝试回退到fallback,信息：{info_fft}"
                )
                logger.info(f"当前回答是：{ans}")

                self.det.reset()

                best_fallback = select_and_record(
                    self, fallback_stack, len_of_tokens, last_fallback_round, is_random)
                best_score = best_fallback.get('cur_score', best_fallback['score']) if best_fallback else -float('inf')

                fallback_max_times -= 1

                if (
                    best_fallback is None
                    or fallback_max_times < 0
                    or tol_token_num + 50 > max_tokens
                ):
                    if best_fallback is None and is_try is False:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：无可用fallback点"
                        )
                        ans += "the final answer is"
                        new_word = "the final answer is"
                        is_try = True

                    elif best_fallback is None and is_try is True:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：无可用fallback点"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    elif fallback_max_times < 0:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：fallback_max_times用尽"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                    else:
                        logger.error(
                            "所有fallback点都已尝试，生成终止,原因是：token数超限"
                        )
                        new_word = "<end>"
                        ans += "<end>"
                        forced_stop = True

                else:
                    last_fallback_round = best_fallback['length']

                    logger.info(
                        f"回退到第{best_fallback['length']}轮，"
                        f"得分：{best_fallback['score']:.3f},"
                        f"token：{best_fallback['token']}\n"
                        f"重定位到：{best_fallback['answer']} + {best_fallback['token']}"
                    )

                    best_fallback['is_visit'] = True
                    trace = getattr(self, "_active_trace", None)
                    if trace is not None:
                        trace.add_discarded_steps(
                            len(confidence) - (best_fallback['length'] - 1))

                    ans = best_fallback['answer'] + best_fallback['token']
                    len_of_tokens = best_fallback['length']
                    new_word = best_fallback['token']
                    is_try = False

                    discirminate_token_idx = [
                        idx for idx in discirminate_token_idx
                        if idx < len_of_tokens
                    ]

                    confidence = (
                        confidence[:len_of_tokens - 1]
                        if len(confidence) > len_of_tokens - 1
                        else confidence
                    )

                    confidence.append(best_fallback['score'])

                    fallback_stack = [
                        fb for fb in fallback_stack
                        if fb['length'] < len_of_tokens or not fb['is_visit']
                    ]

                for model_idx in range(len(model_choice)):
                    texts[model_idx] = texts_temp[model_idx] + ans

        if new_word in ['<end>', '<|end_of_text|>'] and not forced_stop:
            is_loop = False

        boxed_content = extract(ans, source=source)

        if boxed_content is None:
            boxed_content = ""

        return {
            "model_id": model_choice,
            "model_name": '||'.join(
                [info['model_name'] for info in self.models_info]
            ),
            "output": ans,
            "boxed_content": boxed_content,
            "confidence": confidence,
            "token_cost": tol_token_num,
            "discirminate_token_idx": discirminate_token_idx,
            "is_rep": is_loop,
            "stop_reason": "fallback_exhausted" if forced_stop else ("eos" if not is_loop else "budget"),
            "fallback_stack_size": len(fallback_stack),
        }
    def catogory_ability(self,question,answers,actions):
        
        return ability_answers
    def aggregate_answers(self,aggeragater,question,answers,actions):
            # boxed_pattern = r'\\boxed\{([^}]*)\}'
            # think_pattern = r'<tool_call>(.*?)<tool_call>'
            user_content=f"Question: {question}\n"
            Novice_answers=""
            Novice_count=1
            Competent_answers=""
            Competent_count=1
            Expert_answers=""
            Expert_count=1
            for i,(answer,action) in enumerate(zip(answers,actions)):
                # print(f"模型{i}的答案是{answer}")
                # answer = answer[0]
                boxed_content = answer.get('boxed_content', '')
                think_content = answer.get('think_content', '')
                if action==0:
                    # Novice_answers+=f"Beginner {Novice_count}:\n- Answer: {str(boxed_content)}\n- Reasoning: {think_content}\n"
                    Novice_answers+=f"Beginner {Novice_count}:\n- Answer: {str(boxed_content)}\n- Reasoning: {think_content}"
                    Novice_count+=1
                elif action==1:
                    Competent_answers+=f"Competent {Competent_count}:\n- Answer: {str(boxed_content)}\n- Reasoning: {think_content}\n"
                    Competent_count+=1
                else:
                    Expert_answers+=f"Expert {Expert_count}:\n- Answer: {str(boxed_content)}\n- Reasoning: {think_content}\n"
                    Expert_count+=1
            user_content+=Novice_answers+Competent_answers+Expert_answers
            response=self.generate_response([aggeragater],user_content,5)
            # logger.info(f"MAS聚合结果的推理过程:{response[0]['think_content']}\n答案是:{response[0]['boxed_content']}\n置信度是:{response[0]['answer_confidence']}\n")
            return response
    
    def generate_response_ability(self, model_choice, question):
        """
        生成最终回答。
        :param model_choice: 选择的模型编号列表
        :param question: 输入问题
        :param args: 参数配置
        :return: 最终生成的答案
        """
        # ans_pattern =  r'<answer>([\s\S]*?)</answer>'
        boxed_pattern = r'\\boxed\{([^}]*(?:\{[^}]*\}[^}]*)*)\}'
        score_pattern=   r'(\d+(?:\.\d+)?)'
        think_pattern =  r'<think>([\s\S]*?)</think>'
        # answer_pattern =  r'<answer>([\s\S]*?)</answer>'
        # 通过数据库获取模型信息
        self.models_info =[self.data[i] for i in model_choice]
        # logger.info('selected models:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.models_info]))
        # logger.info(f"当前的问题是：{question}")
        # 初始化temple化字符串
        texts = [None] * len(self.models_info)

        # 利用对应路由服务进行模板化
        for i, item in enumerate(self.models_info):
            texts[i] = self.call_ability_template(question, item)
        
        # 并发调用模型
        all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) for i,info in enumerate(self.models_info)]
        # 提取模型结果
        
        result = []
        for future in as_completed(all_task):
            model_result = future.result()
            tokens = model_result[1]
            # print(f"模型 {model_result[0]}")
            model_output = model_result[1]['sample_result'][0] if model_result[1]['sample_result'] != [] else ""
            model_index = model_result[0]
            # answer_content=re.search(answer_match, model_output)
            # print(f"第二个token预测结果: {model_result[1]['prediction_values']}")
            answer_match = re.sub(think_pattern, '', model_output, flags=re.DOTALL).strip()
            boxed_content = re.findall(boxed_pattern, answer_match) 
            boxed_content=list(filter(lambda x: x != '', boxed_content))
            confidence=self.get_answer_confidence(model_result[1]['prediction_values'])
            # boxed_content = boxed_match.group(1) if boxed_match else ""
            think_match= re.search(think_pattern, model_output)
            think_content = think_match.group(1) if think_match else ""

            
            # print(f"模型{model_index}的置信度是{confidence}")
            result.append( {
                "model_id": model_index,
                "output": model_output,
                "boxed_content": boxed_content,
                "think_content": think_content,
                "answer_confidence": confidence,
            })


                

        # logger.info(f"总耗时比为{len_of_tokens / (time2-time1) }")

        # 并行清理kv缓存
        # all_task = [self.executor.submit(self.clear_slot_kv_cache, 0, info['model_url']) for i,info in enumerate(self.models_info)]
        
        return result
    def generate_response(self, model_choice, question,source):
        """
        生成最终回答。
        :param model_choice: 选择的模型编号列表
        :param question: 输入问题
        :param args: 参数配置
        :return: 最终生成的答案
        """
        args['n_predict']=2048
        if source=="gsm8k": 
            prompt = f"{question}\n"
            prompt += "Instructions:\n"
            prompt += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
            prompt += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
            prompt += "X must can be a plain Arabic numeral or Latex (e.g., 42, \\frac{3}{4}).\n"
            prompt += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
            prompt += "Begin your explanation below:\n"
        else:
            prompt = f'''You are given a question. Reason through it step by step, then provide your final answer.\n'''
            prompt += f"1. Thought Process: Present your reasoning clearly.\n"
            prompt += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}."+"\n"
            prompt += f"\nQuestion: {question}\nAnswer:"
        # 通过数据库获取模型信息
        self.models_info =[self.data[i] for i in model_choice]
        # logger.info('selected models:\n' + '\n'.join([f"id: {item['id']}, model_name: {item['model_name']}" for item in self.models_info]))
        # logger.info(f"当前的问题是：{question}")
        # 初始化temple化字符串
        texts = [None] * len(self.models_info)

        # 利用对应路由服务进行模板化
        for i, item in enumerate(self.models_info):
            texts[i] = self.call_template(question, item)
        
        # 并发调用模型
        all_task = [self.executor.submit(self.call_app, i, texts[i], info, args) for i,info in enumerate(self.models_info)]
        # 提取模型结果
        
        result = []
        for future in as_completed(all_task):
            model_result = future.result()
            tokens = model_result[1]
            # print(f"模型 {model_result[0]}")
            model_output = model_result[1]['sample_result'][0] if model_result[1]['sample_result'] != [] else ""
            model_index = model_result[0]
            boxed_content = extract(model_output, source=source)
            if boxed_content is None:
                boxed_content = ""
            think_content=model_output.replace(boxed_content, '').strip()
                    
            confidence=self.get_answer_confidence(model_result[1]['prediction_values'])
            # print(f"模型{model_index}的置信度是{confidence}")
            result.append( {
                "model_id": model_index,
                "model_name": self.models_info[model_index]['model_name'],
                "output": model_output,
                "boxed_content": boxed_content,
                "think_content": think_content,
                "answer_confidence": confidence,
            })


                

        # logger.info(f"总耗时比为{len_of_tokens / (time2-time1) }")

        # 并行清理kv缓存
        # all_task = [self.executor.submit(self.clear_slot_kv_cache, 0, info['model_url']) for i,info in enumerate(self.models_info)]
        
        return result

    def clear_slot_kv_cache(self, slot_id=0, base_url=None):
        """
        清理指定 Slot 的 KV 缓存
        
        Args:
            slot_id: 要清理的 Slot ID
            base_url: API 服务器地址
        """
        if not base_url:
            raise ValueError("Provide the model service base URL.")
        url = f"{base_url}/slots/{slot_id}?action=erase"
        try:
            response = requests.post(url)
            
            if response.status_code == 200:
                return True
            else:
                print(f"清理失败，状态码: {response.status_code}")
                print(f"响应内容: {response.text}")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"请求异常: {e}")
            return False

    import time
    def call_tokenizer(self, text, model_url):
        """
        调用模型的分词服务，将文本转换为 token 列表。
        :param text: 输入文本
        :param model_url: 模型服务的基础 URL
        :return: token 列表
        """
        url = f"{model_url}/tokenize"
        headers = {'Content-Type': 'application/json'}
        data = {
            'content': text,           # 注意：是 'content' 不是 'text'
            'add_special': False,
            'parse_special': True,
            'with_pieces': True
        }
        try:
            trace = getattr(self, "_active_trace", None)
            if trace is not None:
                trace.add_aux_request("tokenize")
            response = requests.post(url, json=data, headers=headers)
            response.raise_for_status()
            tokens = response.json().get('tokens', [])
            return tokens
            
        except requests.exceptions.RequestException as e:
            logger.error(f"分词请求失败: {str(e)}")
            return []
    def call_detokenizer(self, tokens, model_url):
        """
        调用模型的解词服务，将 token 列表转换回文本。
        :param tokens: token 列表
        :param model_url: 模型服务的基础 URL
        :return: 解词后的文本
        """
        url = f"{model_url}/detokenize"
        headers = {'Content-Type': 'application/json'}
        data = {
            'tokens': tokens
        }
        try:
            trace = getattr(self, "_active_trace", None)
            if trace is not None:
                trace.add_aux_request("detokenize")
            response = requests.post(url, json=data, headers=headers)
            response.raise_for_status()
            data = response.json()
            text = data.get('content', data.get('text', ''))
            return text
            
        except requests.exceptions.RequestException as e:
            logger.error(f"解词请求失败: {str(e)}")
            return ""
    def call_app(self, i, text, info, args):
        started = time.perf_counter()
        settings = getattr(self, "experiment_generation_settings", None)
        if settings:
            args = {**args, **settings}
        result = self._call_app_raw(i, text, info, args)
        trace = getattr(self, "_active_trace", None)
        if trace is not None:
            trace.add_completion(i, result[1], time.perf_counter() - started)
        return result

    def _call_app_raw(self, i, text, info, args):
        """
        调用单个模型的预测服务（支持故障转移）。
        :param i: 模型次序
        :param text: 输入文本
        :param info: 模型相关信息（info['model_url'] 可以是字符串或列表）
        :param args: 模型推理参数
        :return: (i, 模型预测结果)
        """
        
        # 初始化结果
        result = {'prediction_values': [], 'args': {}, 'sample_result': []}
        
        # 确保model_url是列表格式
        urls = info['model_url'] if isinstance(info['model_url'], list) else [info['model_url']]
        
        headers = {'Content-Type': 'application/json'}
        data = {'prompt': text} | args
        max_retries = 3
        response = None
        
        # 尝试所有备用URL
        for url_idx, base_url in enumerate(urls):
            url = f"{base_url}/completion"
            
            # 每个URL重试多次
            for attempt in range(max_retries):
                try:
                    trace = getattr(self, "_active_trace", None)
                    if trace is not None:
                        trace.add_http_request()
                    response = requests.post(url, json=data, headers=headers)
                    response.raise_for_status()
                    break  # 成功则跳出重试循环
                    
                except requests.exceptions.RequestException as e:
                    logger.warning(f"API调用失败 (URL {url_idx+1}/{len(urls)}, 尝试 {attempt+1}/{max_retries}): {str(e)} body={getattr(e.response, 'text', '')[:500]!r}")
                    
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # 指数退避
                        continue
                    elif url_idx < len(urls) - 1:
                        logger.info(f"切换到备用API: {urls[url_idx + 1]}")
                        break  # 跳到下一个URL
                    else:
                        # 所有URL和重试都失败
                        logger.info(f"当前的请求是：{text}")
                        logger.error(f"所有API调用失败，最后错误: {str(e)}")
                        if getattr(self, "strict_requests", False):
                            raise RuntimeError(f"All completion endpoints failed: {e}") from e
                        result['prediction_values'].append(['<end>', 0.01])
                        return i, result
            
            # 如果成功获取响应，跳出URL循环
            if response and response.status_code == 200:
                break
        
        # 所有URL都失败
        if not response or response.status_code != 200:
            if getattr(self, "strict_requests", False):
                raise RuntimeError("Completion endpoint returned no successful response")
            result['prediction_values'].append(['<end>', 0.01])
            return i, result
        
        # Some services omit probabilities while the last generated token is
        # only a fragment of a UTF-8 character. Regenerate the same prefix with
        # one more token until a scored, decodable fragment is available.
        response_data = response.json()
        first_tokens = response_data.get('tokens') or []
        retry_completion_tokens = 0
        retry_prompt_tokens = 0
        retry_prompt_known = True
        retry_count = 0
        while (not response_data.get('completion_probabilities') and
               response_data.get('stop_type') == 'limit' and
               args.get('n_predict') == 1 and data['n_predict'] < 8):
            timings = response_data.get('timings') or {}
            retry_completion_tokens += int(timings.get('predicted_n') or
                                           response_data.get('tokens_predicted') or 0)
            if timings.get('prompt_n') is None:
                retry_prompt_known = False
            else:
                retry_prompt_tokens += int(timings['prompt_n'])
            data['n_predict'] += 1
            try:
                trace = getattr(self, "_active_trace", None)
                if trace is not None:
                    trace.add_http_request()
                response = requests.post(url, json=data, headers=headers)
                response.raise_for_status()
                response_data = response.json()
                retry_count += 1
                if (first_tokens and response_data.get('tokens') and
                        response_data['tokens'][:len(first_tokens)] != first_tokens):
                    raise RuntimeError("Completion retry changed the sampled token prefix")
                if response_data.get('stop_type') != 'limit':
                    break
            except RuntimeError:
                raise
            except requests.exceptions.RequestException as e:
                logger.error(f"处理乱码时调用失败: {str(e)}")
                if getattr(self, "strict_requests", False):
                    raise RuntimeError(f"Completion retry failed: {e}") from e
                result['prediction_values'].append(['<end>', 0.01])
                return i, result
        result['probability_retry_count'] = retry_count
        result['retry_completion_tokens'] = retry_completion_tokens
        result['retry_prompt_tokens'] = (retry_prompt_tokens if retry_prompt_known
                                         else None)
        
        # 提取信息
        if 'completion_probabilities' not in response_data:
            # A one-token request can stop at EOS without emitting a sampled token.
            # There are then no probabilities to return, but the caller still needs
            # an explicit end candidate to terminate its generation loop.
            eos_stop = (response_data.get('stop') and not response_data.get('content') and
                        (response_data.get('stopped_eos') or
                         response_data.get('stopping_word') == info['EOS']))
            if eos_stop:
                result['sample_result'].append('')
                result['args'] = response_data.get('generation_settings') or {}
                result['timings'] = response_data.get('timings') or {}
                result['stop'] = True
                result['stopping_word'] = response_data.get('stopping_word')
                result['completion_probabilities'] = []
                result['prediction_values'] = [[['<end>', 1.0]]]
                return i, result
            if getattr(self, "strict_requests", False):
                raise RuntimeError(
                    f"Completion endpoint omitted completion_probabilities for "
                    f"{info.get('model_name', i)} (stop={response_data.get('stop')}, "
                    f"stopped_eos={response_data.get('stopped_eos')}, "
                    f"content_length={len(response_data.get('content') or '')}, "
                    f"response_keys={sorted(response_data)})")
        try:
            result['timings'] = response_data.get('timings') or {}
            result['stop'] = response_data.get('stop')
            result['stopping_word'] = response_data.get('stopping_word')
            result['sample_result'].append(response_data['content'])
            result['args'] = response_data['generation_settings']
            result['completion_probabilities'] = response_data.get('completion_probabilities', [])
            result['tokens'] = response_data.get('tokens', [])
            prob_data = result['completion_probabilities']
            tokens = response_data.get('tokens', [])
            result['unscored_prefix_tokens'] = (max(0, len(tokens) - len(prob_data))
                                                if retry_count else 0)
            result['prediction_values'] = [[] for _ in range(len(prob_data))]
            
            for token_id, res_probs in enumerate(prob_data):
                candidates = res_probs.get('top_probs')
                raw_logprobs = candidates is None
                if raw_logprobs:
                    candidates = res_probs.get('top_logprobs')
                if candidates is None:
                    raise KeyError('top_probs/top_logprobs')
                for item in candidates:
                    token = item['token']
                    # 处理终止符逻辑
                    if token in ["", info['EOS']]:
                        token = '<end>'
                    logprob = (math.exp(item['logprob']) if raw_logprobs
                               else item['prob'])
                    bytes = item['bytes']
                    result['prediction_values'][token_id].append([token, logprob])
                    
        except (KeyError, ValueError) as e:
            logger.error(f"解析响应失败: {str(e)}")
            if getattr(self, "strict_requests", False):
                raise RuntimeError(f"Malformed completion response: {e}") from e
            result['prediction_values'].append(['<end>', 0.01])
            return i, result
        
        return i, result


    def process_think_task(self, i, text, model_info):

        """处理单个思考任务的函数"""
        if model_info['type'] == "think":
            # 若为思考模型，则让模型先思考再回答
            url = f"{model_info['model_url']}/completion"
            headers = {'Content-Type': 'application/json'}
            data = {
                'prompt': text, 
                'stop': [model_info['stop_think']],
                'max_tokens': 8196
                }

            response = requests.post(url, json=data, headers=headers)
            think_text = response.json()['content'] + model_info['stop_think']
            # logger.info(f"模型{model_info['model_name']}:思考完成")
            return i, think_text
        else:
            # 若不为思考模型，则直接输出
            return i, None

    
    def call_role_template(self, question,info,action):
        """
        调用单个模型的模板生成服务。

        :param question: 输入问题
        :param port: 服务端口
        :return: 模板文本
        """
        # 调用模板生成
        url = f"{info['model_url']}/apply-template"
        headers = {'Content-Type': 'application/json'}
        if action==0:
            data = {'messages': [
                    {"role": "system", "content": prompts['Beginner']},
                    {"role": "user", "content": question}
                ]}
            
        elif action==1:
            data = {'messages': [
                {"role": "system", "content": prompts['Competent']},
                {"role": "user", "content": question}]}
        elif action==2: 
            data = {'messages': [
                {"role": "system", "content": prompts['Expert']},
                {"role": "user", "content": question}]}
        elif action==3:
            data = {'messages': [
                {"role": "system", "content": prompts['智能评分器助手']},
                {"role": "user", "content": question}]}
        elif action==4:
            data = {'messages': [
                {"role": "system", "content": prompts['ansistant']},
                {"role": "user", "content": question}]}
        elif action==5:
            data = {'messages': [
                {"role": "system", "content": prompts['Aggregator']},
                {"role": "user", "content": question}]}
        elif action==6:
            data = {'messages': [
                {"role": "system", "content": prompts['domain_classifier']},
                {"role": "user", "content": question}]}
        else:
            data = {'messages': [
                {"role": "system", "content": prompts['Aggregator_advanced']},
                {"role": "user", "content": question}]}
        response = requests.post(url, data=json.dumps(data), headers=headers)
        # print(f"模板化响应状态码: {response}")
        if response.status_code == 200:
            return response.json().get('prompt', '')
        else:
            logger.error(f"Error: {response.status_code}")
            return ""
        
    def call_embedding(self,text):
        embeddings=self.embedding_model.encode(text,
            convert_to_numpy=True,
            show_progress_bar=False)
        return embeddings
        
    def call_ability_template(self, question, info):
        """
        调用单个模型的模板生成服务。

        :param question: 输入问题
        :param port: 服务端口
        :return: 模板文本
        """

        # 调用模板生成
        url = f"{info['model_url']}/apply-template"
        headers = {'Content-Type': 'application/json'}
        data = {'messages': [
        {"role": "system", "content": "You are a domain classifier. Given a question, identify the relevant domains from the provided list.\n\
    Ensure that your output strictly adheres to the specified format without any additional text or explanations."},
        {"role": "user", "content": question}]}
        # data = {'messages': [
        #     {"role": "system", "content": prompts['智能评分器助手']},
        #     {"role": "user", "content": question}
        # ]}
        response = requests.post(url, data=json.dumps(data), headers=headers)

        if response.status_code == 200:
            return response.json().get('prompt', '')
        else:
            # logger.error(f"Error: {response.status_code}")
            return ""

    def call_template(self, question, info, max_retries=3):
        """
        调用单个模型的模板生成服务（支持重试和故障转移）。

        :param question: 输入问题
        :param info: 模型信息
        :param max_retries: 最大重试次数
        :return: 模板文本
        """
        
        question = getattr(self, "experiment_prompt", None) or question
        # 默认是transformers的架构
        if info["model_arch"] == "transformers":
            urls = info['model_url'] if isinstance(info['model_url'], list) else [info['model_url']]
            
            for url_idx, base_url in enumerate(urls):
                url = f"{base_url}/template"
                headers = {'Content-Type': 'application/json'}
                data = {'question': question}
                
                for attempt in range(max_retries):
                    try:
                        trace = getattr(self, "_active_trace", None)
                        if trace is not None:
                            trace.add_aux_request("template")
                        response = requests.post(url, json=data, headers=headers)
                        if response.status_code == 200:
                            return response.json().get('text', '')
                        else:
                            logger.warning(f"call_template返回错误状态码 {response.status_code} (尝试 {attempt+1}/{max_retries})")
                            
                    except requests.exceptions.RequestException as e:
                        logger.warning(f"call_template调用失败 (URL {url_idx+1}/{len(urls)}, 尝试 {attempt+1}/{max_retries}): {str(e)}")
                    
                    if attempt < max_retries - 1:  
                        time.sleep(2 ** attempt)
                    elif url_idx < len(urls) - 1:
                        logger.info(f"切换到备用API: {urls[url_idx + 1]}")
                        break
            
            logger.error(f"In call_template: {info['model_name']} 所有重试失败")
            if getattr(self, "strict_requests", False):
                raise RuntimeError(f"Template endpoint failed for {info['model_name']}")
            return ""
        
        # 其他架构默认是llama的架构
        else:
            question = info.get("prompt_prefix", "") + question
            urls = info['model_url'] if isinstance(info['model_url'], list) else [info['model_url']]
            
            for url_idx, base_url in enumerate(urls):
                url = f"{base_url}/apply-template"
                headers = {'Content-Type': 'application/json'}
                data = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a helpful assistant."
                        },
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                }
                
                for attempt in range(max_retries):
                    try:
                        trace = getattr(self, "_active_trace", None)
                        if trace is not None:
                            trace.add_aux_request("template")
                        response = requests.post(url, json=data, headers=headers)
                        if response.status_code == 200:
                            return response.json().get('prompt', '')
                        else:
                            logger.warning(f"call_template返回错误状态码 {response.status_code} (尝试 {attempt+1}/{max_retries})")
                            
                    except requests.exceptions.RequestException as e:
                        logger.warning(f"call_template调用失败 (URL {url_idx+1}/{len(urls)}, 尝试 {attempt+1}/{max_retries}): {str(e)}")
                    
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)
                    elif url_idx < len(urls) - 1:
                        logger.info(f"切换到备用API: {urls[url_idx + 1]}")
                        break
            
            logger.error(f"In call_template: {info['model_name']} 所有重试失败")
            if getattr(self, "strict_requests", False):
                raise RuntimeError(f"Template endpoint failed for {info['model_name']}")
            return ""


 
    def calculate_scores(self, data):
        """
        根据模型输出计算最终的选择。

        :param data: 模型输出数据
        :param args: 参数配置（包括模式选择）
        :return: （选定的词，得分）
        """

        scores = {}
        for _, values in data.items():
            for word, score in values:
                scores[word] = scores.get(word, 0) + score

        if not scores:
            return "<end>", 1.0

        max_score = max(scores.values())
        highest_scoring_words = [word for word, score in scores.items() if score == max_score]
        return random.choice(highest_scoring_words), max_score

# 使用示例
# if __name__ == '__main__':
    
# # #     # 实例化协作器
#     handler = MultiModelHandler()
    
# #     # 设置模型选项
# #     model_choice = [0]
    
# #     # 设置提示词
#     # question ="问题是：A sack of rice, which is 50 kilograms, costs $50. If David sells it for $1.20 per kilogram, how much will be his profit?\n \
#     #     标准回答是：David's revenue for the 50 kilograms of rice is $1.20 x 50 = $60. So, his profit is $60 - $50 = $10."
#     # embedding=handler.call_embedding(question)
#     # print(embedding.json()[0].get('embedding',[]))
#     # 设置参数

#     question="Carla needs to drive her car to do a bunch of errands. She needs to drive 8 miles to the grocery store, 6 miles to pick up her kids from school, 12 miles to drop her kids off at soccer practice, and twice the distance from the school to soccer practice to get everyone home again. If Carla's car gets 25 miles per gallon, and gas costs $2.50, how much will Carla have to spend on gas for her trip?"
#     # 调用生成答案
#     result = handler.generate_response([2,0,6], question,4)
#     for ans in result:
#         print(f"回答是案来自模型ID {ans['model_id']}:{ans['output']}\n")
        # print(f"模型ID {ans['model_id']}的回答内容: {ans['boxed_content']}, 置信度: {ans['answer_confidence']}")
        # logger.info()
    # logger.info(f"回答: {result}")
