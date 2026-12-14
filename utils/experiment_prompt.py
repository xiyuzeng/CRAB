"""Canonical prompts shared by the experiment runner and new adapters."""


def prompt(question, source, content=""):
    if source in {"gsm8k", "math-500", "mathqa"}:
        return ("You are given a question. Reason through it step by step, then provide your final answer.\n"
                "Instructions:\n"
                "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
                "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
                "X can be a plain Arabic numeral or LaTex style (e.g., 42 or \\frac{3}{4}).\n"
                f"Question: {question}\nAnswer:\n")
    if source in {"cmmlu", "mmlu", "aclue"}:
        return ("You are given a question. Reason through it step by step, then provide your final answer.\n"
                "Output the final letter choice on the last line in the exact format: \\boxed{A}.\n"
                f"Question: {question}\nAnswer:")
    return ("You are given a question and context. Give the final answer in \\boxed{} on the last line.\n"
            f"Question: {question}\nContext: {content}\nAnswer:")
