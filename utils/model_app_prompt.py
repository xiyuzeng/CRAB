"""Prompt used by the model_app GaC+CRAB path and the aligned SAFE study."""


def prompt(question, source, content=""):
    if source in ["gsm8k", "math-500", "mathqa"]:
        text = f"{question}\n"
        text += "Instructions:\n"
        text += "1. First, provide a clear, step-by-step explanation. Do NOT state the final answer during your reasoning.\n"
        text += "2. Only at the very end of your response, on a new line, write exactly: \\boxed{X}.\n"
        text += "X must can be a plain Arabic numeral or Latex style (e.g., 42 or \\frac{3}{4}).\n"
        text += "3. Any answer stated before the final line will be ignored. Only the final line determines your answer.\n"
        text += "Begin your explanation below:\n"
    elif source in ["cmmlu", "mmlu", "aclue"]:
        text = "You are given a question. Reason through it step by step, then provide your final answer.\n"
        text += "1. Thought Process: Present your reasoning clearly.\n"
        text += r"2. Final Answer: Output only the letter choice in the exact format: \boxed{A}." + "\n"
        text += f"\nQuestion: {question}\nAnswer:"
    else:
        text = "You are given a question. Reason through it step by step, then provide your final answer.\n"
        text += "1. Thought Process: Present your reasoning clearly.\n"
        text += r"2. Format constraint: give your final answer within \boxed{} at the last line. Prohibit any prefix, suffix, or explanatory text." + "\n"
        text += f"\nQuestion: {question}\ncontext: {content}\nAnswer:"
    return text
