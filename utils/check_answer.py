import math
import re
from difflib import SequenceMatcher
from typing import Optional, Union


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

SCALE_WORDS = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}

ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
    "hundredth": 100,
    "thousandth": 1_000,
    "millionth": 1_000_000,
}

ORDINAL_DENOMINATORS = {
    "half": 2,
    "halves": 2,
    "quarter": 4,
    "quarters": 4,
}

for _word, _value in ORDINAL_WORDS.items():
    ORDINAL_DENOMINATORS[_word] = _value
    ORDINAL_DENOMINATORS[f"{_word}s"] = _value


def check_answer(predicted, ground_truth, threshold: float = 0.90) -> bool:
    """Conservative answer checker for choice, numeric, boolean, and short text answers."""
    if isinstance(ground_truth, (list, tuple, set)):
        return any(check_answer(predicted, gt, threshold=threshold) for gt in ground_truth)

    if isinstance(predicted, (list, tuple, set)):
        return any(check_answer(pred, ground_truth, threshold=threshold) for pred in predicted)

    pred = str(predicted).strip()
    gt = str(ground_truth).strip()

    if not pred or not gt:
        return False

    pred_norm = normalize_text(pred)
    gt_norm = normalize_text(gt)

    if not pred_norm or not gt_norm:
        return False

    if pred_norm == gt_norm:
        return True

    if is_choice_answer(pred, gt):
        return True

    if is_numeric_match(pred, gt):
        return True

    if is_boolean_match(pred, gt):
        return True

    if has_negated_answer(pred_norm, gt_norm):
        return False

    if has_conflicting_calendar_date(pred_norm, gt_norm):
        return False

    if should_allow_text_similarity(pred_norm, gt_norm):
        return text_similarity(pred_norm, gt_norm) >= threshold

    return False


def is_choice_answer(pred: str, gt: str) -> bool:
    pred_letter = extract_choice_letter(pred)
    gt_letter = extract_choice_letter(gt)
    return bool(pred_letter and gt_letter and pred_letter == gt_letter)


def extract_choice_letter(text: str) -> Optional[str]:
    text = str(text).strip()

    if re.fullmatch(r"[A-Da-d]", text):
        return text.upper()

    patterns = [
        r"^\s*[\(\[]\s*([A-Da-d])\s*[\)\]]\s*$",
        r"^\s*[\(\[]\s*([A-Da-d])\s*[\)\]]",
        r"(?:answer|option|choice)\s*(?:is|:|=|-)?\s*[\(\[]?\s*([A-Da-d])\s*[\)\]]?",
        r"(?:答案|选项|选择)\s*(?:是|:|：|=|-)?\s*[\(\[]?\s*([A-Da-d])\s*[\)\]]?",
        r"(?:final answer|the answer)\s*(?:is|:|=|-)?\s*[\(\[]?\s*([A-Da-d])\s*[\)\]]?",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return None


def is_numeric_match(pred: str, gt: str, tolerance: float = 1e-6) -> bool:
    gt_val = parse_numeric_answer(gt, prefer_last=False)
    if gt_val is None:
        return False

    pred_val = parse_numeric_answer(pred, prefer_last=True)
    if pred_val is None:
        return False

    return abs(pred_val - gt_val) <= tolerance


def parse_numeric_answer(text: str, prefer_last: bool = True) -> Optional[float]:
    if text is None:
        return None

    raw = str(text).strip()
    if not raw:
        return None

    numeric = extract_last_number(raw) if prefer_last else extract_first_number(raw)
    if numeric is not None:
        parsed = parse_number(numeric)
        if parsed is not None:
            return parsed

    word_fraction = parse_number_word_fraction(raw)
    if word_fraction is not None:
        return word_fraction

    word_number = parse_number_words(raw)
    if word_number is not None:
        return word_number

    return None


def parse_number_words(text: str) -> Optional[float]:
    words = _number_tokens(text)
    if not words:
        return None

    negative = False
    if words and words[0] in {"minus", "negative"}:
        negative = True
        words = words[1:]

    percent = False
    if words and words[-1] in {"percent", "percentage"}:
        percent = True
        words = words[:-1]

    if not words:
        return None

    if "point" in words:
        point_index = words.index("point")
        int_part = _parse_integer_words(words[:point_index])
        decimal_words = words[point_index + 1 :]
        if int_part is None or not decimal_words:
            return None

        digits = []
        for word in decimal_words:
            if word in NUMBER_WORDS and 0 <= NUMBER_WORDS[word] <= 9:
                digits.append(str(NUMBER_WORDS[word]))
            else:
                return None
        value = float(f"{int(int_part)}.{''.join(digits)}")
    else:
        value = _parse_integer_words(words)
        if value is None:
            return None
        value = float(value)

    if negative:
        value = -value
    if percent:
        value /= 100.0
    return value


def parse_number_word_fraction(text: str) -> Optional[float]:
    words = _number_tokens(text)
    if not words:
        return None

    negative = False
    if words and words[0] in {"minus", "negative"}:
        negative = True
        words = words[1:]

    percent = False
    if words and words[-1] in {"percent", "percentage"}:
        percent = True
        words = words[:-1]

    for i, word in enumerate(words):
        denominator = ORDINAL_DENOMINATORS.get(word)
        if denominator is None:
            continue

        numerator_words = words[:i]
        numerator = 1.0 if not numerator_words else _parse_integer_words(numerator_words)
        if numerator is None or denominator == 0:
            continue

        value = float(numerator) / float(denominator)
        if negative:
            value = -value
        if percent:
            value /= 100.0
        return value

    return None


def _number_tokens(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [token for token in re.split(r"\s+", text.strip()) if token]
    return [token for token in tokens if token not in {"and", "a", "an", "of"}]


def _parse_integer_words(words: list[str]) -> Optional[int]:
    if not words:
        return 0

    total = 0
    current = 0
    matched = False

    for word in words:
        if word in NUMBER_WORDS:
            current += NUMBER_WORDS[word]
            matched = True
        elif word in ORDINAL_WORDS:
            current += ORDINAL_WORDS[word]
            matched = True
        elif word == "hundred":
            if current == 0:
                current = 1
            current *= 100
            matched = True
        elif word in SCALE_WORDS:
            scale = SCALE_WORDS[word]
            if current == 0:
                current = 1
            total += current * scale
            current = 0
            matched = True
        else:
            return None

    if not matched:
        return None

    return total + current


def parse_number(num_str: str) -> Optional[float]:
    if not num_str:
        return None

    num_str = str(num_str).strip()

    frac_match = re.search(r"\\frac\{([^}]+)\}\{([^}]+)\}", num_str)
    if frac_match:
        numerator = parse_number(frac_match.group(1))
        denominator = parse_number(frac_match.group(2))
        if numerator is not None and denominator not in (None, 0):
            return numerator / denominator

    sqrt_match = re.search(r"\\sqrt(?:\[(\d+)\])?\{([^}]+)\}", num_str)
    if sqrt_match:
        root = int(sqrt_match.group(1)) if sqrt_match.group(1) else 2
        value = parse_number(sqrt_match.group(2))
        if value is not None and value >= 0:
            return value ** (1.0 / root)

    power_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*\^\{([^}]+)\}", num_str)
    if power_match:
        base = parse_number(power_match.group(1))
        exponent = parse_number(power_match.group(2))
        if base is not None and exponent is not None:
            return base ** exponent

    latex_constants = {
        r"\\pi": math.pi,
        r"\\e": math.e,
        r"\\tau": 2 * math.pi,
        "π": math.pi,
    }

    for pattern, value in latex_constants.items():
        if re.search(pattern, num_str):
            coef_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*" + pattern, num_str)
            if coef_match:
                return float(coef_match.group(1)) * value
            return value

    cleaned = num_str.strip()
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace("$", "")

    if "%" in cleaned:
        try:
            return float(cleaned.replace("%", "").strip()) / 100.0
        except ValueError:
            pass

    mixed_match = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*(\d+)", cleaned)
    if mixed_match:
        integer_part = float(mixed_match.group(1))
        numerator = float(mixed_match.group(2))
        denominator = float(mixed_match.group(3))
        if denominator != 0:
            fraction = numerator / denominator
            return integer_part + fraction if integer_part >= 0 else integer_part - fraction

    frac_match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", cleaned)
    if frac_match:
        numerator = float(frac_match.group(1))
        denominator = float(frac_match.group(2))
        if denominator != 0:
            return numerator / denominator

    cleaned = re.sub(r"\\[a-zA-Z]+", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\s+", "", cleaned)

    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_first_number(text: str) -> Optional[str]:
    matches = extract_number_matches(text)
    return matches[0] if matches else None


def extract_last_number(text: str) -> Optional[str]:
    matches = extract_number_matches(text)
    return matches[-1] if matches else None


def extract_number(text: str) -> Optional[str]:
    return extract_first_number(text)


def extract_number_matches(text: str) -> list[str]:
    if not text:
        return []

    patterns = [
        r"\\frac\{[^}]+\}\{[^}]+\}",
        r"\\sqrt(?:\[\d+\])?\{[^}]+\}",
        r"[+-]?\d+(?:\.\d+)?\s*\^\{[^}]+\}",
        r"[+-]?\d*\.?\d*\s*\\(?:pi|e|tau)",
        r"[+-]?\d*\.?\d*\s*π",
        r"[+-]?\d+(?:\.\d+)?%",
        r"[+-]?\d+\s+\d+/\d+",
        r"[+-]?\d+/\d+",
        r"[+-]?\d+\.?\d*[eE][+-]?\d+",
        r"[+-]?\d+\.\d+|[+-]?\d+",
    ]

    spans = []
    for pattern in patterns:
        for match in re.finditer(pattern, str(text)):
            spans.append((match.start(), match.end(), match.group(0).strip()))

    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    results = []
    occupied = []
    for start, end, value in spans:
        if any(not (end <= old_start or start >= old_end) for old_start, old_end in occupied):
            continue
        occupied.append((start, end))
        results.append(value)

    return results


def is_boolean_match(pred: str, gt: str) -> bool:
    true_values = {"true", "yes", "correct", "right", "t", "y", "是", "正确", "对"}
    false_values = {"false", "no", "incorrect", "wrong", "f", "n", "否", "错误", "错"}

    pred_value = parse_boolean_answer(pred)
    gt_value = parse_boolean_answer(gt)

    if pred_value is None or gt_value is None:
        return False

    return pred_value == gt_value


def parse_boolean_answer(text: str) -> Optional[bool]:
    raw = str(text).strip()
    norm = normalize_text(raw)

    true_values = {"true", "yes", "correct", "right", "t", "y", "是", "正确", "对"}
    false_values = {"false", "no", "incorrect", "wrong", "f", "n", "否", "错误", "错"}

    if norm in true_values:
        return True
    if norm in false_values:
        return False

    explicit_patterns = [
        r"(?:answer|final answer)\s*(?:is|:|=|-)?\s*(true|false|yes|no|correct|incorrect|right|wrong)\b",
        r"(?:答案|结论)\s*(?:是|:|：|=|-)?\s*(是|否|正确|错误|对|错)",
    ]

    for pattern in explicit_patterns:
        match = re.search(pattern, raw, re.IGNORECASE)
        if not match:
            continue
        value = normalize_text(match.group(1))
        if value in true_values:
            return True
        if value in false_values:
            return False

    return None


def has_conflicting_calendar_date(pred_norm: str, gt_norm: str) -> bool:
    """Reject different day/month answers even when their text is very similar."""
    months = (("january", "jan"), ("february", "feb"), ("march", "mar"),
              ("april", "apr"), ("may",), ("june", "jun"), ("july", "jul"),
              ("august", "aug"), ("september", "sept", "sep"),
              ("october", "oct"), ("november", "nov"), ("december", "dec"))

    def month_day(value):
        tokens = value.split()
        month = next((index for index, names in enumerate(months, 1)
                      if any(name in tokens for name in names)), None)
        if month is None:
            return None
        days = [int(token) for token in tokens
                if token.isdecimal() and 1 <= int(token) <= 31]
        return (month, days[0]) if days else None

    pred_date, gt_date = month_day(pred_norm), month_day(gt_norm)
    return bool(pred_date and gt_date and pred_date != gt_date)


def text_similarity(text1: str, text2: str) -> float:
    t1 = normalize_text(text1)
    t2 = normalize_text(text2)

    if not t1 or not t2:
        return 0.0

    return SequenceMatcher(None, t1, t2).ratio()


def should_allow_text_similarity(pred_norm: str, gt_norm: str) -> bool:
    if len(pred_norm) < 8 or len(gt_norm) < 8:
        return False

    pred_tokens = set(pred_norm.split())
    gt_tokens = set(gt_norm.split())

    if not pred_tokens or not gt_tokens:
        return False

    overlap = len(pred_tokens & gt_tokens) / max(1, len(gt_tokens))
    return overlap >= 0.6


def has_negated_answer(pred_norm: str, gt_norm: str) -> bool:
    if not gt_norm or gt_norm not in pred_norm:
        return False

    escaped = re.escape(gt_norm)
    patterns = [
        rf"\bnot\s+{escaped}\b",
        rf"\bnot\s+(?:the\s+)?answer\s+is\s+{escaped}\b",
        rf"\b{escaped}\s+is\s+not\b",
        rf"\bno,\s*{escaped}\b",
        rf"\b不是\s*{escaped}\b",
        rf"\b{escaped}\s*不是\b",
        rf"\b并非\s*{escaped}\b",
    ]

    return any(re.search(pattern, pred_norm) for pattern in patterns)


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text