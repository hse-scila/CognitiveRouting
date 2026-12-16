"""Shared preparation of training prompts and interpretation of generations."""

import re
from dataclasses import dataclass


_BOX = re.compile(r"\\boxed\s*\{")
_FINAL_HEADING = re.compile(
    r"^[ \t]*(?:\#{1,6}[ \t]+)?(?:\[|\*\*)?"
    r"(?:final (?:answer|solution)|answer)(?:\]|\*\*)?[ \t]*(?::|$)",
    re.IGNORECASE | re.MULTILINE,
)
_MATH = re.compile(
    r"\\\[.*?\\\]|\\\(.*?\\\)|(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<![\\$])\$(?!\$).*?(?<!\\)\$",
    re.DOTALL,
)
_LAYOUT = re.compile(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|bigg|Bigg|big|Big|displaystyle)\b")
_Y_ASSIGNMENT = re.compile(r"(?<![\\\w])y\s*(?:\{?\s*\(\s*x\s*\)\s*\}?)?\s*&?\s*=")
_SENTENCE_END = re.compile(r"\.(?=\s+[A-Z]|\s*$)|\n")
_FUNCTION_ALIASES = {
    "ln": "log", "tg": "tan", "ctg": "cot", "ctan": "cot",
    "asin": "arcsin", "acos": "arccos", "atan": "arctan", "acot": "arccot",
    "arctg": "arctan", "arcctg": "arccot",
}
_FUNCTION = re.compile(r"\\(" + "|".join(_FUNCTION_ALIASES) + r")\b")


def closing_brace(text, start):
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i
    return None


def extract_boxed(text: str) -> str:
    """Return the last boxed answer, or an empty string if it is incomplete."""
    if not text:
        return ""
    matches = list(_BOX.finditer(text))
    if not matches:
        return ""
    start = matches[-1].end()
    end = closing_brace(text, start)
    if end is None:
        return ""
    return text[start:end].strip()


def original_boxed(text: str) -> str:
    """Reproduce the literal marker and brace counting from c51c0ee."""
    marker = r"\boxed{"
    text = "" if text is None else str(text)
    last = text.rfind(marker)
    if last < 0:
        return ""
    start = last + len(marker)
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return ""


def original_answer(full_text: str, continuation: str) -> tuple[str, str]:
    """Keep the original score, labelling boxes inherited from the instruction."""
    marker = r"\boxed{"
    answer = original_boxed(full_text)
    if answer:
        return answer, "boxed" if marker in continuation else "prompt_box"
    if marker not in full_text:
        return "", "missing_box"
    suffix = full_text.rsplit(marker, 1)[1]
    return "", "empty_box" if suffix.lstrip().startswith("}") else "incomplete_box"


def reasoning_column(columns) -> str:
    matches = [name for name in ("reasoning", "solution_latex", "llm_solution") if name in columns]
    if len(matches) != 1:
        raise ValueError(f"Expected one teacher reasoning column, found {matches}")
    return matches[0]


def _without_boxes(text):
    kept = []
    offset = 0
    while match := _BOX.search(text, offset):
        kept.append(text[offset:match.start()])
        end = closing_brace(text, match.end())
        if end is None:
            return "".join(kept)
        offset = end + 1
    kept.append(text[offset:])
    return "".join(kept)


def _formula_key(text):
    text = _LAYOUT.sub("", text)
    text = re.sub(r"\\operatorname\{(\w+)\}", r"\\\1", text)
    text = _FUNCTION.sub(lambda match: "\\" + _FUNCTION_ALIASES[match[1]], text)
    text = re.sub(r"\\(?:cdot|times|[ ,;!:])|[\s$&]", "", text)
    text = re.sub(r"\^\{(\d+)\}", r"^\1", text)
    return text.strip(".,")


def _is_answer_fragment(text, reference, antiderivative):
    text = _LAYOUT.sub("", text)
    assignment = _Y_ASSIGNMENT.search(text)
    if assignment:
        last_expression = text[assignment.end():].rsplit("=", 1)[-1].strip()
        # Preserve a description of the method when the integral is unevaluated.
        if last_expression and not re.search(r"\\(?:i?int|oint)\b", last_expression):
            return True
    key = _formula_key(text)
    if reference and reference in key:
        return True
    return bool(antiderivative and (key == antiderivative or len(antiderivative) >= 12 and antiderivative in key))


def sanitize_reasoning(text: str, answer: str) -> str:
    """Keep derivation text while discarding answer sections and formula copies."""
    if heading := _FINAL_HEADING.search(text):
        text = text[:heading.start()]
    text = _without_boxes(text)
    text = re.sub(r"\[/?REASONING\]", "", text, flags=re.IGNORECASE)
    reference = _formula_key((extract_boxed(answer) or answer).rsplit("=", 1)[-1])
    antiderivative = re.sub(r"[+-]C(?:_\{?\d+\}?)?$", "", reference)
    if antiderivative == reference:
        antiderivative = ""

    def clean_plain(fragment):
        kept = []
        start = 0
        for match in _SENTENCE_END.finditer(fragment):
            sentence = fragment[start:match.start()]
            if not _is_answer_fragment(sentence, reference, antiderivative):
                kept.append(sentence + match.group())
            elif match.group() == "\n":
                kept.append("\n")
            start = match.end()
        if not _is_answer_fragment(fragment[start:], reference, antiderivative):
            kept.append(fragment[start:])
        return "".join(kept)

    kept = []
    start = 0
    for match in _MATH.finditer(text):
        kept.append(clean_plain(text[start:match.start()]))
        math = match.group()
        body = math[2:-2] if math.startswith(("\\", "$$")) else math[1:-1]
        if body.strip() and not _is_answer_fragment(body, reference, antiderivative):
            kept.append(math)
        start = match.end()
    kept.append(clean_plain(text[start:]))
    return "".join(kept).strip()


def encode_answer_supervision(tokenizer, prompt: str, target: str, max_tokens: int):
    """Keep the complete target and mask exactly the independently encoded prompt."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    if not target_ids or tokenizer.eos_token_id is None:
        raise ValueError("Answer supervision requires a nonempty target and an EOS token")
    input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
    if len(input_ids) > max_tokens:
        raise ValueError(f"Prompt and complete answer need {len(input_ids)} tokens (limit {max_tokens})")
    return input_ids, [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]


@dataclass(frozen=True)
class Generation:
    text: str
    answer: str
    token_count: int
    stop_reason: str
    answer_status: str


def read_generation(sequence, prompt_length: int, tokenizer, max_new_tokens: int, eos_token_id,
                    *, original_io=False) -> Generation:
    """Keep the continuation for auditing regardless of the extraction mode."""
    continuation = sequence[prompt_length:]
    token_ids = continuation.tolist() if hasattr(continuation, "tolist") else list(continuation)
    eos_ids = set(eos_token_id) if isinstance(eos_token_id, (list, tuple)) else {eos_token_id}
    stop_reason = "max_new_tokens" if len(token_ids) >= max_new_tokens else "other"
    for i, token_id in enumerate(token_ids):
        if int(token_id) in eos_ids:
            token_ids = token_ids[:i + 1]
            stop_reason = "eos"
            break
    text = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if original_io:
        full_text = tokenizer.decode(sequence, skip_special_tokens=True)
        answer, status = original_answer(full_text, text)
        return Generation(text, answer, len(token_ids), stop_reason, status)
    answer = extract_boxed(text)
    if answer:
        answer_status = "boxed"
    elif matches := list(_BOX.finditer(text)):
        answer_status = "incomplete_box" if closing_brace(text, matches[-1].end()) is None else "empty_box"
    else:
        answer_status = "missing_box"
    return Generation(text, answer, len(token_ids), stop_reason, answer_status)
