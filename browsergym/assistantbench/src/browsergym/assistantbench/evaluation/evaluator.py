# todo export evaluation to a python package

import json
import math

import numpy as np

from .evaluate_utils.evaluate_factory import get_evaluator
from .evaluate_utils.utils import _fix_comma

_JSON_START_CHARS = frozenset(' \t\n\r{["-0123456789tfn')


def find_isnan(samp):
    t = type(samp)
    if t is float:
        return math.isnan(samp)
    if t is str or t is int or t is bool or samp is None or t is list or t is dict:
        return False
    try:
        return bool(np.isnan(samp))
    except Exception:
        return False


def fix_ans(answer):
    if type(answer) is not str or "'" not in answer:
        return answer
    try:
        answer = (
            answer.replace("{'", '{"')
            .replace("', '", '", "')
            .replace("': '", '": "')
            .replace("'}", '"}')
        )
        answer = answer.replace("': ", '": ')
        return answer
    except Exception:
        return answer


def _try_json_loads(text: str):
    if type(text) is str and (not text or text[0] not in _JSON_START_CHARS):
        return None, False
    try:
        return json.loads(text), True
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, False


def parse_answer(answer):
    if len(answer) == 1:
        first = answer[0]
        ans, is_num = fix_number(first)
        if is_num:
            return ans, "number"
        parsed, ok = _try_json_loads(fix_ans(first))
        if ok:
            return [parsed], "json"
        return first, "string"
    else:
        parsed_list = []
        for ex in answer:
            parsed, ok = _try_json_loads(fix_ans(ex))
            if not ok:
                return answer, "string list"
            parsed_list.append(parsed)
        return parsed_list, "json"


def fix_number(number):
    t = type(number)
    if t is str:
        if (
            "," not in number
            and "$" not in number
            and "%" not in number
            and "sqft" not in number
            and "square kilometers" not in number
        ):
            try:
                return float(number), True
            except (ValueError, TypeError):
                stripped = number.strip()
                if len(stripped) != len(number):
                    try:
                        return float(stripped), True
                    except (ValueError, TypeError):
                        return number, False
                return number, False
        copy_ans = " ".join(" ".join(" ".join(number.split("$")).split("%")).split("sqft")).strip()
        if "square kilometers" in copy_ans:
            copy_ans = copy_ans.replace(" square kilometers", "")
        if "," in copy_ans:
            copy_ans = _fix_comma(copy_ans)
        try:
            return float(copy_ans), True
        except (ValueError, TypeError):
            return number, False
    elif t is int:
        return float(number), True
    else:
        return number, True


def fix_prediction(prediction, gold_answer, evaluator):
    if (
        type(prediction) == list
        and len(prediction) == 1
        and (
            type(prediction[0]) == int
            or ((type(prediction[0]) == str) and prediction[0].isnumeric())
        )
    ):
        prediction = fix_number(prediction[0])

    if type(prediction) != list:
        prediction, is_num = fix_number(prediction)
        if evaluator == "json":
            try:
                prediction = [json.loads(pred) for pred in prediction.split("\n")]
            except Exception:
                prediction = [prediction]

    if (hasattr(type(prediction), "__len__")) and (len(prediction) == 0):
        return prediction, False

    if (type(prediction) == list and len(prediction) > 1) and type(gold_answer) == float:
        return prediction, False

    return prediction, True


def question_scorer(prediction, gold_answer):
    if type(prediction) is str:
        parsed, ok = _try_json_loads(prediction)
        if ok:
            prediction = parsed

    answer_list = (
        [x for x in gold_answer.split("\n") if len(x.strip()) > 0]
        if type(gold_answer) != list
        else gold_answer
    )
    gold_answer, evaluator = parse_answer(answer_list)
    prediction, run_eval = fix_prediction(prediction, gold_answer, evaluator)

    has_ans = 1.0
    if (type(prediction) != float and len(prediction) == 0) or find_isnan(prediction):
        has_ans = 0.0

    if type(prediction) == list:
        if all(
            (type(pred) not in {float, int} and len(pred) == 0) or find_isnan(pred)
            for pred in prediction
        ):
            has_ans = 0

    if not run_eval:
        return 0.0, has_ans

    metric_eval = get_evaluator(evaluator)
    accuracy = metric_eval(prediction, gold_answer)
    return accuracy, has_ans
