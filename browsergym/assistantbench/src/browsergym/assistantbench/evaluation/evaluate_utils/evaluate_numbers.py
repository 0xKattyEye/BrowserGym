import math
from typing import Union


# Renamed calc_z function to distance_function_log
def distance_function_log(pred: float, gold: float):
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return 0
    if pred == gold:
        return 1
    if pred < 0 and gold < 0:
        pred, gold = -pred, -gold
    elif pred < 0 or gold < 0:
        return 0
    if pred == 0:
        pred = 1e-4
    if gold == 0:
        gold = 1e-4
    if pred > gold:
        return max(0.0, 1.0 - math.log(pred / gold))
    return max(0.0, 1.0 - math.log(gold / pred))


def evaluate_numbers(pred: Union[float, str], gold: float):
    if type(pred) is not float and type(pred) is not int:
        try:
            pred = float(pred)
        except ValueError:
            return 0
    if type(gold) is not float and type(gold) is not int:
        try:
            gold = float(gold)
        except ValueError:
            return 0
    return distance_function_log(pred, gold)
