from __future__ import annotations


def aggregate(layer1_results: list[str], layer3_results: list[str]) -> float:
    k_correct = sum(1 for result in layer1_results if result == "verified")
    k_wrong = sum(1 for result in layer1_results if result == "refuted")
    if k_correct + k_wrong == 0:
        r_layer1 = 0.0
    else:
        r_layer1 = (k_correct - k_wrong) / (k_correct + k_wrong)

    j_total = sum(1 for result in layer3_results if result != "unverifiable")
    j_match = sum(1 for result in layer3_results if result == "verified")
    if j_total == 0:
        r_layer3 = 0.0
    else:
        r_layer3 = j_match / j_total

    return 0.5 * r_layer1 + 0.5 * r_layer3
