from sciverx.evaluation.perturbation import classify


def test_numeric_edit_in_the_fact_part():
    c = classify("Ours reaches 92.4 F1, suggesting better recall.", "Ours reaches 94.2 F1, suggesting better recall.")
    assert c["kind"] == "numeric" and c["where"] == "fact"
    assert c["changed"] == [{"from": "92.4", "to": "94.2"}]


def test_text_edit_only_in_the_interpretation():
    c = classify("Ours reaches 92.4 F1, suggesting global context helps.",
                 "Ours reaches 92.4 F1, suggesting local context helps.")
    assert c["kind"] == "text" and c["where"] == "interpretation"


def test_mixed_edit_across_both_parts_and_no_clause():
    c = classify("A beats B by 3 points, indicating higher recall.", "A trails B by 5 points, indicating lower recall.")
    assert c["kind"] == "mixed" and c["where"] == "both"
    assert classify("A has 3 layers.", "A has 4 layers.")["where"] == "no_clause"


def test_heavy_rewrite_and_identical_sentences():
    assert classify("The model is fast on small inputs.", "Latency doubles whenever batch size grows past 64 tokens.")["kind"] == "rewrite"
    assert classify("Same sentence.", "Same sentence.")["kind"] == "none"
