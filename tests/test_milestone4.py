import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sms_spam.final_eval import near_duplicate_groups
from sms_spam.llm import (
    LLMConfig,
    build_messages,
    parse_batch_labels,
    parse_label,
    predictions_from_labels,
    run_llm_classification,
    select_few_shot_examples,
    stratified_sample,
)
from sms_spam.stats import mcnemar_exact, paired_bootstrap_difference


def _records(n_ham: int = 12, n_spam: int = 6, prefix: str = "sms_") -> pd.DataFrame:
    rows = [(f"{prefix}{i:06d}", "ham", f"see you at {i} tonight") for i in range(n_ham)]
    rows += [
        (f"{prefix}{n_ham + i:06d}", "spam", f"WIN a prize {i}! call 0800{i:06d} now")
        for i in range(n_spam)
    ]
    return pd.DataFrame(rows, columns=["record_id", "label", "text"])


class FakeClient:
    """Answers 'spam' for messages containing 'prize', otherwise a configurable reply."""

    def __init__(self, other_reply: str = "ham") -> None:
        self.other_reply = other_reply
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, model, messages, **parameters):
        self.calls += 1
        text = messages[-1]["content"]
        reply = "spam" if "prize" in text else self.other_reply
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=reply), finish_reason="stop",
            )],
            model=model, system_fingerprint="fp_test",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1),
        )


class ParseLabelTests(unittest.TestCase):
    def test_accepts_leading_label(self):
        for response, expected in [
            ("spam", "spam"), (" Ham.", "ham"), ("SPAM\n", "spam"),
            ("Label: ham", "ham"), ("spam - it offers a prize", "spam"),
        ]:
            self.assertEqual(parse_label(response), expected, response)

    def test_rejects_ambiguous_or_missing(self):
        for response in [None, "", "not spam", "I think this is ham", "maybe", "spammy"]:
            self.assertIsNone(parse_label(response), response)

    def test_invalid_is_scored_as_wrong(self):
        records = _records(2, 2)
        parsed = pd.Series([None, "ham", None, "spam"], index=records["record_id"])
        predictions = predictions_from_labels(records, parsed)
        self.assertEqual(predictions["y_pred"].tolist(), ["spam", "ham", "ham", "spam"])
        self.assertEqual((predictions["parsed_label"] == "invalid").sum(), 2)


class FewShotTests(unittest.TestCase):
    def test_examples_are_balanced_and_deterministic(self):
        train = _records(30, 10)
        config = LLMConfig().few_shot
        first = select_few_shot_examples(train, config)
        second = select_few_shot_examples(train, config)
        self.assertEqual(first["record_id"].tolist(), second["record_id"].tolist())
        self.assertEqual(first["label"].value_counts().to_dict(), {"ham": 4, "spam": 4})
        self.assertTrue(set(first["record_id"]) <= set(train["record_id"]))

    def test_messages_alternate_examples_before_query(self):
        examples = _records(1, 1)
        messages = build_messages("v1_minimal", "query text", examples)
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertIn("query text", messages[-1]["content"])

    def test_stratified_sample_keeps_classes(self):
        sample = stratified_sample(_records(80, 20), 50, seed=42)
        self.assertEqual(sample["label"].value_counts().to_dict(), {"ham": 40, "spam": 10})


class LLMRunTests(unittest.TestCase):
    def test_run_logs_every_response_and_counts_invalid(self):
        records = _records(6, 4)
        config = LLMConfig(max_workers=2)
        client = FakeClient(other_reply="I cannot tell")
        with tempfile.TemporaryDirectory() as directory:
            result = run_llm_classification(
                records, split="val", prompt_id="v1_minimal", mode="zero_shot",
                config=config, client=client, output_dir=directory, progress=False,
            )
            lines = (result.run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
            saved_config = json.loads((result.run_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(len(lines), len(records))
        self.assertEqual(result.metrics["invalid_responses"], 6)
        self.assertEqual(result.metrics["recall_spam"], 1.0)
        self.assertEqual(result.metrics["fp"], 6)
        self.assertEqual(saved_config["model"], config.model)
        self.assertIn("system_prompt", saved_config)

    def test_resume_skips_answered_records(self):
        records = _records(4, 2)
        train = _records(20, 10, prefix="sms_9")
        config = LLMConfig(max_workers=1)
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            arguments = dict(
                split="test", prompt_id="v2_definition", mode="few_shot", config=config,
                train=train, output_dir=directory, progress=False,
            )
            run_llm_classification(records, client=client, **arguments)
            first_calls = client.calls
            result = run_llm_classification(records, client=client, **arguments)
        self.assertEqual(first_calls, len(records))
        self.assertEqual(client.calls, len(records))
        self.assertEqual(result.metrics["f1_spam"], 1.0)

    def test_few_shot_examples_cannot_overlap_evaluated_records(self):
        records = _records(20, 10)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            run_llm_classification(
                records, split="val", prompt_id="v1_minimal", mode="few_shot",
                config=LLMConfig(), train=records, client=FakeClient(),
                output_dir=directory, progress=False,
            )


class BatchParsingTests(unittest.TestCase):
    def test_labels_match_record_ids_in_any_order(self):
        response = "sms_000002 spam\nsms_000001 ham\n"
        self.assertEqual(
            parse_batch_labels(response, ["sms_000001", "sms_000002"]),
            {"sms_000001": "ham", "sms_000002": "spam"},
        )

    def test_bare_labels_match_in_order_only_when_complete(self):
        self.assertEqual(
            parse_batch_labels("ham\nspam\n", ["sms_000001", "sms_000002"]),
            {"sms_000001": "ham", "sms_000002": "spam"},
        )
        self.assertEqual(
            parse_batch_labels("ham\n", ["sms_000001", "sms_000002"]),
            {"sms_000001": None, "sms_000002": None},
        )


class StatsTests(unittest.TestCase):
    def test_identical_predictions_give_zero_difference(self):
        y = np.array(["ham"] * 40 + ["spam"] * 10)
        pred = y.copy()
        pred[:3] = "spam"
        result = paired_bootstrap_difference(y, pred, pred, n_resamples=500)
        self.assertEqual((result["delta_f1"], result["ci_low"], result["ci_high"]), (0, 0, 0))

    def test_better_model_has_positive_interval(self):
        y = np.array(["ham"] * 200 + ["spam"] * 50)
        weak = y.copy()
        weak[200:230] = "ham"
        result = paired_bootstrap_difference(y, weak, y, n_resamples=1000)
        self.assertGreater(result["ci_low"], 0)
        self.assertEqual(mcnemar_exact(y, weak, y)["fixed"], 30)


class GroupingTests(unittest.TestCase):
    def test_near_duplicates_share_a_group(self):
        records = pd.DataFrame({
            "record_id": ["a", "b", "c", "d"],
            "label": ["spam", "spam", "ham", "ham"],
            "text": [
                "Congratulations! You have won a 1000 pound prize. Call 09061234567 now",
                "Congratulations! You have won a 1000 pound prize. Call 09061234567 now!",
                "ok see you later",
                "OK  see you LATER",
            ],
        })
        groups = near_duplicate_groups(records)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], groups[3])
        self.assertNotEqual(groups[0], groups[2])


if __name__ == "__main__":
    unittest.main()
