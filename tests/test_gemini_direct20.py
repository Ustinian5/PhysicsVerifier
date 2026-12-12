"""Synthetic request pairs for the Gemini single-pass delivery check."""

from copy import deepcopy
import json
import unittest

from rule_framework import verifier_english as en
from scripts.gemini_direct20 import build_direct


def requests_for(row, materials):
    shared = dict(model="gemini-3.8-flash", temperature=0, top_p=1, stream=False)
    pure = dict(shared, max_tokens=16384, messages=en.direct_messages(row, en.STEP_DIRECT))
    prepared = en.direct_messages(row, en.STEP_CHECK)
    prepared[1]["content"] += "\n" + en.QUERY
    prepared.append(dict(role="assistant", content='{"queries":["kinematics"]}'))
    packet = {"stage": "CHECK", "Reference material": materials}
    prepared.append(dict(role="user", content=json.dumps(packet, ensure_ascii=False)
                         + "\nCheck the complete current solution."))
    return pure, dict(shared, max_tokens=16000, messages=prepared)


class GeminiDirect20Test(unittest.TestCase):
    def setUp(self):
        self.row = dict(question="求小球的位移 Δx。", prediction="v = at\nΔx = vt", context="初速为零。")
        self.materials = [
            dict(id=f"procedure_{i:024x}", title=f"Check {i}", text=f"条件 {i}\nVerify Δx.")
            for i in (5, 1, 3, 4, 2, 6)
        ]

    def test_only_materials_are_added_in_delivery_order(self):
        pure, check = requests_for(self.row, self.materials)
        original = deepcopy((pure, check))
        direct = build_direct(pure, check)
        self.assertEqual((pure, check), original)
        self.assertEqual({k: v for k, v in direct.items() if k != "messages"},
                         {k: v for k, v in pure.items() if k != "messages"})
        system, user = direct["messages"]
        self.assertEqual(system, pure["messages"][0])
        self.assertEqual(user["role"], "user")
        self.assertTrue(user["content"].startswith(pure["messages"][1]["content"][:-1] + ","))
        fields = json.loads(user["content"])
        self.assertEqual(list(fields), ["question", "prediction", "context", "Reference material"])
        self.assertEqual(fields.pop("Reference material"), self.materials)
        self.assertEqual(fields, self.row)

    def test_rejects_mismatched_target(self):
        for field in self.row:
            with self.subTest(field=field):
                pure, _ = requests_for(self.row, self.materials)
                _, check = requests_for({**self.row, field: "other"}, self.materials)
                with self.assertRaises(ValueError):
                    build_direct(pure, check)

    def test_rejects_wrong_count_and_duplicate_ids(self):
        for issue, items in (
            ("short", self.materials[:-1]),
            ("long", self.materials + [dict(id="extra", title="Extra", text="Extra text")]),
            ("duplicate id", self.materials[:-1] + [dict(self.materials[-1], id=self.materials[0]["id"])]),
        ):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                build_direct(*requests_for(self.row, items))

    def test_rejects_answer_labels(self):
        for where in ("pure", "check", "both", "material", "packet"):
            with self.subTest(where=where):
                items = deepcopy(self.materials)
                if where == "material":
                    items[0]["label"] = "answer"
                pure, check = requests_for(self.row, items)
                labeled = json.dumps(dict(self.row, label="answer"), ensure_ascii=False)
                if where in ("pure", "both"):
                    pure["messages"][1]["content"] = labeled
                if where in ("check", "both"):
                    check["messages"][1]["content"] = labeled + "\n" + en.QUERY
                if where == "packet":
                    packet, suffix = check["messages"][-1]["content"].split("\n", 1)
                    fields = dict(json.loads(packet), label="answer")
                    check["messages"][-1]["content"] = json.dumps(fields, ensure_ascii=False) + "\n" + suffix
                with self.assertRaises(ValueError):
                    build_direct(pure, check)
