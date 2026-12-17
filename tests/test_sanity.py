"""Offline unit tests verifying data hygiene, method configs, credential guards, and metrics."""

import os
import unittest
from datetime import datetime
from unittest.mock import patch

from src import data, eval as ev, judge_validate, llm, runner, stats


class TestTAVMemSanity(unittest.TestCase):
    def test_lme_date_parsing_and_chronological_sort(self):
        dt = data.parse_lme_date("2023/05/20 (Sat) 02:21")
        self.assertEqual(dt, datetime(2023, 5, 20, 2, 21))

        sample_q = {
            "haystack_session_ids": ["s_late", "s_early", "s_mid"],
            "haystack_dates": [
                "2023/06/10 (Sat) 14:00",
                "2023/05/01 (Mon) 09:30",
                "2023/05/20 (Sat) 02:21",
            ],
            "haystack_sessions": [[{"role": "user", "content": "c"}], [{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]],
        }
        ordered = data.lme_sessions(sample_q)
        self.assertEqual([s["id"] for s in ordered], ["s_early", "s_mid", "s_late"])

    def test_locomo_date_parsing(self):
        dt = data.parse_locomo_date("1:56 pm on 8 May, 2023")
        self.assertEqual(dt, datetime(2023, 5, 8, 13, 56))

    def test_paper_canonical_method_factory(self):
        canonical_names = [
            "fullctx",
            "rag_k10",
            "rag_k25",
            "rag_k45",
            "mem0",
            "mem0_k30",
            "amem",
            "hipporag",
            "hipporag_prov",
            "tavmem",
            "tavmem_compact",
            "tavmem_closure",
            "tavmem_no_conflict",
            "tavmem_event_sort",
            "tavmem_adaptive",
            "tavmem_no_chunk",
            "tavmem_no_rich",
            "tavmem_no_prov",
            "tavmem_k20",
            "tavmem_k20_no_anchor",
        ]
        for name in canonical_names:
            m = runner.make_method(name)
            self.assertIsNotNone(m)

        default_tav = runner.make_method("tavmem")
        self.assertEqual(default_tav.topk_facts, 60)
        self.assertEqual(default_tav.k_chunks, 38)
        self.assertAlmostEqual(default_tav.anchor_beta, 0.22)
        self.assertFalse(default_tav.sort_by_event)
        self.assertFalse(default_tav.chain_closure)

        closure_tav = runner.make_method("tavmem_closure")
        self.assertTrue(closure_tav.chain_closure)

    def test_placeholder_credential_guard(self):
        with patch.dict(
            os.environ,
            {
                "TAVMEM_BASE_URL": "https://api.example.com/v1/chat/completions",
                "TAVMEM_API_KEY": "YOUR_API_KEY",
            },
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                llm._validate_credentials("https://api.example.com/v1/chat/completions", "YOUR_API_KEY", "answer")

    def test_metrics_and_statistics(self):
        self.assertAlmostEqual(ev.token_f1("in 2022", "2022"), 2 / 3, places=4)
        self.assertAlmostEqual(judge_validate.cohens_kappa([(True, True), (False, False), (True, True)]), 1.0, places=4)
        qvals = stats.bh_fdr([0.001, 0.04, 0.2])
        self.assertEqual(len(qvals), 3)
        self.assertLessEqual(qvals[0], qvals[1])
        self.assertLessEqual(qvals[1], qvals[2])


if __name__ == "__main__":
    unittest.main()
