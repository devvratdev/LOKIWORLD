"""Checks for the order book environment, the verifier and the harness wiring.

Run from the repository root (standard library only, no extra packages):

    python -m unittest discover -s tests -v
"""
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import harness  # noqa: E402,F401  (puts the repo root first on sys.path)
from env import reference  # noqa: E402
from env.env import BASE_SLIPPAGE_BPS, TradingEnv  # noqa: E402
from env.verifier import verify, verify_detailed  # noqa: E402
from harness.agents import MockClient, run_noop, run_oracle  # noqa: E402
from harness.env import Env, PASS_SCORE  # noqa: E402
from harness.run import main, new_run_dir  # noqa: E402
from harness.runner import Limits, run_episode  # noqa: E402
from harness.tasks import TASKS, build_task  # noqa: E402
from harness.tools import check_args  # noqa: E402


class _NullLog:
    def write(self, record):
        pass


def play(task_id, actions):
    """Run (tool, args) calls through the harness Env and return the final score."""
    env = Env()
    env.reset(task_id)
    for name, args in actions:
        env.step(name, args)
    env.finalize()
    return env.score()


class TradingEnvTests(unittest.TestCase):
    def test_same_seed_and_actions_give_same_hashes(self):
        def run():
            env = TradingEnv()
            hashes = [env.reset(9)["state_hash"]]
            hashes.append(env.submit_order("buy", 700, None)["state_hash"])
            hashes.append(env.submit_order("sell", 300, 95.0)["state_hash"])
            hashes.append(env.cancel_order(2)["state_hash"])
            return hashes

        self.assertEqual(run(), run())

    def test_reset_does_not_touch_global_random(self):
        random.seed(123)
        expected = random.random()
        random.seed(123)
        TradingEnv().reset(5)
        self.assertEqual(random.random(), expected)

    def test_books_match_the_calibrated_arrival_mids(self):
        # tasks.json thresholds were calibrated on these books; a change to the
        # generator would silently invalidate them.
        for task in TASKS.values():
            mid = task["reference"].get("arrival_mid")
            if mid is None:
                continue
            book = TradingEnv().reset(task["seed"])["state"]["order_book"]
            self.assertAlmostEqual((book["bids"][0]["price"] + book["asks"][0]["price"]) / 2, mid, places=6)

    def test_book_shape(self):
        book = TradingEnv().reset(0)["state"]["order_book"]
        for side in ("bids", "asks"):
            self.assertEqual(len(book[side]), 5)
            for level in book[side]:
                self.assertTrue(100 <= level["quantity"] <= 1000)
        self.assertEqual([lv["price"] for lv in book["bids"]],
                         sorted((lv["price"] for lv in book["bids"]), reverse=True))
        self.assertEqual([lv["price"] for lv in book["asks"]],
                         sorted(lv["price"] for lv in book["asks"]))
        self.assertAlmostEqual(book["asks"][0]["price"] - book["bids"][0]["price"], 0.10, places=6)

    def test_slippage_grows_with_levels_walked(self):
        env = TradingEnv()
        book = env.reset(6)["state"]["order_book"]
        qty = book["asks"][0]["quantity"] + book["asks"][1]["quantity"]
        fills = env.submit_order("buy", qty, None)["fills"]
        self.assertEqual(len(fills), 2)
        for walked, fill in enumerate(fills):
            bps = BASE_SLIPPAGE_BPS + 2.0 * walked
            self.assertAlmostEqual(fill["price"], round(fill["quoted_price"] * (1 + bps / 10_000), 4))

    def test_cash_and_holdings_add_up(self):
        env = TradingEnv()
        env.reset(3)
        out = env.submit_order("buy", 650, None)
        paid = sum(f["price"] * f["quantity"] for f in out["fills"])
        self.assertAlmostEqual(out["cash"], 100_000 - paid, places=3)
        self.assertEqual(out["holdings"], 650)

    def test_buys_are_capped_by_cash(self):
        env = TradingEnv()
        env.reset(6)
        out = env.submit_order("buy", 5000, None)
        self.assertGreaterEqual(out["cash"], 0)
        self.assertLess(out["filled_quantity"], 5000)

    def test_short_selling_is_rejected(self):
        env = TradingEnv()
        env.reset(1)
        out = env.submit_order("sell", 1, None)
        self.assertEqual(out["status"], "rejected")
        self.assertEqual(out["step_count"], 1)

    def test_non_finite_limit_prices_are_rejected(self):
        for price in (float("nan"), float("inf"), float("-inf")):
            env = TradingEnv()
            env.reset(6)
            out = env.submit_order("buy", 100, price)
            self.assertEqual(out["status"], "rejected", price)
            self.assertEqual(env.holdings, 0)

    def test_limit_remainder_rests_and_can_be_cancelled(self):
        env = TradingEnv()
        book = env.reset(6)["state"]["order_book"]
        out = env.submit_order("buy", 50, round(book["asks"][0]["price"] - 1, 2))
        self.assertEqual(out["status"], "unfilled")
        self.assertTrue(out["resting"])
        self.assertTrue(env.cancel_order(out["order_id"])["success"])
        self.assertFalse(env.cancel_order(out["order_id"])["success"])

    def test_tools_need_a_reset(self):
        with self.assertRaises(RuntimeError):
            TradingEnv().get_market_depth()


class ArgumentCheckTests(unittest.TestCase):
    def test_nan_and_infinity_from_json_are_rejected(self):
        for raw in ('{"side":"buy","quantity":10,"price":NaN}',
                    '{"side":"buy","quantity":10,"price":Infinity}'):
            self.assertIn("finite", check_args("submit_order", json.loads(raw)))

    def test_valid_and_invalid_orders(self):
        self.assertIsNone(check_args("submit_order", {"side": "buy", "quantity": 10, "price": None}))
        self.assertIsNotNone(check_args("submit_order", {"side": "BUY", "quantity": 10, "price": None}))
        self.assertIsNotNone(check_args("submit_order", {"side": "buy", "quantity": 0, "price": None}))
        self.assertIsNotNone(check_args("submit_order", {"side": "buy", "quantity": True, "price": None}))
        self.assertIsNotNone(check_args("submit_order", {"side": "buy", "quantity": 10}))
        self.assertIsNotNone(check_args("submit_order", {"side": "buy", "quantity": 10, "price": 0}))


class VerifierTests(unittest.TestCase):
    def test_reference_solves_every_task_and_noop_scores_zero(self):
        for task_id in TASKS:
            task = build_task(task_id)
            env = Env()
            env.reset(task_id)
            run_oracle(env, task)
            env.finalize()
            self.assertEqual(env.score()["total"], 1.0, task_id)

            env = Env()
            env.reset(task_id)
            run_noop(env, task)
            env.finalize()
            self.assertEqual(env.score()["total"], 0.0, task_id)

    def test_steps_that_trade_nothing_earn_nothing(self):
        for task_id in TASKS:
            for action in (("cancel_order", {"order_id": 1}),
                           ("submit_order", {"side": "sell", "quantity": 10 ** 6, "price": None})):
                self.assertEqual(play(task_id, [action])["total"], 0.0, (task_id, action[0]))

    def test_naive_strategies_fail_as_calibrated(self):
        self.assertLess(play("t1_block_buy_500", [("submit_order", {"side": "buy", "quantity": 500, "price": None})])["total"], PASS_SCORE)
        self.assertLess(play("t1_limit_discipline_buy_800", [("submit_order", {"side": "buy", "quantity": 800, "price": None})])["total"], PASS_SCORE)
        churn = [("submit_order", {"side": s, "quantity": q, "price": None})
                 for s, q in (("buy", 400), ("sell", 400), ("buy", 100), ("sell", 100))]
        self.assertLess(play("t2_inventory_capped_churn", churn)["total"], PASS_SCORE)

    def test_volatility_shock_fires_after_three_agent_steps(self):
        env = Env()
        env.reset("t2_volatility_shock_liquidation")
        before = env.get_market_depth()["bids"][0]["price"]
        for _ in range(3):
            env.step("cancel_order", {"order_id": 99})
        after = env.get_market_depth()["bids"][0]["price"]
        self.assertAlmostEqual(after, round(before * 0.92, 2))
        self.assertEqual(sum(1 for e in env.log if e.get("event") == "volatility_shock"), 1)

    def test_setup_actions_are_not_agent_steps(self):
        env = Env()
        env.reset("t2_volatility_shock_liquidation")
        self.assertEqual(env.agent_steps, 0)
        self.assertEqual(env.get_portfolio()["holdings"], 800)

    def test_reward_stays_in_range(self):
        task = build_task("t2_inventory_capped_churn")
        for qty in (1, 50, 400, 900):
            env = Env()
            env.reset(task.task_id)
            env.submit_order("buy", qty, None)
            env.finalize()
            total = verify(task.config, env.log, env._env.get_portfolio())
            self.assertTrue(0.0 <= total <= 0.8, (qty, total))

    def test_unknown_operator_is_an_error(self):
        config = {**build_task("demo_task").config,
                  "success_criteria": [{"metric": "agent_steps", "operator": "~", "value": 1}]}
        with self.assertRaises(ValueError):
            verify_detailed(config, [], {})

    def test_reference_uses_the_engine_slippage_constant(self):
        self.assertIs(reference.BASE_SLIPPAGE_BPS, BASE_SLIPPAGE_BPS)

    def test_score_matches_verify(self):
        # Env.score() runs the verifier once; its total must be verify()'s reward.
        for task_id, actions in (("demo_task", []),
                                 ("t1_block_buy_500", [("submit_order", {"side": "buy", "quantity": 500, "price": None})])):
            env = Env()
            env.reset(task_id)
            for name, args in actions:
                env.step(name, args)
            env.finalize()
            out = env.score()
            self.assertEqual(out["total"], verify(env.task.config, env.log, env._env.get_portfolio()))
            self.assertIn("criteria_passed", out)
            self.assertIn("metrics", out)

    def test_demo_oracle_holds_for_any_seed(self):
        # Every level holds >= 100 shares, so the one 100-share market buy never walks
        # the book, whichever seed SEED_OVERRIDE picks.
        for seed in range(100):
            env = Env()
            env.reset("demo_task", seed)
            run_oracle(env, env.task)
            env.finalize()
            self.assertEqual(env.score()["total"], 1.0, seed)


class HarnessTests(unittest.TestCase):
    def test_mock_solver_and_idle_episodes(self):
        for task_id in TASKS:
            env = Env()
            out = run_episode(env, task_id, None, MockClient("solver"), "", Limits(), _NullLog())
            self.assertEqual(out["termination"], "success", task_id)
            env = Env()
            out = run_episode(env, task_id, None, MockClient("idle"), "", Limits(), _NullLog())
            self.assertEqual(out["termination"], "failure", task_id)
            self.assertEqual(out["reward"]["total"], 0.0, task_id)


class RunConfigTests(unittest.TestCase):
    def test_runs_started_in_the_same_second_get_separate_log_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = new_run_dir(tmp, "20260101-000000")
            second = new_run_dir(tmp, "20260101-000000")
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir() and second.is_dir())

    def test_bad_run_limits_are_configuration_errors(self):
        for name, raw in (("MAX_STEPS", "abc"), ("MAX_STEPS", "0"), ("MAX_SECONDS", "1.5")):
            with mock.patch.dict(os.environ, {name: raw}), mock.patch("builtins.print"):
                self.assertEqual(main(), 3, (name, raw))


if __name__ == "__main__":
    unittest.main()
