"""Does not load any model or invoke a GPU."""

import sys
import unittest
from types import SimpleNamespace as Box
from unittest.mock import patch

import numpy as np
import pandas as pd
from replay import ReplayCausilo, Session, selected

from tfm_toolkit import Predictor
from tfm_toolkit.interpretability import partial_dependence, what_if_by_class


class Dummy:
    def __init__(self, **kw):
        self._engine = Box(state=Box(runner=None))

    def fit(self, x, y):
        self.classes_ = np.unique(y)
        self.y = y
        return self

    def predict_proba(self, x):
        p = x["x"].to_numpy() / 10
        return np.column_stack((1 - p, p))

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


class DummyRegressor(Dummy):
    def predict(self, x):
        return x["x"].to_numpy() * 2.0


def fake_session(model):
    # No torch import. Only the selection and cleanup paths are used.
    s = Session.__new__(Session)
    s.closed = s.ready = False
    s.original = model
    s.model = Box()
    s.gains = {}
    s.compatible = lambda: not s.closed
    return s


class LocalTests(unittest.TestCase):
    def test_scope_and_nested_restoration(self):
        a, b = Dummy(), Dummy()
        x, y = fake_session(a), fake_session(b)
        self.assertIs(selected(a), a)
        with self.assertRaisesRegex(RuntimeError, "manual exit"):
            with x.active():
                self.assertIs(selected(a), x.model)
                self.assertIs(selected(b), b)
                with y.active():
                    self.assertIs(selected(b), y.model)
                self.assertIs(selected(a), x.model)
                raise RuntimeError("manual exit")
        self.assertIs(selected(a), a)
        x.close()
        x.close()
        with x.active():
            self.assertIs(selected(a), a)

    def test_plain_estimator_on_unavailable_gpu_and_incompatible_sdk(self):
        sdk = Box(CausiloClassifier=Dummy, CausiloRegressor=DummyRegressor)
        torch = Box(cuda=None)
        for ver in ("1.5.1", "2.0"):
            sdk.__version__ = ver
            fake = {
                "causilo": sdk,
                "torch": torch,
                "causilo.v1_5.execution.device_mean": Box(_resident=lambda *_: False),
                "causilo.v1_5.execution.direct": Box(EnsembleRunner=Dummy),
            }
            with patch.dict(sys.modules, fake):
                for task in ("classification", "regression"):
                    x = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=[85, 85, 92])
                    backend = ReplayCausilo(task)
                    predictor = Predictor(backend=backend).fit(x, pd.Series([0, 1, 1], index=x.index))
                    run = predictor.predict_with_context(x, retain_for_explanation=True)
                    with backend.accelerate(predictor) as sess:
                        self.assertFalse(sess.ready)
                        self.assertTrue(sess.reason)
                        self.assertIs(selected(sess.original), sess.original)
                        if task == "classification":
                            prob = what_if_by_class(run, {"change": {"x": 6.0}})[1].predictions
                            np.testing.assert_equal(prob.to_numpy(), np.full((3, 1), 0.6))
                        else:
                            curve = partial_dependence(run, {"x": [1.0, 7.0]}, batch_queries="auto")
                            np.testing.assert_equal(curve.average.to_numpy(), [2.0, 14.0])
                    self.assertTrue(sess.closed)
                    self.assertIs(selected(sess.original), sess.original)

    def test_estimator_view_bypasses_checkpoint_export(self):
        from dataclasses import dataclass

        class NoExport:
            def __getstate__(self):
                raise AssertionError("A fitted model must never be serialized")

            def get_params(self, deep=False):
                assert not deep
                return {}

        @dataclass
        class Fit:
            runner: object
            caches: tuple
            dataset: object

        runner = Box(
            device=Box(type="cuda"),
            memory_budget_bytes=None,
            weights=None,
            model=Box(training=False),
            _model_runner=Box(predict_cached=lambda *args: None),
        )
        cls = NoExport()
        fit = Fit(runner, (object(),), Box(codec=None))
        cls._engine = Box(state=fit, task="regression", model=runner.model)
        fake = {
            "causilo": Box(__version__="1.5.1"),
            "torch": Box(
                cuda=Box(current_stream=lambda _: 0),
                is_autocast_enabled=lambda _: False,
                are_deterministic_algorithms_enabled=lambda: True,
            ),
            "causilo.v1_5.execution.device_mean": Box(_resident=lambda *_: True),
            "causilo.v1_5.execution.direct": Box(EnsembleRunner=Box),
        }
        with patch.dict(sys.modules, fake):
            sess = Session(cls)
            self.assertIsNone(sess.reason)
            with sess.active():
                trial = selected(cls)
                self.assertIsNot(cls, trial)
                self.assertIsNot(cls._engine, trial._engine)
                self.assertIs(trial._engine.model, runner.model)
                self.assertIs(trial._engine.state.caches, fit.caches)
                self.assertIsNot(trial._engine.state.runner, runner)
                self.assertIsNot(trial._engine.state.runner._model_runner, runner._model_runner)
            sess.close()
            self.assertIs(selected(cls), cls)
            self.assertIs(cls._engine.state, fit)

    def test_error_releases_captured_storage(self):
        s = fake_session(Dummy())
        s.reason = None
        s.fallbacks = 0
        s.cache = object()
        s.weights = None
        s.standard = Box(predict_cached=lambda x, c, weights: x)
        s.runner = Box(device="fake")
        s.torch = Box(is_inference_mode_enabled=lambda: True)
        x = Box(device="fake")
        with patch.object(s, "_prepare", side_effect=ArithmeticError("oracle mismatch")):
            self.assertIs(s.predict(x, s.cache), x)
        self.assertIn("oracle mismatch", s.reason)
        self.assertIsNone(s.graph)
        self.assertEqual(s.fallbacks, 1)
        self.assertFalse(s.ready)

    def test_refit_and_alternate_stream_select_ordinary(self):
        s = Session.__new__(Session)
        s.reason = None
        s.closed = False
        s.runner = Box(weights=None, model=Box(training=False), _model_runner="base")
        s.standard = "base"
        s.weights = None
        s.owner = Box(state=object())
        s.state = s.owner.state
        s.original = Box(_engine=s.owner)
        s.model = object()
        s.runner.device = 0
        s.stream = 0
        s.torch = Box(
            is_autocast_enabled=lambda _: False,
            are_deterministic_algorithms_enabled=lambda: True,
        )
        s.cuda = Box(current_stream=lambda _: 0)
        with s.active():
            self.assertIs(selected(s.original), s.model)
            s.stream = 1
            self.assertIs(selected(s.original), s.original)
            s.stream = 0
            s.owner.state = object()
            self.assertIs(selected(s.original), s.original)


if __name__ == "__main__":
    unittest.main()
