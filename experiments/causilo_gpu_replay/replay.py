"""Experimental opt-in local adapter. Use in a dedicated inference worker.

One immutable Causilo 1.5.1 fit, one CUDA device and one query shape per
session. No method replacements on the shared SDK, original estimator or
Toolkit. The usual SDK handles all encoding, aggregation and decoding.
"""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

import pandas as pd

from tfm_toolkit.backends import Causilo

_active: ContextVar[Any] = ContextVar("local_causilo_forward", default=None)


def selected(model):
    session = _active.get()
    if session is not None and model is session.original and session.compatible():
        return session.model
    return model


class _Prepared:
    def __init__(self, estimator):
        self.estimator = estimator

    def __call__(self, frame):
        prediction = selected(self.estimator).predict(frame)
        return pd.Series(prediction, index=frame.index, name="prediction")

    def predict_proba(self, frame):
        prediction = selected(self.estimator).predict_proba(frame)
        return pd.DataFrame(prediction, index=frame.index, columns=self.estimator.classes_)


class ReplayCausilo(Causilo):
    """Prepare normally, then use an explicit session only for repeated predictions."""

    def prepare(self, X_context, y_context):
        from causilo import CausiloClassifier, CausiloRegressor

        classifier = self.task == "classification"
        if classifier and y_context.nunique() < 2:
            raise ValueError("Classification needs at least two context classes.")
        cls = CausiloClassifier if classifier else CausiloRegressor
        estimator = cls(**self.model_options)
        estimator.fit(X_context, y_context)
        return _Prepared(estimator)

    @staticmethod
    @contextmanager
    def accelerate(predictor):
        """Limit graph lifetime to one supplied full-context predictor."""
        scorer = getattr(predictor, "_predict_full", None)
        if not isinstance(scorer, _Prepared):
            raise ValueError("Fit a full-context Predictor with ReplayCausilo first.")
        session = Session(scorer.estimator)
        try:
            with session.active():
                yield session
        finally:
            session.close()


def _dense_forward(source, x, cache, weights, torch):
    """Verify the SDK used only full device stages. Capture that exact schedule."""
    from causilo.v1_5.execution.chunks import ChunkRunner
    from causilo.v1_5.execution.precision import run_inference
    from causilo.v1_5.execution.runner import ModelRunner

    signatures = []
    recorded = None

    class CheckedChunks(ChunkRunner):
        def run_indexed(self, operation, rows, workload, *, on_retry=None):
            signature = (workload.stage, tuple(rows.shape), rows.stride(), rows.dtype)
            if rows.device != self.device or on_retry is not None:
                raise ValueError("Expected a resident, untiled forward")
            if recorded is None:

                def checked(part, section):
                    if section is not None:
                        raise ValueError("The planner split this stage")
                    return operation(part, section)

                result = super().run_indexed(checked, rows, workload)
                if result.device != self.device:
                    raise ValueError("The planner spilled this stage")
                signatures.append(signature)
                return result
            if next(recorded, None) != signature:
                raise ValueError("Stage shape or precision changed during capture")
            return run_inference(self.device, operation, rows, None, stage=workload.stage)

    runner = ModelRunner(source.model, source.device)
    chunks = CheckedChunks(source.device)
    runner.feature_embedding.chunks = runner.row.chunks = chunks
    runner.columns.caches.chunks = runner.prediction.caches.chunks = chunks
    eager = runner.predict_cached(x, cache, weights=weights)
    if not signatures or eager.device != x.device:
        raise ValueError("Unsupported SDK execution path")
    recorded = iter(signatures)
    torch.cuda.current_stream(x.device).synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        rows = runner._encode_cached_rows(x, cache, weights)
        output = runner.prediction.predict_cached(
            rows, cache.prediction, num_classes=cache.num_classes, weights=weights
        )
    finally:
        graph.capture_end()
    if next(recorded, None) is not None:
        raise ValueError("Not all neural stages were captured")
    graph.replay()
    if not torch.equal(eager, output):
        raise ArithmeticError("Raw outputs differ on first replay")
    return graph, output


class Session:
    """A private view of a fitted estimator. No prediction answer cache."""

    def __init__(self, model):
        import causilo
        import torch

        self.torch = torch
        self.cuda = torch.cuda
        self.model = self.original = model
        self.owner = getattr(model, "_engine", None)
        self.state = getattr(self.owner, "state", None)
        self.replays = self.fallbacks = 0
        self.capture_ms = 0.0
        self.ready = self.closed = False
        self.reason = None
        self.gains = {}
        if (
            causilo.__version__ != "1.5.1"
            or self.state is None
            or getattr(self.owner, "task", None) not in ("classification", "regression")
        ):
            self.reason = "Requires a fitted 1.5.1 estimator"
            return
        from causilo.v1_5.execution.device_mean import _resident
        from causilo.v1_5.execution.direct import EnsembleRunner

        state = self.state
        runner = getattr(state, "runner", None)
        if (
            not isinstance(runner, EnsembleRunner)
            or runner.device.type != "cuda"
            or runner.memory_budget_bytes is not None
            or not state.caches
            or len(state.caches) != 1
            or state.dataset.codec is not None
            or not _resident(state.caches[0], runner.device)
            or not torch.are_deterministic_algorithms_enabled()
            or runner.model.training
        ):
            self.reason = (
                "Needs deterministic CUDA, single full resident cache and default memory planning"
            )
            return
        self.runner = runner
        self.stream = self.cuda.current_stream(runner.device)
        self.cache = state.caches[0]
        self.weights = runner.weights
        self.standard = runner._model_runner
        private = copy.copy(runner)
        private._model_runner = copy.copy(self.standard)
        private._model_runner.predict_cached = self.predict
        # copy.copy(estimator) would run Causilo's checkpoint export/import hooks.
        # Construct an unfitted estimator and share its immutable fit metadata.
        self.model = type(model)(**model.get_params(deep=False))
        vars(self.model).update(vars(model))
        self.model._engine = copy.copy(self.owner)
        self.model._engine.state = replace(state, runner=private)

    def compatible(self):
        return (
            not self.closed
            and not self.reason
            and getattr(self.original, "_engine", None) is self.owner
            and self.owner.state is self.state
            and self.runner._model_runner is self.standard
            and self.runner.weights is self.weights
            and not self.runner.model.training
            and self.cuda.current_stream(self.runner.device) == self.stream
            and not self.torch.is_autocast_enabled("cuda")
            and self.torch.are_deterministic_algorithms_enabled()
        )

    @contextmanager
    def active(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def _prepare(self, x):
        from causilo.v1_5.nn.layers.scaling import reuse_length_gains

        t0 = time.perf_counter_ns()
        side = self.cuda.Stream(device=x.device)
        side.wait_stream(self.stream)
        try:
            with self.cuda.stream(side), reuse_length_gains(self.gains):
                self.buf = self.torch.empty_strided(x.size(), x.stride(), dtype=x.dtype, device=x.device)
                self.buf.copy_(x)
                self.graph, self.output = _dense_forward(
                    self.standard, self.buf, self.cache, self.weights, self.torch
                )
                self.ready = True
        finally:
            self.stream.wait_stream(side)
            self.capture_ms = (time.perf_counter_ns() - t0) / 1e6
        self.replays += 1
        return self.output.clone()

    def predict(self, x, cache, *, weights=None):
        valid = (
            self.compatible()
            and cache is self.cache
            and weights is self.weights
            and x.device == self.runner.device
            and self.torch.is_inference_mode_enabled()
        )
        if valid and not self.ready:
            try:
                return self._prepare(x)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                self.reason = f"{type(error).__name__} {str(error)[:380]}"
                self._release()
        if (
            valid
            and self.ready
            and x.size() == self.buf.size()
            and x.dtype == self.buf.dtype
            and x.stride() == self.buf.stride()
        ):
            self.buf.copy_(x)
            self.graph.replay()
            self.replays += 1
            return self.output.clone()
        self.fallbacks += 1
        return self.standard.predict_cached(x, cache, weights=weights)

    def _release(self):
        self.ready = False
        self.graph = self.output = self.buf = None
        self.gains.clear()

    def close(self):
        if not self.closed:
            self.closed = True
            if self.ready:
                self.stream.synchronize()
            self.model = self.original
            self._release()

    def status(self):
        return dict(
            ready=self.ready,
            error=self.reason,
            replays=self.replays,
            fallbacks=self.fallbacks,
            capture_ms=self.capture_ms,
        )
