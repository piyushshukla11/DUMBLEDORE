from __future__ import annotations

import sys
import types

import pytest
from audio_fixtures import noise

from dumbledore.voice.audio import FRAME_BYTES, AudioError, frame_ms
from dumbledore.voice.wake import (
    OpenWakeWordDetector,
    ScoreGate,
    check_word,
    download_wake_models,
    wait_for_wake,
)

FRAME = b"\x00" * FRAME_BYTES


def test_gate_fires_once_then_cools_down() -> None:
    gate = ScoreGate(threshold=0.5, cooldown_ms=400)
    assert not gate.update(0.2)
    assert gate.update(0.9)
    assert not gate.update(0.95)  # still cooling
    steps = int(400 / frame_ms()) + 1
    for _ in range(steps):
        gate.update(0.0)
    assert gate.update(0.9)


def test_gate_reset() -> None:
    gate = ScoreGate()
    gate.update(0.9)
    gate.reset()
    assert gate.update(0.9)


def test_check_word() -> None:
    assert check_word("alexa") == "alexa"
    with pytest.raises(AudioError, match="Unknown wake word"):
        check_word("dumbledore")


class FakeModel:
    def __init__(self, scores: list[float], key: str = "hey_jarvis_v0.1") -> None:
        self.scores = list(scores)
        self.key = key
        self.resets = 0
        self.frames: list[int] = []

    def predict(self, samples):
        self.frames.append(len(samples))
        return {self.key: self.scores.pop(0) if self.scores else 0.0, "other": 0.99}

    def reset(self) -> None:
        self.resets += 1


def detector_with(model: FakeModel) -> OpenWakeWordDetector:
    pytest.importorskip("numpy")
    det = OpenWakeWordDetector("hey_jarvis", threshold=0.5)
    det._model = model
    return det


def test_detector_uses_only_its_own_word() -> None:
    model = FakeModel([0.1, 0.2, 0.8])
    det = detector_with(model)
    assert [det.process(FRAME) for _ in range(3)] == [False, False, True]
    assert model.frames == [1280, 1280, 1280]


def test_detector_reset_clears_model() -> None:
    model = FakeModel([0.9])
    det = detector_with(model)
    det.process(FRAME)
    det.reset()
    assert model.resets == 1


def test_loading_new_style_api(monkeypatch) -> None:
    pytest.importorskip("numpy")
    seen: dict = {}
    pkg = types.ModuleType("openwakeword")
    mod = types.ModuleType("openwakeword.model")

    class M:
        def __init__(self, **kw) -> None:
            seen.update(kw)

        def predict(self, x):
            return {"hey_jarvis": 0.7}

    mod.Model = M  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    det = OpenWakeWordDetector("hey_jarvis")
    assert det.process(FRAME) is True
    assert seen == {"wakeword_models": ["hey_jarvis"], "inference_framework": "onnx"}


def test_loading_old_style_api(monkeypatch) -> None:
    pytest.importorskip("numpy")
    seen: dict = {}
    pkg = types.ModuleType("openwakeword")
    pkg.models = {"hey_jarvis": {"model_path": "/x/hey_jarvis.onnx"}}  # type: ignore[attr-defined]
    mod = types.ModuleType("openwakeword.model")

    class M:
        def __init__(self, wakeword_model_paths=None) -> None:
            seen["paths"] = wakeword_model_paths

        def predict(self, x):
            return {"hey_jarvis_v0.1": 0.0}

    mod.Model = M  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    assert OpenWakeWordDetector("hey_jarvis").process(FRAME) is False
    assert seen["paths"] == ["/x/hey_jarvis.onnx"]


def test_load_failure_points_to_setup(monkeypatch) -> None:
    pytest.importorskip("numpy")
    pkg = types.ModuleType("openwakeword")
    mod = types.ModuleType("openwakeword.model")

    def boom(**kw):
        raise RuntimeError("no file")

    mod.Model = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    with pytest.raises(AudioError, match="voice setup"):
        OpenWakeWordDetector("hey_jarvis").process(FRAME)


def test_download_models(monkeypatch) -> None:
    pkg = types.ModuleType("openwakeword")
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    assert "ships its models" in download_wake_models()
    calls: list[int] = []
    utils = types.ModuleType("openwakeword.utils")
    utils.download_models = lambda: calls.append(1)  # type: ignore[attr-defined]
    pkg.utils = utils  # type: ignore[attr-defined]
    assert "ready" in download_wake_models() and calls == [1]


class Counter:
    def __init__(self, fire_at: int) -> None:
        self.n = 0
        self.fire_at = fire_at

    def process(self, frame: bytes) -> bool:
        self.n += 1
        return self.n == self.fire_at

    def reset(self) -> None:
        pass


def test_wait_for_wake_stops_on_trigger() -> None:
    det = Counter(3)
    assert wait_for_wake(iter([FRAME] * 10), det) is True and det.n == 3


def test_muted_audio_is_never_analysed() -> None:
    det = Counter(1)
    assert wait_for_wake(iter([FRAME] * 5), det, is_muted=lambda: True) is False
    assert det.n == 0


def test_stop_request_and_exhausted_source() -> None:
    det = Counter(99)
    assert wait_for_wake(iter([FRAME] * 5), det, should_stop=lambda: True) is False
    assert det.n == 0
    assert wait_for_wake(iter([noise(80)]), Counter(99)) is False


def test_custom_model_file_is_validated(tmp_path) -> None:
    from dumbledore.voice.wake import check_model_file, model_label

    good = tmp_path / "dumbledore.onnx"
    good.write_bytes(b"x")
    assert check_model_file(good) == good and model_label(good) == "dumbledore"
    with pytest.raises(AudioError, match=r"\.onnx or \.tflite"):
        check_model_file(tmp_path / "notes.txt")
    with pytest.raises(AudioError, match="No wake word model"):
        check_model_file(tmp_path / "missing.onnx")
    big = tmp_path / "big.onnx"
    big.write_bytes(b"x" * 10)
    from dumbledore.voice import wake

    old, wake.MAX_MODEL_BYTES = wake.MAX_MODEL_BYTES, 5
    try:
        with pytest.raises(AudioError, match="unusually large"):
            check_model_file(big)
    finally:
        wake.MAX_MODEL_BYTES = old


def _fake_openwakeword(monkeypatch, seen: dict, scores: dict) -> None:
    pkg = types.ModuleType("openwakeword")
    mod = types.ModuleType("openwakeword.model")

    class M:
        def __init__(self, **kw) -> None:
            seen.update(kw)

        def predict(self, x):
            return scores

    mod.Model = M  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)


def test_custom_model_is_loaded_by_path_and_scored_under_its_file_name(
    tmp_path, monkeypatch
) -> None:
    pytest.importorskip("numpy")
    model = tmp_path / "rex.onnx"
    model.write_bytes(b"x")
    seen: dict = {}
    _fake_openwakeword(monkeypatch, seen, {"rex": 0.8, "hey_jarvis": 0.99})
    det = OpenWakeWordDetector(threshold=0.5, model_path=model)
    assert det.word == "rex"
    assert det.process(FRAME) is True  # not fooled by another word's score
    assert seen == {"wakeword_models": [str(model)], "inference_framework": "onnx"}
    assert det.last_score == 0.8


def test_custom_tflite_model_uses_the_tflite_runtime(tmp_path, monkeypatch) -> None:
    pytest.importorskip("numpy")
    model = tmp_path / "rex.tflite"
    model.write_bytes(b"x")
    seen: dict = {}
    _fake_openwakeword(monkeypatch, seen, {"rex": 0.1})
    OpenWakeWordDetector(model_path=model).process(FRAME)
    assert seen["inference_framework"] == "tflite"


def test_custom_model_with_old_api(tmp_path, monkeypatch) -> None:
    pytest.importorskip("numpy")
    model = tmp_path / "rex.onnx"
    model.write_bytes(b"x")
    seen: dict = {}
    pkg = types.ModuleType("openwakeword")
    mod = types.ModuleType("openwakeword.model")

    class M:
        def __init__(self, wakeword_model_paths=None) -> None:
            seen["paths"] = wakeword_model_paths

        def predict(self, x):
            return {"rex": 0.0}

    mod.Model = M  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    OpenWakeWordDetector(model_path=model).process(FRAME)
    assert seen["paths"] == [str(model)]
