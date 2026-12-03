import multiprocessing
import sys
import time
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest

from datatrove.utils import word_tokenizers


def install_stanza_stub(
    monkeypatch: pytest.MonkeyPatch, pipeline: Callable[..., object], model_dir: str | Path
) -> None:
    stanza = ModuleType("stanza")
    core = ModuleType("stanza.pipeline.core")
    core.DEFAULT_MODEL_DIR = str(model_dir)
    core.DownloadMethod = Enum("DownloadMethod", ["REUSE_RESOURCES"])
    stanza.Pipeline = pipeline
    monkeypatch.setitem(sys.modules, "stanza", stanza)
    monkeypatch.setitem(sys.modules, "stanza.pipeline.core", core)
    monkeypatch.setattr(word_tokenizers, "check_required_dependencies", lambda *args: None)


def initialize_stanza(
    cache_dir: str, start: Any, active: Any, maximum: Any, calls: Any, worker_id: int, custom_dir: bool
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("HF_HOME", cache_dir)
        # The Hub constants are initialized on import, before the worker starts.
        from huggingface_hub import constants

        monkeypatch.setattr(constants, "HF_ASSETS_CACHE", cache_dir)

        def pipeline(*args: object, **kwargs: object) -> object:
            with active.get_lock():
                active.value += 1
                maximum.value = max(maximum.value, active.value)
                calls.value += 1
            time.sleep(0.3)
            with active.get_lock():
                active.value -= 1
            return object()

        install_stanza_stub(monkeypatch, pipeline, cache_dir + "/models")
        kwargs = (
            ({"dir": cache_dir + "/custom"} if worker_id == 0 else {"model_dir": cache_dir + "/custom"})
            if custom_dir
            else {}
        )
        tokenizer = word_tokenizers.StanzaTokenizer("en" if worker_id == 0 else "fr", **kwargs)
        start.wait(timeout=10)
        first = tokenizer.tokenizer
        assert tokenizer.tokenizer is first


@pytest.mark.parametrize("custom_dir", [False, True])
def test_stanza_initialization_is_process_locked(tmp_path: Path, custom_dir: bool) -> None:
    context = multiprocessing.get_context("spawn")
    start = context.Barrier(2)
    active = context.Value("i", 0)
    maximum = context.Value("i", 0)
    calls = context.Value("i", 0)
    workers = [
        context.Process(
            target=initialize_stanza, args=(str(tmp_path), start, active, maximum, calls, worker_id, custom_dir)
        )
        for worker_id in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=15)
            assert worker.exitcode == 0
        assert calls.value == 2  # Each worker still needs its own Pipeline instance.
        assert maximum.value == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


def test_stanza_initialization_retries_after_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []
    result = object()

    def pipeline(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        if len(calls) == 1:
            raise RuntimeError("download interrupted")
        return result

    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_ASSETS_CACHE", str(tmp_path / "assets"))
    install_stanza_stub(monkeypatch, pipeline, tmp_path / "models")
    tokenizer = word_tokenizers.StanzaTokenizer("en", use_gpu=False)
    with pytest.raises(RuntimeError, match="download interrupted"):
        _ = tokenizer.tokenizer
    assert tokenizer.tokenizer is result
    assert tokenizer.tokenizer is result
    assert len(calls) == 2
    assert calls[-1][1]["use_gpu"] is False
