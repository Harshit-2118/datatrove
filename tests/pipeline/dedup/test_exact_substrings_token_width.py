import copy
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from datatrove.data import Document
from datatrove.pipeline.dedup import exact_substrings as es
from datatrove.utils.typeshelper import ExtensionHelperES as EH


@pytest.fixture
def local_tokenizer(tmp_path: Path, request: pytest.FixtureRequest) -> str:
    size = request.param
    vocab = {f"token{i}": i for i in range(size)}
    for old, new in [("token0", "[UNK]"), (f"token{size - 2}", "drop"), (f"token{size - 1}", "keep")]:
        vocab[new] = vocab.pop(old)
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return str(path)


@pytest.mark.parametrize("local_tokenizer", [16, 65536, 65537], indirect=True)
@pytest.mark.parametrize("ranks", [1, 2])
def test_exact_substrings_token_width(
    local_tokenizer: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranks: int
) -> None:
    # Word counting is unrelated to token-ID storage; avoid downloading a language model.
    monkeypatch.setattr(es, "load_word_tokenizer", lambda _: SimpleNamespace(word_tokenize=str.split))
    documents = [Document(text="drop keep", id="0", metadata={"source": "local"})]
    stage1 = es.ESDatasetToSequence(str(tmp_path), tokenizer_name_or_path=local_tokenizer)
    stage2 = es.ESMergeSequences(str(tmp_path), tasks_stage_1=ranks)
    stage3 = es.ESRangeRemover(str(tmp_path), tokenizer_name_or_path=local_tokenizer, min_doc_words=0)
    expected_ids = stage1.tokenizer.encode(documents[0].text).ids
    width = stage1.token_size

    for rank in range(ranks):
        stage1.run(iter(copy.deepcopy(documents)), rank=rank, world_size=ranks)
    stage2.run()
    raw = (tmp_path / ("00000" + EH.stage_1_sequence)).read_bytes()
    assert raw[: es.SEPARATOR_BYTES] == b"\xff\xff" + struct.pack("<I", 0) + b"\xff\xff" + struct.pack("<I", 0)
    dtype = np.uint32 if width == 4 else np.uint16
    assert raw[es.SEPARATOR_BYTES :] == np.array(expected_ids, dtype=dtype).tobytes()
    assert len(raw) == es.SEPARATOR_BYTES + len(expected_ids) * width
    assert (tmp_path / ("00000" + EH.stage_1_sequence_size)).read_bytes() == struct.pack("Q", len(raw))
    assert (tmp_path / ("dataset" + EH.stage_2_big_sequence)).read_bytes() == b"".join(
        (tmp_path / (f"{rank:05d}" + EH.stage_1_sequence)).read_bytes() for rank in range(ranks)
    )

    # The external suffix-array tool supplies byte ranges. Remove exactly the first token.
    (tmp_path / ("duplicates" + EH.stage_3_bytes_ranges)).write_text(
        "out\n"
        + "".join(
            f"{rank * len(raw) + es.SEPARATOR_BYTES} {rank * len(raw) + es.SEPARATOR_BYTES + width}\n"
            for rank in range(ranks)
        )
    )
    for rank in range(ranks):
        output = list(stage3.run(iter(copy.deepcopy(documents)), rank=rank, world_size=ranks))
        assert len(output) == 1
        assert output[0].text == " keep"
        assert output[0].id == "0"
        assert output[0].metadata == {"source": "local"}


@pytest.mark.parametrize("local_tokenizer", [65537], indirect=True)
def test_exact_substrings_aligns_to_whole_tokens(
    local_tokenizer: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(es, "load_word_tokenizer", lambda _: SimpleNamespace(word_tokenize=str.split))
    remover = es.ESRangeRemover(str(tmp_path), tokenizer_name_or_path=local_tokenizer, min_doc_words=0)
    assert remover.token_size == 4
    assert remover.normalize_range(13, 23, 24) == (16, 20)
    assert remover.normalize_range(13, 19, 24) == (16, 16)
