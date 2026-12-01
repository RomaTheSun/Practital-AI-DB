import sys
from pathlib import Path

import pytest


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_leak
    return check_leak


TEST = {"id": "q25", "split": "test", "input": "один два три чотири п'ять", "expected": "тестова відповідь"}


def training_row(text, answer="правило з документа", split="corpus"):
    return {
        "src_split": split, "src_query_id": None, "src_doc_ids": ["d"],
        "messages": [
            {"role": "system", "content": "відповідай за даними"},
            {"role": "user", "content": text},
            {"role": "assistant", "content": answer},
        ],
    }


def test_cli_accepts_clean_data_and_flags_test_id(tools, tmp_path, monkeypatch, capsys):
    from import_corpus import write_jsonl

    leaks = tmp_path / "leaks.jsonl"
    clean = tmp_path / "clean.jsonl"
    queries = tmp_path / "queries.jsonl"
    write_jsonl(queries, [{**TEST, "tags": []}])
    write_jsonl(clean, [training_row("як зберігають оригінал?")])
    write_jsonl(leaks, [training_row("ОДИН, два три чотири п’ять!")])
    monkeypatch.setattr(sys, "argv", ["check_leak", "--train", str(clean), "--queries", str(queries)])
    assert tools.main() == 0
    assert "OK" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["check_leak", "--train", str(leaks), "--queries", str(queries)])
    assert tools.main() == 1
    assert "дослівний test-запит q25" in capsys.readouterr().out


def test_similarity_threshold_and_structured_answer(tools):
    assert tools.find_leaks([training_row("один два три")], [TEST]) == []
    close = training_row('{"query":"три один два чотири"}')
    assert "Jaccard 0.800" in tools.find_leaks([close], [TEST])[0]
    outside_split = training_row("запит про архів", '{"answer":"тестова відповідь"}', "test")
    issues = tools.find_leaks([outside_split], [TEST])
    assert any("походження" in error for error in issues)
    assert any("канонічна відповідь test q25" in error for error in issues)


def test_training_pairs_from_generated_corpus_pass_check(tools, tmp_path):
    from gen_lab3_corpus import generate
    from gen_lab3_train import prepare

    package = tmp_path / "lab3"
    generate(package)
    assert prepare(package, tmp_path / "train.jsonl") == (28, 8)


def test_trainer_masks_the_instruction_prefix(tools):
    from train_lora import encode_example

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(3 if kwargs["add_generation_prompt"] else 5))

    assert encode_example(Tokenizer(), [1, 2]) == ([0, 1, 2, 3, 4], [-100, -100, -100, 3, 4])


def test_optional_lora_configuration():
    peft = pytest.importorskip("peft", reason="група tune не встановлена")
    cfg = peft.LoraConfig(r=8, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none")
    assert cfg.r == cfg.lora_alpha == 8
    assert cfg.target_modules == {"q_proj", "v_proj"}
