import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import triage.__main__ as cli
from triage.__main__ import ROOT, run_one
from triage.retrieval import Retriever
from triage.tools import load_records
from tests.api_stub import api_client, final_message, function_call


def test_help_works_without_credentials_and_missing_key_is_clear():
    environment = {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
    environment["PYTHON_DOTENV_DISABLED"] = "1"
    help_run = subprocess.run([sys.executable, "-m", "triage", "--help"], cwd=ROOT,
                              env=environment, capture_output=True, text=True, encoding="utf-8")
    assert help_run.returncode == 0
    assert "index-kb" in help_run.stdout
    missing_key = subprocess.run([sys.executable, "-m", "triage", "demo"], cwd=ROOT,
                                env=environment, capture_output=True, text=True, encoding="utf-8")
    assert missing_key.returncode == 2
    assert "Set OPENAI_API_KEY" in missing_key.stderr
    assert missing_key.stdout == ""


@pytest.mark.parametrize("environment_override", [False, True])
def test_cli_loads_repo_dotenv_without_overriding_environment(tmp_path, monkeypatch, capsys,
                                                            environment_override):
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=dotenv-test-key\nOPENAI_MODEL=dotenv-model\n"
        "OPENAI_EMBEDDING_MODEL=dotenv-embedding\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/kb.json").write_text(json.dumps([
        {"id": "test", "title": "Test KB", "content": "Test document"}
    ]), encoding="utf-8")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL",
                 "PYTHON_DOTENV_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    if environment_override:
        monkeypatch.setenv("OPENAI_API_KEY", "environment-test-key")
        monkeypatch.setenv("OPENAI_MODEL", "environment-model")
        monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "environment-embedding")
    requests = []
    client = api_client([], requests, embedding_batches=[[[1.0, 0.0]]])
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(sys, "argv", ["triage", "index-kb"])
    monkeypatch.chdir(tmp_path.parent)

    assert cli.main() == 0
    source = "environment" if environment_override else "dotenv"
    assert os.environ["OPENAI_API_KEY"] == f"{source}-test-key"
    assert os.environ["OPENAI_MODEL"] == f"{source}-model"
    output = capsys.readouterr()
    assert json.loads(output.out)["model"] == f"{source}-embedding"
    assert requests[0]["model"] == f"{source}-embedding"
    assert "test-key" not in output.out + output.err
    assert (tmp_path / ".cache/kb.json").exists()


def test_run_one_saves_result_and_trace_through_real_retrieval(tmp_path, draft_data):
    documents = json.loads((ROOT / "data/kb.json").read_text(encoding="utf-8"))
    basis = [[1.0 if column == row else 0.0 for column in range(len(documents))]
             for row in range(len(documents))]
    draft_data["evidence_ids"] += ["account:C101", "kb:credit-missing"]
    requests = []
    client = api_client([
        [function_call("get_account", {"customer_id": "C101"}, "history")],
        [function_call("search_kb", {"query": "missing credit"}, "kb")],
        [final_message(draft_data)],
    ], requests, embedding_batches=[basis, [basis[0]]])
    retriever = Retriever(client, documents, tmp_path / "cache.json")
    output = tmp_path / "output"
    result = run_one(ROOT / "data/tickets/T001.json", output, client, retriever,
                     load_records(ROOT / "data"), "gpt-4.1-mini-2025-04-14")
    assert result.run_status == "ok"
    saved = json.loads((output / "result.json").read_text(encoding="utf-8"))
    trace = json.loads((output / "trace.json").read_text(encoding="utf-8"))
    assert saved["decision"]["destination"] == "billing"
    assert trace["tool_calls"][1]["result"]["data"][0]["id"] == "credit-missing"
    assert all("required_issue_types" not in json.dumps(request) for request in requests)


def test_invalid_input_is_saved_as_an_error_not_a_prediction(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"messages":[]}', encoding="utf-8")
    result = run_one(path, tmp_path / "output", None, None, {}, "unused")
    assert result.run_status == "error"
    assert result.decision is None
    assert (tmp_path / "output/result.json").exists()
