import sys
from unittest.mock import Mock

import pytest

import main
from app.models import Document
from app.preflight import PreflightError


class FakePipeline:
    def __init__(self, session):
        self.session = session
        self.processed = []

    def process(self, path):
        self.processed.append(path)
        return "document-id"


class FakeSession:
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False


def test_run_index_reports_missing_file(capsys):
    assert main.run_index("does-not-exist.pdf") == 1

    assert "not a readable file" in capsys.readouterr().out


def test_run_index_stops_when_preflight_fails(tmp_path, monkeypatch, capsys):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    def failing_preflight(config):
        raise PreflightError("Ollama model 'x' is not installed")

    monkeypatch.setattr(main, "validate_runtime", failing_preflight)

    assert main.run_index(str(pdf_path)) == 1
    assert "not installed" in capsys.readouterr().out


def test_run_index_processes_pdf_and_closes_session(tmp_path, monkeypatch, capsys):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    session = FakeSession()
    pipelines = []

    def build_pipeline(session_arg):
        pipeline = FakePipeline(session_arg)
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setattr(main, "validate_runtime", lambda config: None)
    monkeypatch.setattr(main, "SessionLocal", lambda: session)
    monkeypatch.setattr(main, "create_document_pipeline", build_pipeline)

    assert main.run_index(str(pdf_path)) == 0

    assert pipelines[0].processed == [str(pdf_path)]
    assert session.closed is True
    assert "document-id" in capsys.readouterr().out


def test_run_index_reports_pipeline_failure(tmp_path, monkeypatch, capsys):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    class BrokenPipeline:
        def __init__(self, session):
            pass

        def process(self, path):
            raise RuntimeError("Qdrant refused the upsert")

    monkeypatch.setattr(main, "validate_runtime", lambda config: None)
    monkeypatch.setattr(main, "SessionLocal", lambda: FakeSession())
    monkeypatch.setattr(main, "create_document_pipeline", BrokenPipeline)

    assert main.run_index(str(pdf_path)) == 1
    assert "Indexing failed" in capsys.readouterr().out


def test_main_dispatches_preflight(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", "preflight"])
    monkeypatch.setattr(main, "run_preflight", lambda: 0)

    assert main.main() == 0


def test_main_dispatches_index(tmp_path, monkeypatch):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    received = {}
    monkeypatch.setattr(sys, "argv", ["main.py", "index", str(pdf_path)])

    def fake_run_index(path):
        received["path"] = path
        return 0

    monkeypatch.setattr(main, "run_index", fake_run_index)

    assert main.main() == 0
    assert received["path"] == str(pdf_path)


def test_main_requires_a_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])

    with pytest.raises(SystemExit):
        main.main()


def test_run_preflight_passes_when_runtime_is_valid(monkeypatch, capsys):
    monkeypatch.setattr(main, "validate_runtime", lambda config: None)

    assert main.run_preflight() == 0
    assert "Preflight passed" in capsys.readouterr().out


def test_run_preflight_fails_cleanly(monkeypatch, capsys):
    def failing(config):
        raise PreflightError("Qdrant is unavailable")

    monkeypatch.setattr(main, "validate_runtime", failing)

    assert main.run_preflight() == 1
    assert "Qdrant is unavailable" in capsys.readouterr().out


@pytest.fixture
def reindex_runtime(session, monkeypatch):
    monkeypatch.setattr(main, "validate_schema", lambda config: None)
    monkeypatch.setattr(main, "validate_qdrant", lambda config: None)
    monkeypatch.setattr(main, "SessionLocal", lambda: session)
    session.add_all(
        [
            Document(id="first", filename="first.pdf", file_hash="1"),
            Document(id="second", filename="second.pdf", file_hash="2"),
        ]
    )
    session.commit()
    reindexer = Mock()
    reindexer.reindex.return_value = 3
    monkeypatch.setattr(main, "create_document_reindexer", lambda session: reindexer)
    return reindexer


@pytest.mark.parametrize(
    ("document_id", "expected"),
    [(None, ["first", "second"]), ("second", ["second"])],
)
def test_run_reindex_processes_selected_documents(
    reindex_runtime, capsys, document_id, expected
):
    processed = []
    reindex_runtime.reindex.side_effect = lambda document: (
        processed.append(document.id) or 3
    )

    assert main.run_reindex(document_id) == 0
    assert processed == expected
    assert "3 vectors" in capsys.readouterr().out


def test_run_reindex_reports_unknown_document(reindex_runtime, capsys):
    assert main.run_reindex("missing") == 1
    assert "was not found" in capsys.readouterr().out
    reindex_runtime.reindex.assert_not_called()


def test_run_reindex_stops_at_failed_document(reindex_runtime, capsys):
    reindex_runtime.reindex.side_effect = RuntimeError("Qdrant is unavailable")

    assert main.run_reindex() == 1
    assert "first.pdf (first): Qdrant is unavailable" in capsys.readouterr().out
    reindex_runtime.reindex.assert_called_once()


def test_run_reindex_stops_when_preflight_fails(monkeypatch, capsys):
    monkeypatch.setattr(
        main, "validate_schema", Mock(side_effect=PreflightError("schema is old"))
    )

    assert main.run_reindex() == 1
    assert "schema is old" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [([], None), (["--document-id", "document-1"], "document-1")],
)
def test_main_dispatches_reindex(monkeypatch, arguments, expected):
    run_reindex = Mock(return_value=0)
    monkeypatch.setattr(sys, "argv", ["main.py", "reindex", *arguments])
    monkeypatch.setattr(main, "run_reindex", run_reindex)

    assert main.main() == 0
    run_reindex.assert_called_once_with(expected)
