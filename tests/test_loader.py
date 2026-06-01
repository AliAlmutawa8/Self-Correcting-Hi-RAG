from src.ingestion import loader


class _FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _FakeReader:
    def __init__(self, path):
        # emulate two pages; one with text, one empty
        self.pages = [_FakePage("Hello PDF page 1"), _FakePage("")]


def test_load_documents_with_fake_pdf(tmp_path, monkeypatch):
    # create an empty .pdf file so load_documents finds it
    p = tmp_path / "sample.pdf"
    p.write_bytes(b"")  # content not used because we monkeypatch PdfReader

    # monkeypatch PdfReader in the loader module
    monkeypatch.setattr(loader, "PdfReader", _FakeReader)

    docs = loader.load_documents(data_dir=str(tmp_path))
    assert isinstance(docs, list)
    assert any(d["text"].startswith("Hello PDF") for d in docs)