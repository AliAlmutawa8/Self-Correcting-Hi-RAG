from src.generation import generator


def test_generate_calls_ollama(monkeypatch):
    # fake ollama.chat to return expected structure
    def _fake_chat(model, messages):
        return {"message": {"content": "simulated answer"}}

    monkeypatch.setattr(generator, "ollama", type("M", (), {"chat": _fake_chat}))
    out = generator.generate("question?", [])
    assert out == "simulated answer"