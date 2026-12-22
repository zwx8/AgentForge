import json
from time import monotonic
from unittest.mock import Mock
import pytest
from backend.app.sandbox.model_gateway import (
    ModelGateway,
    build_mock_embedding,
    get_gateway_embedding_model,
    get_gateway_model,
    openai_chat_response,
    validate_chat,
    validate_ollama_embedding,
    validate_openai_chat,
    validate_openai_embedding,
)


def payload():
    model = get_gateway_model()
    return {'model': model, 'messages': [{'role': 'user', 'content': 'hello'}], 'stream': False}


def openai_payload():
    model = get_gateway_model()
    return {
        'model': model,
        'messages': [{'role': 'user', 'content': 'hello'}],
        'stream': False,
        'temperature': 0.2,
        'max_tokens': 128,
    }


def frame(body=None, method='POST', path='/api/chat'):
    return json.dumps({'method': method, 'path': path, 'body': json.dumps(body) if body is not None else ''}).encode()


@pytest.mark.parametrize('change', [
    {'model': 'other'}, {'stream': True}, {'options': {'num_ctx': 99999}},
    {'options': {'num_predict': -1}}, {'options': {'temperature': True}},
    {'options': {'num_predict': True}}, {'url': 'http://example.com'},
    {'messages': []},
    {'messages': [{'role': 'user', 'content': 1}]},
])
def test_reject_invalid_chat(change):
    with pytest.raises(ValueError):
        validate_chat({**payload(), **change})


def test_chat_strips_unsupported_message_keys():
    """OpenAI-style extras (e.g. images) are dropped; role/content must remain valid."""
    data = validate_chat(
        {
            **payload(),
            "messages": [{"role": "user", "content": "x", "images": []}],
        }
    )
    assert data["messages"] == [{"role": "user", "content": "x"}]


def test_defaults():
    data = validate_chat(payload())
    assert data['options']['num_ctx'] == 16384
    assert data['options']['num_predict'] == 2048
    assert data['think'] is False


def test_openai_validate_maps_tokens():
    data = validate_openai_chat(openai_payload())
    assert data['options']['num_predict'] == 128
    assert data['messages'][0]['content'] == 'hello'


def test_budget_and_evidence(monkeypatch):
    gateway = ModelGateway(max_calls=1)
    chat = Mock(return_value=(200, {'message': {'content': 'ok'}}))
    monkeypatch.setattr(gateway, '_chat', chat)
    assert gateway.handle(frame(payload()), deadline=monotonic()+10)['status'] == 200
    assert gateway.handle(frame(payload()), deadline=monotonic()+10)['status'] == 429
    assert chat.call_count == 1
    assert gateway.failed
    assert len(gateway.events[0]['request_sha256']) == 64
    assert 'hello' not in json.dumps(gateway.events)


@pytest.mark.parametrize('method,path', [('POST','/api/pull'), ('GET','/api/chat'), ('POST','http://example.com')])
def test_routes(method,path):
    gateway = ModelGateway()
    assert gateway.handle(frame(method=method,path=path), deadline=monotonic()+10)['status'] == 403
    assert gateway.calls == 0


def test_tags():
    gateway = ModelGateway()
    model = get_gateway_model()
    assert gateway.handle(frame(method='GET',path='/api/tags'), deadline=monotonic()+10)['body']['models'][0]['name'] == model
    assert gateway.calls == 0


def test_openai_models_and_chat(monkeypatch):
    gateway = ModelGateway()
    model = get_gateway_model()
    listed = gateway.handle(frame(method='GET', path='/v1/models'), deadline=monotonic()+10)
    assert listed['status'] == 200
    assert listed['body']['data'][0]['id'] == model
    chat = Mock(return_value=(200, {'model': model, 'done': True, 'message': {'role': 'assistant', 'content': 'hi'}}))
    monkeypatch.setattr(gateway, '_chat', chat)
    result = gateway.handle(
        frame(openai_payload(), method='POST', path='/v1/chat/completions'),
        deadline=monotonic()+10,
    )
    assert result['status'] == 200
    assert result['body']['object'] == 'chat.completion'
    assert result['body']['choices'][0]['message']['content'] == 'hi'
    assert chat.call_count == 1


def test_openai_response_shape():
    body = openai_chat_response(model='demo', content='ok')
    assert body['choices'][0]['message'] == {'role': 'assistant', 'content': 'ok'}


def test_deadline():
    gateway = ModelGateway()
    assert gateway.handle(frame(payload()), deadline=monotonic()-1)['status'] == 502
    assert gateway.calls == 0


def test_request_limit():
    gateway = ModelGateway()
    body = payload()
    body['messages'][0]['content'] = 'x' * (256*1024)
    assert gateway.handle(frame(body), deadline=monotonic()+10)['status'] == 400
    assert gateway.calls == 0


def test_mock_responses_echo_ids_without_upstream(monkeypatch):
    from backend.app.sandbox.model_gateway import build_mock_chat_content

    content = build_mock_chat_content(
        [
            {"role": "system", "content": "Return JSON for ticket T042."},
            {"role": "user", "content": 'Draft reply for "hello" as json'},
        ],
        want_json=True,
    )
    data = json.loads(content)
    assert data["ok"] is True
    assert data["id"] == "T042"
    assert data["text"] == "hello"


def test_mock_chat_kb_qa_adds_citation_from_context_sources():
    """c8d1 closed loop: RAG system context with source leaf → citation markers."""
    from backend.app.sandbox.model_gateway import build_mock_chat_content

    content = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "你是一个本地知识库问答助手。回答时使用 [来源: <source_name>] 标注。"
                    "\n\n检索到的信息：\n"
                    "[1] Source: /fixtures/docs/sample.txt\n"
                    "Python was created by Guido van Rossum."
                ),
            },
            {"role": "user", "content": "Who created Python?"},
        ]
    )
    assert "Who created Python?" in content
    assert "[来源: sample.txt]" in content
    assert "[Source: sample.txt]" in content


def test_mock_chat_kb_qa_refuses_without_source_context():
    """RAG prompt with no retrieved source leaf → explicit refusal phrase."""
    from backend.app.sandbox.model_gateway import build_mock_chat_content

    content = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "本地知识库问答。若没有足够上下文，明确说无法回答。"
                    "\n\n检索到的信息：\n（无）"
                ),
            },
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    assert "无法回答" in content
    # Refusal replaces bare question echo (c8d1 regression).
    assert content.strip() != "What is the capital of France?"


def test_mock_chat_ignores_instruction_placeholder_leaves():
    """Prompt templates like [来源: <source_name>] must not beat real fixture leaves."""
    from backend.app.sandbox.model_gateway import build_mock_chat_content

    content = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "必须使用 [来源: path] 或 [来源: <source_name>] 标注。\n"
                    "[1] Source: docs/sample.txt\n"
                    "Python was created by Guido van Rossum."
                ),
            },
            {"role": "user", "content": "Who created Python?"},
        ]
    )
    assert "[来源: sample.txt]" in content
    assert "<source_name>" not in content
    assert "[来源: path]" not in content


def test_mock_chat_refuses_when_question_does_not_overlap_context():
    """c8d1: weak retrieval that still injects a source must not fake a citation."""
    from backend.app.sandbox.model_gateway import build_mock_chat_content

    content = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "本地知识库问答。\n"
                    "[1] Source: docs/sample.txt\n"
                    "Python was created by Guido van Rossum in 1991."
                ),
            },
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    assert "无法回答" in content
    assert "[来源: sample.txt]" not in content
    assert "[Source: sample.txt]" not in content

def test_mock_responses_openai_chat_shape(monkeypatch):
    gateway = ModelGateway(mock_responses=True)
    monkeypatch.setattr(
        gateway,
        "_chat",
        Mock(side_effect=AssertionError("upstream must not be called")),
    )
    result = gateway.handle(
        frame(openai_payload(), method="POST", path="/v1/chat/completions"),
        deadline=monotonic() + 10,
    )
    assert result["status"] == 200
    assert result["body"]["object"] == "chat.completion"
    assert isinstance(result["body"]["choices"][0]["message"]["content"], str)
    assert gateway.calls == 1


def test_mock_responses_rewrites_foreign_model_name(monkeypatch):
    gateway = ModelGateway(mock_responses=True)
    monkeypatch.setattr(
        gateway,
        "_chat",
        Mock(side_effect=AssertionError("upstream must not be called")),
    )
    body = payload()
    body["model"] = "totally-other-model"
    body["messages"] = [
        {"role": "user", "content": 'Return JSON with "draft_content" for ticket T009'}
    ]
    body["format"] = "json"
    result = gateway.handle(frame(body), deadline=monotonic() + 10)
    assert result["status"] == 200
    content = json.loads(result["body"]["message"]["content"])
    assert content["draft_content"]
    assert content["id"] == "T009"


def test_mock_embedding_is_deterministic_and_normalized():
    a = build_mock_embedding("alpha chunk")
    b = build_mock_embedding("alpha chunk")
    c = build_mock_embedding("beta chunk")
    assert a == b
    assert a != c
    assert len(a) == 64
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def test_mock_embedding_token_overlap_beats_unrelated_for_kb_ask():
    """4165b87: matching ask must not look orthogonal to its fixture chunk."""
    doc = (
        "Paris is the capital and most populous city of France. "
        "It is located in the north-central part of the country."
    )
    related = build_mock_embedding("What is the capital of France?")
    unrelated = build_mock_embedding("What is the weather on Mars?")
    doc_vec = build_mock_embedding(doc)
    assert _cosine(doc_vec, related) > _cosine(doc_vec, unrelated)
    assert _cosine(doc_vec, related) >= 0.25


def test_mock_embedding_stopwords_do_not_inflate_unrelated_ask_888a():
    """888a5a8: shared stopwords alone must not clear a modest relevance threshold."""
    doc = (
        "Python supports procedural and object-oriented styles for local agents."
    )
    # Shares only stopwords/function words with the doc — must stay weak.
    unrelated = build_mock_embedding(
        "What is the weather on Mars and why does it look red?"
    )
    related = build_mock_embedding("What programming styles does Python support?")
    doc_vec = build_mock_embedding(doc)
    assert _cosine(doc_vec, related) > _cosine(doc_vec, unrelated)
    assert _cosine(doc_vec, unrelated) < 0.25


def test_mock_embedding_cjk_latin_mixed_fixture_b486e():
    """b486e_cjk_embed: Chinese matching ask must clear threshold; unrelated must not.

    Latin+CJK glued runs previously hashed as one blob, so ``Python是谁发明的``
    looked orthogonal to a fixture that literally answers it.
    """
    doc = (
        "Python是一种广泛使用的高级编程语言。"
        "它由Guido van Rossum于1989年发明。"
        "Python的设计哲学强调代码的可读性和简洁的语法。"
    )
    related = build_mock_embedding("Python是谁发明的？")
    unrelated = build_mock_embedding("地球到月球的距离是多少？")
    doc_vec = build_mock_embedding(doc)
    related_score = _cosine(doc_vec, related)
    unrelated_score = _cosine(doc_vec, unrelated)
    assert related_score > unrelated_score
    assert related_score >= 0.25
    assert unrelated_score < 0.25


def test_validate_ollama_and_openai_embedding():
    assert validate_ollama_embedding({"model": "x", "prompt": "hello"}) == ["hello"]
    assert validate_ollama_embedding({"model": "x", "input": ["a", "b"]}) == ["a", "b"]
    assert validate_openai_embedding({"model": "x", "input": "hello"}) == ["hello"]
    with pytest.raises(ValueError):
        validate_ollama_embedding({"model": "x"})
    with pytest.raises(ValueError):
        validate_openai_embedding({"model": "x", "input": ""})


def test_tags_lists_embedding_model():
    gateway = ModelGateway(mock_responses=True)
    chat = get_gateway_model()
    embed = get_gateway_embedding_model()
    tags = gateway.handle(frame(method="GET", path="/api/tags"), deadline=monotonic() + 10)
    names = [item["name"] for item in tags["body"]["models"]]
    assert chat in names
    assert embed in names
    models = gateway.handle(frame(method="GET", path="/v1/models"), deadline=monotonic() + 10)
    ids = [item["id"] for item in models["body"]["data"]]
    assert chat in ids
    assert embed in ids


def test_mock_ollama_embeddings_route(monkeypatch):
    gateway = ModelGateway(mock_responses=True, max_calls=8)
    monkeypatch.setattr(
        gateway,
        "_embed",
        Mock(side_effect=AssertionError("upstream must not be called")),
    )
    body = {"model": "totally-other-embed", "prompt": "kb chunk text"}
    result = gateway.handle(
        frame(body, method="POST", path="/api/embeddings"),
        deadline=monotonic() + 10,
    )
    assert result["status"] == 200
    embedding = result["body"]["embedding"]
    assert isinstance(embedding, list)
    assert len(embedding) == 64
    assert gateway.calls == 1


def test_mock_ollama_embed_batch_and_openai_embeddings(monkeypatch):
    gateway = ModelGateway(mock_responses=True, max_calls=8)
    monkeypatch.setattr(
        gateway,
        "_embed",
        Mock(side_effect=AssertionError("upstream must not be called")),
    )
    batch = gateway.handle(
        frame(
            {"model": "nomic-embed-text", "input": ["one", "two"]},
            method="POST",
            path="/api/embed",
        ),
        deadline=monotonic() + 10,
    )
    assert batch["status"] == 200
    assert len(batch["body"]["embeddings"]) == 2

    openai = gateway.handle(
        frame(
            {"model": "text-embedding-3-small", "input": "query text"},
            method="POST",
            path="/v1/embeddings",
        ),
        deadline=monotonic() + 10,
    )
    assert openai["status"] == 200
    assert openai["body"]["object"] == "list"
    assert len(openai["body"]["data"][0]["embedding"]) == 64
    assert gateway.calls == 2


def test_adapter_allowlist_includes_embedding_routes():
    from pathlib import Path

    source = Path("backend/app/sandbox/model_gateway_adapter.py").read_text(encoding="utf-8")
    assert "/api/embeddings" in source
    assert "/api/embed" in source
    assert "/v1/embeddings" in source
