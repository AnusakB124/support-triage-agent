"""Script the HTTP boundary while using the real OpenAI SDK and application code."""

import json

import httpx2
from openai import OpenAI


def function_call(name, arguments, call_id="call_1"):
    return {
        "id": f"fc_{call_id}", "type": "function_call", "status": "completed",
        "call_id": call_id, "name": name, "arguments": json.dumps(arguments),
    }


def final_message(draft):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": json.dumps(draft), "annotations": []}],
    }


def api_client(outputs, requests, embedding_batches=(), response_status="completed"):
    remaining = iter(outputs)
    embeddings = iter(embedding_batches)

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if request.url.path.endswith("/embeddings"):
            return embedding_response(body["model"], next(embeddings))
        output = next(remaining)
        return httpx2.Response(200, json={
            "id": f"resp_{len(requests)}", "object": "response", "created_at": 1791342000,
            "model": "gpt-4.1-mini-2025-04-14", "status": response_status, "error": None,
            "incomplete_details": None, "instructions": None, "metadata": {},
            "output": output, "parallel_tool_calls": False, "tool_choice": "auto",
            "tools": [], "temperature": 1.0, "top_p": 1.0, "max_output_tokens": 2000,
            "truncation": "disabled", "store": False, "user": None,
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        })

    return OpenAI(api_key="offline-test", max_retries=0,
                  http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))


def embedding_client(vector_batches, requests):
    remaining = iter(vector_batches)

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        vectors = next(remaining)
        return embedding_response(body["model"], vectors)

    return OpenAI(api_key="offline-test", max_retries=0,
                  http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))


def embedding_response(model, vectors):
    return httpx2.Response(200, json={
        "object": "list", "model": model,
        "data": [{"object": "embedding", "index": index, "embedding": vector}
                 for index, vector in enumerate(vectors)],
        "usage": {"prompt_tokens": 20, "total_tokens": 20},
    })
