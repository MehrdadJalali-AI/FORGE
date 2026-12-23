"""LLM access through any OpenAI-compatible endpoint (vLLM is started by scripts/serve_and_run.sh).

Every call is cached on disk with its model id, so an interrupted run resumes. The ``mock`` backend
exists only to test plumbing; results made with it are tagged and refused by the paper export.
"""
from __future__ import annotations
import hashlib, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class LLM:
    def __init__(self, model, base_url=None, cache="results/llm_cache", workers=48, max_tokens=700, timeout=300):
        self.model, self.workers, self.max_tokens, self.timeout = model, workers, max_tokens, timeout
        self.base_url = (base_url or os.environ.get("FORGE_LLM_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.mock = model.startswith("mock"); self.lock = threading.Lock()
        self.path = Path(cache) / (model.replace("/", "__") + ".jsonl"); self.path.parent.mkdir(parents=True, exist_ok=True); self.mem = {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                try: r = json.loads(line); self.mem[r["k"]] = r["v"]
                except (json.JSONDecodeError, KeyError): continue      # truncated last line after an interruption

    def _one(self, prompt, temperature, seed, schema, max_tokens):
        import requests
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "seed": seed,
                "max_tokens": max_tokens or self.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        if temperature > 0: body["top_p"] = .95
        if schema: body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        key = os.environ.get("FORGE_LLM_KEY"); head = {"Authorization": f"Bearer {key}"} if key else {}
        err = None
        for k in range(5):
            try:
                r = requests.post(self.base_url + "/chat/completions", json=body, headers=head, timeout=self.timeout)
                if r.status_code == 200:
                    t = r.json()["choices"][0]["message"]["content"] or ""
                    return t.split("</think>")[-1].strip()
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 404, 422): break
            except requests.RequestException as e: err = repr(e)
            time.sleep(2 ** k)
        raise RuntimeError(f"LLM call failed for {self.model}: {err}")

    def generate(self, prompts, temperature=0.0, seeds=None, schema=None, max_tokens=None, mock_fn=None):
        seeds = seeds or [0] * len(prompts); out = [None] * len(prompts); todo = []
        for i, (p, s) in enumerate(zip(prompts, seeds)):
            k = hashlib.sha1(json.dumps([self.model, p, temperature, s, schema, max_tokens]).encode()).hexdigest()
            if k in self.mem: out[i] = self.mem[k]
            else: todo.append((i, k, p, s))
        def work(job):
            i, k, p, s = job
            v = mock_fn(p, s) if self.mock else self._one(p, temperature, s, schema, max_tokens)
            with self.lock:
                self.mem[k] = v; self.fh.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n"); self.fh.flush()
            out[i] = v
        if todo:
            with open(self.path, "a", encoding="utf-8") as self.fh, ThreadPoolExecutor(self.workers) as ex: list(ex.map(work, todo))
        return out


def loads(text):
    """First JSON object in a completion, or None."""
    a = text.find("{")
    if a < 0: return None
    try: return json.JSONDecoder().raw_decode(text[a:])[0]
    except json.JSONDecodeError: return None
