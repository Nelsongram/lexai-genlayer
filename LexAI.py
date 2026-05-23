# v0.2.16
# {
#   "Seq": [
#     { "Depends": "py-lib-genlayer-embeddings:09h0i209wrzh4xzq86f79c60x0ifs7xcjwl53ysrnw06i54ddxyi" },
#     { "Depends": "py-genlayer:1jb45aa8ynh2a9c9xn3b7qqh8sm5q93hwfp7jqmwsfhh8jpz09h6" }
#   ]
# }

import numpy as np
from genlayer import *
import genlayer_embeddings as gle

from dataclasses import dataclass
import typing
import json


@allow_storage
@dataclass
class StoreValue:
    log_id: u256
    text: str


class LexAI(gl.Contract):
    vector_store: gle.VecDB[np.float32, typing.Literal[384], StoreValue]
    last_question: str
    last_answer: str
    last_severity: str
    last_rights: str
    last_steps: str

    def __init__(self):
        self.last_question = ""
        self.last_answer = "No question asked yet."
        self.last_severity = ""
        self.last_rights = ""
        self.last_steps = ""

    def get_embedding_generator(self):
        return gle.SentenceTransformer("all-MiniLM-L6-v2")

    def get_embedding(
        self, txt: str
    ) -> np.ndarray[tuple[typing.Literal[384]], np.dtypes.Float32DType]:
        return self.get_embedding_generator()(txt)

    @gl.public.write
    def add_law(self, text: str, log_id: int) -> None:
        emb = self.get_embedding(text)
        self.vector_store.insert(emb, StoreValue(text=text, log_id=u256(log_id)))

    @gl.public.view
    def get_similar_law(self, text: str) -> dict | None:
        emb = self.get_embedding(text)
        result = list(self.vector_store.knn(emb, 1))
        if len(result) == 0:
            return None
        result = result[0]
        return {
            "similarity": str(1 - result.distance),
            "id": result.value.log_id,
            "text": result.value.text,
        }

    @gl.public.write
    def ask(self, question: str) -> None:
        self.last_question = question
        query = question.replace(" ", "+")

        url1 = f"https://law.cornell.edu/search/index?q={query}"
        url2 = f"https://en.wikisource.org/w/index.php?search={query}&ns0=1"
        url3 = f"https://www.legislation.gov.uk/search?text={query}"

        def get_answer():
            combined = ""

            try:
                r1 = gl.nondet.web.request(url1, method='GET')
                combined += r1.body.decode("utf-8")[:1500]
            except:
                pass

            try:
                r2 = gl.nondet.web.request(url2, method='GET')
                combined += r2.body.decode("utf-8")[:1000]
            except:
                pass

            try:
                r3 = gl.nondet.web.request(url3, method='GET')
                combined += r3.body.decode("utf-8")[:1000]
            except:
                pass

            result = gl.nondet.exec_prompt(
                f"""You are LexAI, a global law interpreter for everyday people.

A user asked: "{question}"

Based on this legal web content:
{combined[:3000]}

Respond in JSON with exactly these keys:
- "answer": plain English explanation in max 4 sentences, no legal jargon, specific to country if mentioned. End with "Note: This is not legal advice."
- "severity": one of exactly these three values: "🟢 Minor", "🟡 Moderate", or "🔴 Urgent" — based on how serious the legal situation is
- "rights": a list of exactly 3 short strings, each one a key right the person has in this situation
- "steps": a list of exactly 3 short strings, each one a practical action step the person should take next""",
                response_format='json'
            )

            answer   = result.get("answer", "Could not determine an answer.")
            severity = result.get("severity", "🟡 Moderate")
            rights   = json.dumps(result.get("rights", []))
            steps    = json.dumps(result.get("steps", []))

            return json.dumps({
                "answer": answer,
                "severity": severity,
                "rights": rights,
                "steps": steps
            })

        def validate(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            return isinstance(leader_result.calldata, str) and len(leader_result.calldata) > 0

        raw = gl.vm.run_nondet_unsafe(get_answer, validate)

        try:
            parsed = json.loads(raw)
            self.last_answer   = parsed.get("answer", "")
            self.last_severity = parsed.get("severity", "")
            self.last_rights   = parsed.get("rights", "[]")
            self.last_steps    = parsed.get("steps", "[]")
        except:
            self.last_answer   = raw
            self.last_severity = "🟡 Moderate"
            self.last_rights   = "[]"
            self.last_steps    = "[]"

    @gl.public.view
    def get_answer(self) -> str:
        return self.last_answer

    @gl.public.view
    def get_severity(self) -> str:
        return self.last_severity

    @gl.public.view
    def get_rights(self) -> str:
        return self.last_rights

    @gl.public.view
    def get_steps(self) -> str:
        return self.last_steps

    @gl.public.view
    def get_last_question(self) -> str:
        return self.last_question
