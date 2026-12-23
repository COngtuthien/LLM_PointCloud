"""SYNTHETIC mock of the OpenAI SDK surface used by the teacher (tests only; never research data)."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace as NS


def mock_body(obj=None, status="completed", refusal=None, usage=(500, 80, 40), incomplete=None, raw_text=None):
    content = []
    if refusal:
        content.append({"type": "refusal", "refusal": refusal})
    elif raw_text is not None:
        content.append({"type": "output_text", "text": raw_text})
    elif obj is not None:
        content.append({"type": "output_text", "text": json.dumps(obj)})
    return {"id": "resp_mock", "model": "gpt-6.1-terra", "status": status,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "output": [{"type": "message", "content": content}],
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1],
                      "output_tokens_details": {"reasoning_tokens": usage[2]}, "input_tokens_details": {"cached_tokens": 0}}}


KEEP = {"decision": "KEEP", "candidate_index": 0, "switch_score": 0.2, "evidence_codes": ["LOCAL_GEOMETRY"],
        "evidence_sufficient": True}
SWITCH = {"decision": "SWITCH", "candidate_index": 1, "switch_score": 0.8, "evidence_codes": ["NEIGHBOR_SUPPORT"],
          "evidence_sufficient": True}
ABSTAIN = {"decision": "ABSTAIN", "candidate_index": None, "switch_score": None,
           "evidence_codes": ["INSUFFICIENT_GEOMETRY"], "evidence_sufficient": False}


class MockClient:
    def __init__(self, decide=lambda cid: SWITCH, shuffle=True, duplicate=None, seed=0):
        self.decide, self.shuffle, self.duplicate = decide, shuffle, duplicate
        self.rng = random.Random(seed)
        self._files, self._batches, self.created = {}, {}, 0
        self.files = NS(create=self._fcreate, content=self._fcontent, delete=lambda fid: self._files.pop(fid, None))
        self.batches = NS(create=self._bcreate, retrieve=lambda bid: self._batches[bid], list=self._blist)
        self.responses = NS(create=self._rcreate)
        self.sync_calls = 0

    def _rcreate(self, **body):
        self.sync_calls += 1
        assert body["store"] is False
        b = mock_body(self.decide(body["input"][0]["content"][0]["text"]))
        return NS(model_dump=lambda: b)

    def _fcreate(self, file, purpose):
        fid = f"file_{len(self._files)}"
        self._files[fid] = file.read()
        return NS(id=fid)

    def _fcontent(self, fid):
        return NS(read=lambda: self._files[fid])

    def _bcreate(self, input_file_id, endpoint, completion_window, metadata, output_expires_after):
        self.created += 1
        lines = [json.loads(x) for x in self._files[input_file_id].decode().splitlines() if x.strip()]
        out = []
        for ln in lines:
            body = mock_body(self.decide(ln["custom_id"]))
            out.append({"custom_id": ln["custom_id"], "response": {"status_code": 200, "request_id": "req", "body": body}})
        if self.duplicate:
            out.append(dict(out[0]))
        if self.shuffle:
            self.rng.shuffle(out)
        ofid = f"file_{len(self._files)}"
        self._files[ofid] = ("\n".join(json.dumps(o) for o in out) + "\n").encode()
        bid = f"batch_{self.created}"
        self._batches[bid] = NS(id=bid, status="completed", output_file_id=ofid, error_file_id=None,
                                request_counts=None, metadata=metadata)
        return self._batches[bid]

    def _blist(self, limit=100, after=None):
        return NS(data=list(self._batches.values()), has_more=False)
