"""Optional structured decoding for local models, independent of benchmark labels."""

from local_model import (
    _PARSE_RETRY_MARKER,
    OllamaClient,
    _candidate_retry_schema,
    _extraction_batch,
)


class ConstrainedOllama(OllamaClient):
    """Restrict only JSON shape and evidence IDs, never supply facts or decisions."""

    def _generate(self, payload, tier, depth):
        prompt = payload["messages"][-1]["content"].partition(_PARSE_RETRY_MARKER)[0]
        batch = _extraction_batch(prompt)
        if batch and batch[0] == "candidates" and batch[2]:
            schema = _candidate_retry_schema()
            fields = schema["properties"]["candidates"]["items"]["properties"]
            ref = {"type": "string", "enum": [e["event_id"] for e in batch[2]]}
            fields["source_refs"] = {"type": "array", "items": ref, "minItems": 1}
            fields["quote_event_id"] = ref
            payload = {**payload, "format": schema}
        return super()._generate(payload, tier, depth)
