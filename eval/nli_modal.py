"""Runs the NLI judge on a Modal GPU instead of the local CPU: minutes instead of hours.

Same model, inputs and truncation as common.NLIJudge; only the hardware differs. The app is
ephemeral: it starts when score_summaries.py needs it and stops when scoring ends.
"""

from typing import List  # no `from __future__ import annotations`: Modal reads the parameter type

import modal

CHUNK_PAIRS = 4000  # pairs per remote call; calls run in parallel containers

app = modal.App("kawe-eval-nli")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "transformers==4.46.3", "sentencepiece==0.2.0", "protobuf==5.28.3")
    .add_local_python_source("nli_modal")
)


@app.cls(image=image, gpu="T4", timeout=1800)
class GPUJudge:
    model_name: str = modal.parameter()

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to("cuda").eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_idx, self.contra_idx = labels["entailment"], labels["contradiction"]

    @modal.method()
    def score(self, pairs: List[List[str]], batch_size: int = 32) -> List[List[float]]:
        out = []
        for k in range(0, len(pairs), batch_size):
            batch = pairs[k : k + batch_size]
            inputs = self.tokenizer(
                [p for p, _ in batch], [h for _, h in batch],
                truncation="only_first", max_length=512, padding=True, return_tensors="pt",
            ).to("cuda")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**inputs).logits, dim=-1)
            out += [[float(r[self.entail_idx]), float(r[self.contra_idx])] for r in probs]
        return out


class ModalNLIJudge:
    """Drop-in for common.NLIJudge: score([(premise, hypothesis)]) -> [(p_entail, p_contradict)]."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def score(self, pairs: List[tuple], batch_size: int = 32) -> List[tuple]:
        chunks = [[list(p) for p in pairs[k : k + CHUNK_PAIRS]] for k in range(0, len(pairs), CHUNK_PAIRS)]
        results: List[tuple] = []
        with modal.enable_output(), app.run():
            judge = GPUJudge(model_name=self.model_name)
            for part in judge.score.map(chunks, kwargs={"batch_size": batch_size}):
                results += [tuple(r) for r in part]
                print(f"  NLI on GPU: {len(results)}/{len(pairs)} pairs", flush=True)
        return results
