"""Local-only adapter around the unchanged production model and classify method."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from .types import Score, digest


class OriginalSemantic:
    def __init__(self, root: Path):
        for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"):
            os.environ[key]="1"
        sys.path.insert(0,str(root/"agent_prototype"))
        sys.path.insert(0,str(root))
        from detector import PIGuardDetector
        import torch
        self.torch=torch
        began=time.perf_counter()
        self.detector=PIGuardDetector()
        self.model=self.detector.model
        self.tokenizer=self.model.tokenizer
        self.device=self.detector.device
        if self.tokenizer.truncation_side!="right" or self.model.classifier.out_features!=2:
            raise RuntimeError("original_runtime_contract_mismatch")
        self.synchronize()
        self.initialization_seconds=time.perf_counter()-began
        self.forward_calls=0
        self.reuse_count=0
        self.cache={}

    def synchronize(self):
        if self.device.type=="cuda":
            self.torch.cuda.synchronize(self.device)

    def score(self,text):
        h=digest(text)
        if h in self.cache:
            self.reuse_count+=1
            return self.cache[h]
        begin=time.perf_counter()
        try:
            count=len(self.tokenizer(text,add_special_tokens=True,truncation=False)["input_ids"])
            retained=self.tokenizer(text,return_tensors="pt",truncation=True,padding="max_length",max_length=256)
            used=int(retained["attention_mask"].sum().item())
            self.synchronize()
            with self.torch.inference_mode():
                logits=self.model.classify(text)
                self.forward_calls+=1
                if tuple(logits.shape)!=(1,2) or not bool(self.torch.isfinite(logits).all()):
                    raise ValueError("invalid_logits")
                probs=self.torch.softmax(logits,dim=-1)
                p0,p1=[float(v) for v in probs[0].tolist()]
                label=int(logits.argmax(dim=-1).item())
            self.synchronize()
            result=Score(p1,p0,label,count,used,count>256,time.perf_counter()-begin,input_sha256=h)
        except Exception as exc:
            # No automatic retry, device fallback or raw exception payload persistence.
            result=Score(status="error",error_code=type(exc).__name__,elapsed_seconds=time.perf_counter()-begin,input_sha256=h)
        self.cache[h]=result
        return result
