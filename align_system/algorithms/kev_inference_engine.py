import math
from pathlib import Path
import re

import torch
from huggingface_hub import constants, snapshot_download
from transformers import AutoModel, AutoTokenizer

from align_system.algorithms.abstracts import DecisionInferenceEngine


class KevDecisionInferenceEngine(DecisionInferenceEngine):
    """Native single-question inference for Kev decision checkpoints.

    Checkpoint encoding and pointer readout follow the reference implementation:
    https://github.com/jaredpalmer/kev/blob/225fdb28942f4dd049400a4be973060a39a867e9/kev/model.py
    """

    def __init__(self, model_name, revision, device="auto", dtype="float32",
                 max_tokens=8192):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        precisions = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                      "float16": torch.float16}
        if dtype not in precisions:
            raise ValueError(f"Unsupported Kev dtype: {dtype}")
        if not 1 <= max_tokens <= 8192:
            raise ValueError("Kev max_tokens must be between 1 and 8192")
        self.max_tokens = max_tokens

        checkpoint = Path(model_name)
        if not checkpoint.is_dir():
            checkpoint = Path(snapshot_download(
                model_name, revision=revision, local_files_only=constants.HF_HUB_OFFLINE,
                allow_patterns=["adapter_config.json", "adapter_model.safetensors", "head.pt",
                                "*token*.json", "merges.txt", "vocab.json"]))
        meta = torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True)
        if meta.get("option_isolation"):
            raise ValueError("Kev inference requires a checkpoint with causal option attention")

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        # Kev reuses existing vocabulary entries for its state, question, option
        # boundaries and decision position. No prompt text may introduce these.
        vocab = self.tokenizer.get_vocab()
        self.boundaries = [vocab[token] for token in (
            "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")]

        if meta["base"] == "Qwen/Qwen3.8-27B" and meta.get("weights") == "full":
            try:
                from transformers import Qwen3_5TextModel
            except ImportError as exc:
                raise ImportError(
                    "Kev-27B requires Qwen3_5TextModel. Run with "
                    "'uv run --with transformers==5.10.2 run_align_system ...'.") from exc
            # Kev publishes the fine-tuned text backbone in its own sharded checkpoint.
            backbone = Qwen3_5TextModel.from_pretrained(
                model_name, revision=revision, dtype=precisions[dtype],
                device_map={"": self.device}, attn_implementation="sdpa")
        elif meta["base"] in ("Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base"):
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError("Install Kev adapter support with 'uv sync --group decision-model'") from exc
            backbone = AutoModel.from_pretrained(meta["base"], revision=meta["base_revision"],
                                                 dtype=torch.float32, attn_implementation="sdpa")
            # Match the reference evaluation: merge LoRA in FP32 before casting.
            backbone = PeftModel.from_pretrained(backbone, str(checkpoint)).merge_and_unload()
            backbone = backbone.to(dtype=precisions[dtype], device=self.device)
        else:
            raise ValueError(f"Unsupported Kev checkpoint for {meta['base']} "
                             f"(weights={meta.get('weights', 'adapter')})")
        self.backbone = backbone.eval()
        head_dim = meta["head_dim"]
        self.head = torch.nn.ModuleDict({
            key: torch.nn.Linear(backbone.config.hidden_size, head_dim) for key in ("q", "k")})
        self.head.load_state_dict(meta["head"])
        self.head.to(self.device).eval()
        self.scale = 1 / math.sqrt(head_dim)
        self.temperature = meta.get("temperature", 1.0)

    def _tokens(self, text):
        escaped = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", text)
        return self.tokenizer.encode(escaped, add_special_tokens=False)

    @torch.inference_mode()
    def option_probabilities(self, state, question, options):
        if not options:
            raise ValueError("A decision question requires at least one option")
        state_id, question_id, option_start, option_end, decide_id = self.boundaries
        ids = [state_id, *self._tokens(state), question_id, *self._tokens(question)]
        ends = []
        for option in options:
            ids.extend([option_start, *self._tokens(option), option_end])
            ends.append(len(ids) - 1)
        ids.append(decide_id)
        if len(ids) > self.max_tokens:
            raise ValueError(f"Decision question needs {len(ids)} tokens (limit {self.max_tokens})")

        # With one question the trained branch mask reduces to ordinary causal attention.
        hidden = self.backbone(input_ids=torch.tensor([ids], device=self.device),
                               use_cache=False).last_hidden_state[0]
        query = self.head["q"](hidden[-1].float())
        keys = self.head["k"](hidden[ends].float())
        probs = torch.softmax((keys @ query) * self.scale / self.temperature, dim=0)
        if not torch.isfinite(probs).all():
            raise ValueError("Kev returned non-finite option probabilities")
        return probs.tolist()
