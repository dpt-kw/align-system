from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer, DecisionConfig
from transformers.decision.modeling_utils import DecisionMixin
from transformers.modeling_outputs import SequenceClassifierOutput


KEV_REVISIONS = {
    "jaredpalmer/kev-4b": "c4bfa11b0dc07691884f2d97f1c4c4c05c92e416",
    "jaredpalmer/kev-8b": "c80773da7f383f93c4dbff0c0b008e0463f9145a",
    "jaredpalmer/kev-27b": "af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
}
MAX_KEV_TOKENS = 8192

# Mark each option end and the final query position for the trained head.
KEV_DECISION_TEMPLATE = """
{%- macro text(value) -%}
    {%- if value is not none -%}
        {{- (value if value is string else value | tojson) | replace("<|", "<¦") | replace("|>", "¦>") -}}
    {%- endif -%}
{%- endmacro -%}
<|fim_prefix|>{{- text(state) -}}
<|fim_middle|>{{- text(question.instructions) -}}
{%- for option in question.options -%}
    {%- set description = question.descriptions[loop.index0] -%}
    <|box_start|>{{- text(description if description is not none else option) -}}<|box_end|><|mark|>
{%- endfor -%}
<|fim_suffix|><|mark|>
"""


class KevForDecision(DecisionMixin, torch.nn.Module):
    """Kev's pointer head for the Transformers decision pipeline."""

    def __init__(self, backbone, metadata, name_or_path):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.name_or_path = name_or_path
        head_dim = metadata["head_dim"]
        self.head = torch.nn.ModuleDict({
            name: torch.nn.Linear(self.config.hidden_size, head_dim) for name in ("q", "k")
        })
        self.head.load_state_dict(metadata["head"])
        self.scale = head_dim ** -0.5
        # The pointer head reads positions, so option labels need not be token IDs.
        labels = [str(i) for i in range(MAX_KEV_TOKENS // 2)]
        temperature = metadata.get("temperature", 1.0)
        self.decision_config = DecisionConfig(
            chat_template=KEV_DECISION_TEMPLATE,
            labels={"choice": labels, "score": labels},
            temperature=dict.fromkeys(("choice", "score", "noul"), temperature),
            noul_options=["false", "true"],
        )

    @property
    def device(self):
        return self.backbone.device

    def forward(self, input_ids, marks, num_options, question_type_ids, return_dict=True, **kwargs):
        if input_ids.shape[-1] > MAX_KEV_TOKENS:
            raise ValueError(f"Decision question needs {input_ids.shape[-1]} tokens (limit {MAX_KEV_TOKENS})")
        hidden = self.backbone(input_ids=input_ids, use_cache=False, **kwargs).last_hidden_state[0]
        positions = marks[0] - 1
        query = self.head["q"](hidden[positions[-1]].float())
        keys = self.head["k"](hidden[positions[:-1]].float())
        logits = (keys @ query) * self.scale
        if not torch.isfinite(logits).all():
            raise ValueError("Kev returned non-finite option logits")
        return SequenceClassifierOutput(logits=logits)


def load_kev_model(model_name, revision=None, dtype="bfloat16"):
    revision = revision or KEV_REVISIONS.get(model_name)
    checkpoint = Path(model_name)
    local = checkpoint.is_dir()

    def checkpoint_file(filename):
        return checkpoint / filename if local else Path(hf_hub_download(model_name, filename, revision=revision))

    head_path = checkpoint_file("head.pt")
    if not local:
        revision = head_path.parent.name
    metadata = torch.load(head_path, map_location="cpu", weights_only=True)
    if metadata.get("option_isolation") or metadata.get("special_embeddings"):
        raise ValueError("This Kev checkpoint uses unsupported attention or special embeddings")

    if metadata.get("weights") == "full":
        backbone = AutoModel.from_pretrained(model_name, revision=revision, dtype=dtype, attn_implementation="sdpa")
    else:
        from peft import PeftModel

        checkpoint_file("adapter_config.json")
        checkpoint_file("adapter_model.safetensors")
        backbone = AutoModel.from_pretrained(metadata["base"], revision=metadata["base_revision"],
                                             dtype=torch.float32, attn_implementation="sdpa")
        # Match Kev's reference LoRA merge in FP32 before casting for inference.
        backbone = PeftModel.from_pretrained(backbone, str(head_path.parent)).merge_and_unload()
        backbone = backbone.to(dtype=getattr(torch, dtype))

    # Adapter repos ship tokenizer files but have no standalone model config.
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, config=backbone.config)
    return KevForDecision(backbone, metadata, model_name).eval(), tokenizer
