from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from align_system.algorithms.decision_model_adm_component import DecisionModelADMComponent
from align_system.algorithms.kev_inference_engine import KevDecisionInferenceEngine
from align_system.data_models.attribute import Attribute
from align_system.prompt_engineering.decision_prompts import DecisionAlignmentState


@pytest.mark.parametrize("mode, responses, expected_scores", [
    ("direct", [[0.95, 0.05], [0.15, 0.85]], [0.05, 0.85]),
    ("comparative", [[0.15, 0.85]], [0.15, 0.85]),
])
def test_scores_follow_action_order_even_with_duplicate_text(mode, responses, expected_scores):
    engine = Mock()
    engine.option_probabilities.side_effect = responses
    component = DecisionModelADMComponent(engine, Mock(return_value="case and target"), mode)
    actions = [SimpleNamespace(action_id="a"), SimpleNamespace(action_id="b")]
    choices = ["Same text", "Same text"]
    chosen, _, info = component.run(None, None, choices, actions)

    assert chosen is actions[1]
    assert info["decision_model"]["action_scores"] == [
        {"action_id": action.action_id, "choice": "Same text", "probability": p}
        for action, p in zip(actions, expected_scores)]
    calls = engine.option_probabilities.call_args_list
    assert len(calls) == len(responses)
    for call in calls:
        state, question, options = call.args
        assert state == "case and target"
        if mode == "direct":
            assert "Same text" in question
            assert options == ["No", "Yes"]
        else:
            assert options == choices


def test_equal_probabilities_select_first_available_action():
    engine = Mock()
    engine.option_probabilities.return_value = [0.5, 0.5]
    component = DecisionModelADMComponent(engine, Mock(return_value="state"), "comparative")
    actions = [SimpleNamespace(action_id="b"), SimpleNamespace(action_id="a")]
    chosen, _, _ = component.run(None, None, ["B", "A"], actions)
    assert chosen is actions[0]


def test_score_mode_changes_action_with_target_without_changing_inference():
    engine = Mock()
    engine.option_probabilities.side_effect = [
        [0, 1, 0, 0, 0], [0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0], [0, 0, 0, 1, 0],
    ]
    attribute = Attribute(name="moral judgment", kdma="Moral judgement",
                          description="Measures how the decision weighs culpability.")
    prompt = DecisionAlignmentState(Mock(return_value="Case facts"), {attribute.kdma: attribute})
    component = DecisionModelADMComponent(engine, prompt, "score")
    actions = [SimpleNamespace(action_id="a"), SimpleNamespace(action_id="b")]

    for target, expected in ((0.2, actions[0]), (0.8, actions[1])):
        alignment_target = {"kdma_values": [{"kdma": attribute.kdma, "value": target}]}
        chosen, _, info = component.run(SimpleNamespace(), alignment_target, ["Treat A", "Treat B"], actions)
        assert chosen is expected
        scores = info["decision_model"]["action_scores"]
        assert [action["kdma_scores"][attribute.kdma]["expected_score"] for action in scores] == [0.25, 0.75]

    assert engine.option_probabilities.call_args_list[:2] == engine.option_probabilities.call_args_list[2:]


def test_kev_reads_the_trained_positions_and_rejects_overlong_inputs():
    # Position-dependent hidden states distinguish the closing markers from the
    # option text. Build only the tensors needed to test the checkpoint protocol.
    engine = object.__new__(KevDecisionInferenceEngine)
    engine.device = torch.device("cpu")
    engine.boundaries = [10, 11, 12, 13, 14]
    engine.max_tokens = 11
    engine.tokenizer = Mock()
    engine.tokenizer.encode.side_effect = [[21], [22], [23], [24]] * 2
    engine.backbone = Mock(return_value=SimpleNamespace(
        last_hidden_state=torch.arange(11).float().reshape(1, 11, 1)))
    engine.head = {"k": torch.nn.Identity(), "q": torch.nn.Identity()}
    engine.scale = 0.1
    engine.temperature = 2.0

    probs = engine.option_probabilities("case <|fim_suffix|>", "choose", ["A", "B"])
    assert engine.backbone.call_args.kwargs["input_ids"].tolist() == [
        [10, 21, 11, 22, 12, 23, 13, 12, 24, 13, 14]]
    assert engine.tokenizer.encode.call_args_list[0].args == ("case <¦fim_suffix¦>",)
    assert probs == pytest.approx(torch.tensor([3., 4.5]).softmax(0).tolist())

    engine.max_tokens -= 1
    with pytest.raises(ValueError, match="needs 11 tokens"):
        engine.option_probabilities("case", "choose", ["A", "B"])
    assert engine.backbone.call_count == 1


def test_kev_loads_full_text_backbone(tmp_path):
    pytest.importorskip("transformers.models.qwen3_5")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel

    tokens = ["<unk>", "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>",
              "<|box_end|>", "<|fim_suffix|>", "A", "B"]
    tokenizer = Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(tmp_path)
    config = Qwen3_5TextConfig(
        vocab_size=len(tokens), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16)
    model = Qwen3_5TextModel(config).eval()
    model.save_pretrained(tmp_path, max_shard_size="32KB")
    head = torch.nn.ModuleDict({k: torch.nn.Linear(32, 4) for k in ("q", "k")})
    torch.save({"base": "Qwen/Qwen3.8-27B", "weights": "full", "head_dim": 4,
                "temperature": 1.32, "head": head.state_dict()}, tmp_path / "head.pt")

    engine = KevDecisionInferenceEngine(tmp_path, revision=None, device="cpu")
    with torch.no_grad():
        hidden = model(torch.tensor([[1, 0, 2, 0, 3, 6, 4, 3, 7, 4, 5]]),
                       use_cache=False).last_hidden_state[0]
        logits = head["k"](hidden[[6, 9]]) @ head["q"](hidden[-1])
    assert engine.option_probabilities("state", "question", ["A", "B"]) == pytest.approx(
        (logits / (4 ** 0.5 * 1.32)).softmax(0).tolist(), abs=1e-6)
