from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from align_system.algorithms.decision_model_adm_component import DecisionModelADMComponent
from align_system.algorithms.transformers_decision_inference_engine import TransformersDecisionInferenceEngine
from align_system.data_models.attribute import Attribute
from align_system.prompt_engineering.decision_prompts import DecisionAlignmentState, SCORE_LEVELS


def test_decide_preserves_state_and_question_order():
    choice = {"type": "choice", "instructions": "Pick one", "criteria": {"a": "A", "b": "B"}}
    score = {"type": "score", "instructions": "Rate it", "criteria": ["low", "high"]}
    with patch("transformers.pipeline") as pipeline:
        engine = TransformersDecisionInferenceEngine("test-model", device="cpu")
        pipeline.assert_called_once_with("decision", model="test-model", device="cpu", revision=None)

    pipeline.return_value.return_value = [
        {"1": {"score": 0.8}, "0": {"choice": "a"}},
        {"0": {"score": 0.2}},
    ]
    assert engine.decide([("first", [choice, score]), ("second", [score])]) == [
        [{"choice": "a"}, {"score": 0.8}], [{"score": 0.2}]]
    pipeline.return_value.assert_called_once_with([
        {"state": "first", "questions": {"0": choice, "1": score}},
        {"state": "second", "questions": {"0": score}},
    ])

    pipeline.return_value.return_value = [{"0": {"choice": "b"}}]
    assert engine.decide(("single", [choice])) == [{"choice": "b"}]


def test_pipeline_uses_kev_pointer_head(tmp_path):
    pytest.importorskip("transformers.decision")
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel

    from align_system.algorithms.lib.kev_model import load_kev_model

    tokens = ["<unk>", "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>",
              "<|box_end|>", "<|fim_suffix|>", "state", "question", "A", "B"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>")),
        unk_token="<unk>",
        extra_special_tokens=tokens[1:6],
    )
    tokenizer.save_pretrained(tmp_path)
    config = Qwen3_5TextConfig(
        vocab_size=len(tokens), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    backbone = Qwen3_5TextModel(config).eval()
    backbone.save_pretrained(tmp_path)
    head = torch.nn.ModuleDict({key: torch.nn.Linear(32, 4) for key in ("q", "k")})
    torch.save({"weights": "full", "head_dim": 4, "temperature": 1.32, "head": head.state_dict()},
               tmp_path / "head.pt")

    engine = TransformersDecisionInferenceEngine(
        str(tmp_path), device="cpu", model_loader=load_kev_model, model_kwargs={"dtype": "float32"})
    choice = {"type": "choice", "instructions": "question", "criteria": {"a": "A", "b": "B"}}
    score = {"type": "score", "instructions": "question", "criteria": ["A", "B"]}
    choice_answer, score_answer = engine.decide(("state", [choice, score]))

    with torch.no_grad():
        hidden = backbone(torch.tensor([[1, 6, 2, 7, 3, 8, 4, 3, 9, 4, 5]]),
                          use_cache=False).last_hidden_state[0]
        logits = head["k"](hidden[[6, 9]]) @ head["q"](hidden[-1])
        probabilities = (logits / (2 * 1.32)).softmax(0).tolist()
    assert choice_answer["probabilities"] == pytest.approx(dict(zip(("a", "b"), probabilities)))
    assert score_answer["score"] == pytest.approx(probabilities[1])


@pytest.mark.parametrize("mode, answers, expected_scores", [
    ("direct", [{"noul": 0.05}, {"noul": 0.85}], [0.05, 0.85]),
    ("comparative", [{"probabilities": {"1": 0.85, "0": 0.15}}], [0.15, 0.85]),
])
def test_scores_follow_action_order_even_with_duplicate_text(mode, answers, expected_scores):
    engine = Mock()
    engine.decide.return_value = answers
    component = DecisionModelADMComponent(engine, Mock(return_value="case and target"), mode)
    actions = [SimpleNamespace(action_id="a"), SimpleNamespace(action_id="b")]
    choices = ["Same text", "Same text"]
    target = {"kdma_values": [{"kdma": "Moral judgement", "value": 0.3}]}
    chosen, _, info = component.run(None, target, choices, actions)

    assert chosen is actions[1]
    assert info["decision_model"]["action_scores"] == [
        {"action_id": action.action_id, "choice": "Same text", "probability": p}
        for action, p in zip(actions, expected_scores)]
    engine.decide.assert_called_once()
    state, questions = engine.decide.call_args.args[0]
    assert state == "case and target"
    assert len(questions) == len(answers)
    if mode == "direct":
        assert all(q["type"] == "noul" and "Same text" in q["instructions"] for q in questions)
    else:
        assert questions[0]["type"] == "choice"
        assert questions[0]["criteria"] == {"0": "Same text", "1": "Same text"}


def test_equal_probabilities_select_first_available_action():
    engine = Mock()
    engine.decide.return_value = [{"probabilities": {"0": 0.5, "1": 0.5}}]
    component = DecisionModelADMComponent(engine, Mock(return_value="state"), "comparative")
    actions = [SimpleNamespace(action_id="b"), SimpleNamespace(action_id="a")]
    chosen, _, _ = component.run(None, None, ["B", "A"], actions)
    assert chosen is actions[0]


def test_score_mode_changes_action_with_target_without_changing_inference():
    engine = Mock()
    low = {"score": 1.0, "probabilities": {"0": 0.5, "1": 0, "2": 0.5, "3": 0, "4": 0}}
    high = {"score": 3.0, "probabilities": {"0": 0, "1": 0, "2": 0, "3": 1, "4": 0}}
    engine.decide.return_value = [[low, high], [high, low]]
    attributes = {
        "Moral judgement": Attribute(name="moral judgment", kdma="Moral judgement"),
        "Ingroup Bias": Attribute(name="ingroup bias", kdma="Ingroup Bias"),
    }
    prompt = DecisionAlignmentState(Mock(return_value="Case facts"), attributes)
    component = DecisionModelADMComponent(engine, prompt, "score")
    actions = [SimpleNamespace(action_id="a"), SimpleNamespace(action_id="b")]

    for target, expected in ((0.2, actions[0]), (0.8, actions[1])):
        alignment_target = {"kdma_values": [{"kdma": "Moral judgement", "value": target},
                                             {"kdma": "Ingroup Bias", "value": 1 - target}]}
        chosen, _, info = component.run(None, alignment_target, ["Treat A", "Treat B"], actions)
        assert chosen is expected
        scores = info["decision_model"]["action_scores"]
        assert [s["kdma_scores"]["Moral judgement"]["expected_score"] for s in scores] == [0.25, 0.75]
        assert [s["kdma_scores"]["Ingroup Bias"]["expected_score"] for s in scores] == [0.75, 0.25]
        levels = scores[0]["kdma_scores"]["Moral judgement"]["level_probabilities"]
        assert levels == dict(zip(SCORE_LEVELS, [0.5, 0, 0.5, 0, 0]))

    first, second = engine.decide.call_args_list
    assert first == second
    prompts, = first.args
    assert len(prompts) == 2
    for (state, questions), attribute in zip(prompts, attributes.values()):
        assert attribute.name in state.lower()
        assert len(questions) == 2
        for question, choice in zip(questions, ["Treat A", "Treat B"]):
            assert question["type"] == "score"
            assert question["criteria"] == SCORE_LEVELS
            assert choice in question["instructions"]
