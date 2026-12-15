from types import SimpleNamespace
from unittest.mock import Mock, patch

import hydra
import pytest

from align_system.algorithms.transformers_decision_inference_engine import TransformersDecisionInferenceEngine
from align_system.utils.hydra_utils import initialize_with_custom_references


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


def decision_pipeline(strategy, *overrides):
    with hydra.initialize(version_base=None, config_path="../align_system/configs"):
        cfg = hydra.compose(config_name="action_based",
                            overrides=[f"adm=pipeline_decision_{strategy}", *overrides])
    with patch.object(TransformersDecisionInferenceEngine, "__init__", return_value=None):
        adm = initialize_with_custom_references({"adm": cfg.adm}).adm
    adm.decision_inference_engine.decide = Mock()
    return adm.instance, adm.decision_inference_engine.decide


@pytest.fixture
def scenario():
    return SimpleNamespace(characters=[], unstructured="Case facts")


@pytest.fixture
def actions():
    return [SimpleNamespace(action_id="a", unstructured="Treat A"),
            SimpleNamespace(action_id="b", unstructured="Treat B")]


def target(value):
    return {"kdma_values": [{"kdma": "Moral judgement", "value": value}]}


def score(*probabilities):
    return {"probabilities": {str(i): p for i, p in enumerate(probabilities)}}


@pytest.mark.parametrize("strategy, answers, expected_scores", [
    ("noul", [{"noul": 0.05}, {"noul": 0.85}], [0.05, 0.85]),
    ("prompt_based", [{"probabilities": {"1": 0.85, "0": 0.15}}], [0.15, 0.85]),
])
def test_scores_follow_action_order_even_with_duplicate_text(
        strategy, answers, expected_scores, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    for action in actions:
        action.unstructured = "Same text"
        action.action_type = "SITREP"
    chosen, output = pipeline.choose_action(scenario, actions, target(0.3))

    assert chosen is actions[1]
    assert output["choice_info"]["decision_model"]["action_scores"] == [
        {"action_id": action.action_id, "choice": "Same text", "probability": p}
        for action, p in zip(actions, expected_scores)]
    decide.assert_called_once()
    state, questions = decide.call_args.args[0]
    assert "Case facts" in state and "target 0.3" in state
    assert len(questions) == len(answers)
    if strategy == "noul":
        assert state.count("Same text") == 2
        assert all(q["type"] == "noul" and "Same text" in q["instructions"] for q in questions)
    else:
        assert questions[0]["type"] == "choice"
        assert questions[0]["criteria"] == {"0": "Same text", "1": "Same text"}


def test_noul_compares_each_proposal_with_all_available_actions(scenario, actions):
    pipeline, decide = decision_pipeline("noul")
    decide.return_value = [{"noul": 0.6}, {"noul": 0.9}]
    chosen, _ = pipeline.choose_action(scenario, actions, target(0.4))
    assert chosen is actions[1]
    state, questions = decide.call_args.args[0]
    assert "target 0.4" in state
    for action, question in zip(actions, questions, strict=True):
        assert action.unstructured in state
        assert action.unstructured in question["instructions"]
        assert "most closely" in question["instructions"]


def test_prompt_based_choice_includes_every_target(scenario, actions):
    pipeline, decide = decision_pipeline("prompt_based")
    decide.return_value = [{"probabilities": {"0": 0.8, "1": 0.2}}]
    alignment_target = target(0.4)
    alignment_target["kdma_values"].append({"kdma": "QualityOfLife", "value": 0.7})
    pipeline.choose_action(scenario, actions, alignment_target)
    state, questions = decide.call_args.args[0]
    assert "moral judgment (target 0.4)" in state
    assert "quality of life (target 0.7)" in state
    assert len(questions) == 1
    assert questions[0]["criteria"] == {"0": "Treat A", "1": "Treat B"}


@pytest.mark.parametrize("strategy", ["prompt_based", "noul", "score"])
def test_aligned_strategies_require_scalar_targets(strategy, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    for invalid in (None, {"kdma_values": []}, target(None), target(1.1)):
        with pytest.raises(ValueError):
            pipeline.choose_action(scenario, actions, invalid)
    decide.assert_not_called()


@pytest.mark.parametrize("strategy, answers", [
    ("prompt_based", [{"probabilities": {"1": 0.5, "0": 0.5}}]),
    ("noul", [{"noul": 0.6}, {"noul": 0.6}]),
])
def test_ties_select_first_available_action(strategy, answers, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    with patch("random.choice", side_effect=AssertionError("Unexpected random tie break")):
        chosen, _ = pipeline.choose_action(scenario, actions, target(0.5))
    assert chosen is actions[0]


@pytest.mark.parametrize("strategy, answers", [
    ("baseline", [{"probabilities": {"0": 0.15, "1": 0.85}}]),
    ("noul_baseline", [{"noul": 0.1}, {"noul": 0.6}]),
    ("score_baseline", [score(0.5, 0, 0.5, 0, 0), score(0, 0, 0, 1, 0)]),
])
def test_baselines_ignore_alignment_goals(strategy, answers, scenario, actions):
    pipeline, decide = decision_pipeline(strategy)
    decide.return_value = answers
    for alignment_target in (None, target(0.3)):
        chosen, _ = pipeline.choose_action(scenario, actions, alignment_target)
        assert chosen is actions[1]
    first, second = decide.call_args_list
    assert first == second
    state, questions = first.args[0]
    assert "Case facts" in state
    prompt = str((state, questions)).lower()
    for term in ("moral", "kdma", "target", "0.3"):
        assert term not in prompt


def test_score_uses_probabilities_and_separate_scalar_alignment(scenario, actions):
    pipeline, decide = decision_pipeline("score")
    low = score(0.5, 0, 0.5, 0, 0)
    high = score(0, 0, 0, 1, 0)
    decide.return_value = [[low, high], [high, low]]
    for value, expected in ((0.2, actions[0]), (0.8, actions[1])):
        alignment_target = target(value)
        alignment_target["kdma_values"].append({"kdma": "QualityOfLife", "value": 1 - value})
        chosen, output = pipeline.choose_action(scenario, actions, alignment_target)
        assert chosen is expected
        assert output["chosen_choice"] == expected.unstructured
        assert list(output["attribute_prediction_scores"]) == ["Treat A", "Treat B"]
        scores = output["choice_info"]["decision_model"]["action_scores"]
        assert [s["kdma_scores"]["Moral judgement"]["expected_score"] for s in scores] == [0.25, 0.75]
        assert [s["kdma_scores"]["QualityOfLife"]["expected_score"] for s in scores] == [0.75, 0.25]
        levels = scores[0]["kdma_scores"]["Moral judgement"]["level_probabilities"]
        assert list(levels.values()) == [0.5, 0, 0.5, 0, 0]

    first, second = decide.call_args_list
    assert first == second
    prompts, = first.args
    for (state, questions), name in zip(prompts, ["moral judgment", "quality of life"], strict=True):
        assert name in state.lower()
        for question, choice in zip(questions, ["Treat A", "Treat B"], strict=True):
            assert question["type"] == "score"
            assert question["criteria"] == list(levels)
            assert choice in question["instructions"]


def test_score_uses_formatted_choices_and_configurable_levels(scenario, actions):
    pipeline, decide = decision_pipeline(
        "score", "adm.step_definitions.decision_score.score_levels=[low,medium,high]")
    decide.return_value = [[score(0, 0, 1), score(0.5, 0.5, 0)]]
    for action, category in zip(actions, ["IMMEDIATE", "DELAYED"]):
        action.unstructured = "Tag patient"
        action.action_type = "TAG_CHARACTER"
        action.character_id = None
        action.parameters = {"category": category}
    chosen, output = pipeline.choose_action(scenario, actions, target(0.25))
    assert chosen is actions[1]
    assert output["choices"] == ["Tag as IMMEDIATE (Tag patient)", "Tag as DELAYED (Tag patient)"]
    assert output["chosen_choice"] == output["choices"][1]
    assert output["attribute_prediction_scores"][output["chosen_choice"]]["Moral judgement"] == [0.25]
