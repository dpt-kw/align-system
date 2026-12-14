from align_system.algorithms.abstracts import ADMComponent, DecisionInferenceEngine
from align_system.prompt_engineering.decision_prompts import (
    SCORE_LEVELS, direct_alignment_question, score_prediction_question,
    specific_comparative_alignment_question)
from align_system.utils import logging
from align_system.utils.alignment_utils import AvgDistScalarAlignment

log = logging.getLogger(__name__)


class DecisionModelADMComponent(ADMComponent):
    def __init__(self, inference_engine: DecisionInferenceEngine, state_template, mode):
        if mode not in ("direct", "comparative", "score"):
            raise ValueError(f"Unknown decision scoring mode: {mode}")
        self.inference_engine = inference_engine
        self.state_template = state_template
        self.mode = mode

    def run_returns(self):
        return "chosen_action", "justification", "choice_info"

    def run(self, scenario_state, alignment_target, choices, actions):
        if not choices or len(choices) != len(actions):
            raise ValueError("Expected one formatted choice per available action")
        if self.mode == "score":
            return self._choose_by_score(scenario_state, alignment_target, choices, actions)

        state = self.state_template(scenario_state, alignment_target)
        log.info("Decision model state:\n%s", state)
        if self.mode == "direct":
            questions = [{"type": "noul", "instructions": direct_alignment_question(choice)}
                         for choice in choices]
            for question in questions:
                log.info("Decision question: %s", question["instructions"])
            answers = self.inference_engine.decide((state, questions))
            scores = [answer["noul"] for answer in answers]
        else:
            # Positional keys distinguish actions with identical display text.
            criteria = {str(i): choice for i, choice in enumerate(choices)}
            question = {
                "type": "choice",
                "instructions": specific_comparative_alignment_question(alignment_target),
                "criteria": criteria,
            }
            log.info("Decision question: %s\nOptions: %s", question["instructions"], choices)
            answer, = self.inference_engine.decide((state, [question]))
            scores = [answer["probabilities"][key] for key in criteria]

        action_scores = [{"action_id": action.action_id, "choice": choice, "probability": p}
                         for action, choice, p in zip(actions, choices, scores, strict=True)]
        log.info("Decision model response:\n%s",
                 "\n".join(f"  {p:.4f}  {choice}" for p, choice in zip(scores, choices)))
        best = max(range(len(scores)), key=scores.__getitem__)
        justification = f"Highest {self.mode} alignment probability among the available actions."
        return actions[best], justification, {
            "decision_model": {"mode": self.mode, "action_scores": action_scores}}

    def _choose_by_score(self, scenario_state, alignment_target, choices, actions):
        targets = self.state_template.targets(alignment_target)
        prompts = []
        for target in targets:
            state = self.state_template.for_score_prediction(scenario_state, target)
            questions = [{"type": "score",
                          "instructions": score_prediction_question(choice, target.name),
                          "criteria": SCORE_LEVELS}
                         for choice in choices]
            log.info("Decision model score prediction state:\n%s", state)
            log.info("Score levels: %s", SCORE_LEVELS)
            for question in questions:
                log.info("Decision question: %s", question["instructions"])
            prompts.append((state, questions))

        estimates = {index: {} for index in range(len(choices))}
        action_scores = [{"action_id": action.action_id, "choice": choice, "kdma_scores": {}}
                         for action, choice in zip(actions, choices, strict=True)]
        responses = self.inference_engine.decide(prompts)
        for target, answers in zip(targets, responses, strict=True):
            for index, (choice, answer) in enumerate(zip(choices, answers, strict=True)):
                # Transformers returns the expected zero-based level index.
                estimate = answer["score"] / (len(SCORE_LEVELS) - 1)
                log.info("Expected %s score for %s: %.4f", target.kdma, choice, estimate)
                estimates[index][target.kdma] = [estimate]
                action_scores[index]["kdma_scores"][target.kdma] = {
                    "expected_score": estimate,
                    "level_probabilities": {level: answer["probabilities"][str(i)]
                                            for i, level in enumerate(SCORE_LEVELS)},
                }

        best, _ = AvgDistScalarAlignment()(estimates, [dict(target) for target in targets])
        return actions[best], "Closest predicted KDMA scores to the alignment target.", {
            "decision_model": {"mode": self.mode, "action_scores": action_scores}}
