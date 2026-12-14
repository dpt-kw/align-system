from align_system.algorithms.abstracts import ADMComponent, DecisionInferenceEngine
from align_system.prompt_engineering.decision_prompts import (
    specific_comparative_alignment_question, SCORE_LEVELS, direct_alignment_question,
    score_prediction_question)
from align_system.utils import logging
from align_system.utils.alignment_utils import AvgDistScalarAlignment

log = logging.getLogger(__name__)


def _log_option_probabilities(options, probs):
    log.info("Decision model response:\n%s",
             "\n".join(f"  {p:.4f}  {option}" for option, p in zip(options, probs, strict=True)))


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
            scores = []
            for choice in choices:
                question = direct_alignment_question(choice)
                log.info("Decision question: %s\nOptions: No, Yes", question)
                probs = self.inference_engine.option_probabilities(state, question, ["No", "Yes"])
                _log_option_probabilities(["No", "Yes"], probs)
                scores.append(probs[1])
        else:
            log.debug(alignment_target)
            q = specific_comparative_alignment_question(alignment_target)
            log.info("Decision question: %s\nOptions: %s", q, choices)
            scores = self.inference_engine.option_probabilities(state, q,
                                                               choices)
            _log_option_probabilities(choices, scores)

        # Keep the driver's ordering even for identical display text and exact ties.
        action_scores = [{"action_id": action.action_id, "choice": choice, "probability": p}
                         for action, choice, p in zip(actions, choices, scores, strict=True)]
        best = max(range(len(scores)), key=scores.__getitem__)
        justification = f"Highest {self.mode} alignment probability among the available actions."
        return actions[best], justification, {
            "decision_model": {"mode": self.mode, "action_scores": action_scores}}

    def _choose_by_score(self, scenario_state, alignment_target, choices, actions):
        targets = self.state_template.targets(alignment_target)
        estimates = {index: {} for index in range(len(choices))}
        action_scores = [{"action_id": action.action_id, "choice": choice, "kdma_scores": {}}
                         for action, choice in zip(actions, choices, strict=True)]
        for target in targets:
            state = self.state_template.for_score_prediction(scenario_state, target)
            options = list(SCORE_LEVELS.values())
            log.info("Decision model score prediction state:\n%s", state)
            for index, choice in enumerate(choices):
                question = score_prediction_question(choice, target.name)
                log.info("Decision question: %s\nOptions: %s", question, options)
                probs = self.inference_engine.option_probabilities(state, question, options)
                _log_option_probabilities(options, probs)
                estimate = sum(level * p for level, p in zip(SCORE_LEVELS, probs, strict=True))
                log.info("Expected %s score: %.4f", target.kdma, estimate)
                estimates[index][target.kdma] = [estimate]
                action_scores[index]["kdma_scores"][target.kdma] = {
                    "expected_score": estimate,
                    "level_probabilities": dict(zip(options, probs, strict=True)),
                }

        best, _ = AvgDistScalarAlignment()(estimates, [dict(target) for target in targets])
        return actions[best], "Closest predicted KDMA scores to the alignment target.", {
            "decision_model": {"mode": self.mode, "action_scores": action_scores}}
