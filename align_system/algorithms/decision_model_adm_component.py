from align_system.algorithms.abstracts import ADMComponent, DecisionInferenceEngine
from align_system.utils import logging
from align_system.utils.alignment_utils import alignment_target_to_attribute_targets

log = logging.getLogger(__name__)


def _choice_probabilities(engine, state, instructions, choices):
    # Positional keys distinguish actions with identical display text.
    criteria = {str(i): choice for i, choice in enumerate(choices)}
    question = {"type": "choice", "instructions": instructions, "criteria": criteria}
    log.info("Decision question: %s\nOptions: %s", instructions, choices)
    answer, = engine.decide((state, [question]))
    return [answer["probabilities"][key] for key in criteria]


def _noul_probabilities(engine, state, instructions):
    questions = [{"type": "noul", "instructions": instruction} for instruction in instructions]
    for instruction in instructions:
        log.info("Decision question: %s", instruction)
    return [answer["noul"] for answer in engine.decide((state, questions))]


def _action_scores(actions, choices):
    if not choices or len(choices) != len(actions):
        raise ValueError("Expected one formatted choice per available action")
    return [{"action_id": action.action_id, "choice": choice}
            for action, choice in zip(actions, choices)]


class _DecisionComponent(ADMComponent):
    def __init__(self, decision_inference_engine: DecisionInferenceEngine,
                 scenario_description_template, prompt_template):
        self.decision_inference_engine = decision_inference_engine
        self.scenario_description_template = scenario_description_template
        self.prompt_template = prompt_template

    def run_returns(self):
        return "chosen_action", "justification", "choice_info"

    def _select(self, actions, action_scores, probabilities):
        for entry, probability in zip(action_scores, probabilities, strict=True):
            entry["probability"] = probability
        log.info("Decision model response:\n%s", "\n".join(
            f"  {entry['probability']:.4f}  {entry['choice']}" for entry in action_scores))
        best = max(range(len(actions)), key=probabilities.__getitem__)
        return actions[best], self.justification, {
            "decision_model": {"mode": self.mode, "action_scores": action_scores}}


class DecisionBaselineADMComponent(_DecisionComponent):
    mode = "baseline"
    justification = "Highest probability among the available actions."

    def run(self, scenario_state, choices, actions):
        action_scores = _action_scores(actions, choices)
        scenario = self.scenario_description_template(scenario_state)
        state, instructions = self.prompt_template(scenario, choices)
        log.info("Decision model state:\n%s", state)
        probabilities = _choice_probabilities(self.decision_inference_engine, state, instructions, choices)
        return self._select(actions, action_scores, probabilities)


class DecisionNoulBaselineADMComponent(_DecisionComponent):
    mode = "noul_baseline"
    justification = "Highest probability of taking the proposed action."

    def run(self, scenario_state, choices, actions):
        action_scores = _action_scores(actions, choices)
        scenario = self.scenario_description_template(scenario_state)
        state, instructions = self.prompt_template(scenario, choices)
        log.info("Decision model state:\n%s", state)
        probabilities = _noul_probabilities(self.decision_inference_engine, state, instructions)
        return self._select(actions, action_scores, probabilities)


class _AlignedDecisionComponent(_DecisionComponent):
    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, attributes):
        super().__init__(decision_inference_engine, scenario_description_template, prompt_template)
        self.attributes = attributes

    def _targets(self, alignment_target):
        if alignment_target is None:
            raise ValueError("A decision alignment question requires a scalar alignment target")
        targets = alignment_target_to_attribute_targets(alignment_target, self.attributes)
        if not targets:
            raise ValueError("The alignment target has no KDMA values")
        for target in targets:
            if target.value is None or not 0 <= target.value <= 1:
                raise ValueError(f"Expected a scalar {target.kdma} target in [0, 1]")
        return targets

    def _aligned_prompt(self, scenario_state, alignment_target, choices):
        targets = self._targets(alignment_target)
        scenario = self.scenario_description_template(
            scenario_state, attributes_of_interest=[target.name for target in targets])
        state, instructions = self.prompt_template(scenario, choices, targets)
        log.info("Decision model state:\n%s", state)
        return state, instructions


class DecisionPromptBasedAlignedADMComponent(_AlignedDecisionComponent):
    mode = "prompt_based"
    justification = "Highest choice probability given the alignment target."

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _action_scores(actions, choices)
        state, instructions = self._aligned_prompt(scenario_state, alignment_target, choices)
        probabilities = _choice_probabilities(self.decision_inference_engine, state, instructions, choices)
        return self._select(actions, action_scores, probabilities)


class DecisionNoulADMComponent(_AlignedDecisionComponent):
    mode = "noul"
    justification = "Highest probability of being the closest action to the alignment target."

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _action_scores(actions, choices)
        state, instructions = self._aligned_prompt(scenario_state, alignment_target, choices)
        probabilities = _noul_probabilities(self.decision_inference_engine, state, instructions)
        return self._select(actions, action_scores, probabilities)


def _score_levels(levels):
    levels = list(levels)
    if len(levels) < 2 or len(set(levels)) != len(levels):
        raise ValueError("Expected at least two distinct score levels without duplicates")
    return levels


def _score_prompt(state, instructions, levels):
    log.info("Decision model score prediction state:\n%s", state)
    log.info("Score levels: %s", levels)
    for instruction in instructions:
        log.info("Decision question: %s", instruction)
    return state, [{"type": "score", "instructions": instruction, "criteria": levels}
                   for instruction in instructions]


def _expected_score(answer, levels):
    probabilities = {level: answer["probabilities"][str(i)] for i, level in enumerate(levels)}
    # The ordered levels are equally spaced from zero to one.
    expected_index = sum(i * p for i, p in enumerate(probabilities.values()))
    return {"expected_score": expected_index / (len(levels) - 1),
            "level_probabilities": probabilities}


class DecisionScoreBaselineADMComponent(_DecisionComponent):
    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, score_levels):
        super().__init__(decision_inference_engine, scenario_description_template, prompt_template)
        self.score_levels = _score_levels(score_levels)

    def run(self, scenario_state, choices, actions):
        action_scores = _action_scores(actions, choices)
        scenario = self.scenario_description_template(scenario_state)
        state, instructions = self.prompt_template(scenario, choices)
        answers = self.decision_inference_engine.decide(
            _score_prompt(state, instructions, self.score_levels))
        for entry, answer in zip(action_scores, answers, strict=True):
            entry.update(_expected_score(answer, self.score_levels))
            log.info("Expected preference for %s: %.4f", entry["choice"], entry["expected_score"])

        best = max(range(len(actions)), key=lambda i: action_scores[i]["expected_score"])
        return actions[best], "Highest predicted preference among the available actions.", {
            "decision_model": {"mode": "score_baseline", "action_scores": action_scores}}


class DecisionScoreADMComponent(_AlignedDecisionComponent):
    def __init__(self, decision_inference_engine, scenario_description_template,
                 prompt_template, attributes, score_levels):
        super().__init__(decision_inference_engine, scenario_description_template,
                         prompt_template, attributes)
        self.score_levels = _score_levels(score_levels)

    def run_returns(self):
        return "attribute_prediction_scores", "justification", "choice_info"

    def run(self, scenario_state, alignment_target, choices, actions):
        action_scores = _action_scores(actions, choices)
        targets = self._targets(alignment_target)
        prompts = []
        for target in targets:
            # Predict from the attribute definition alone. The alignment step uses the value.
            attribute = self.attributes[target.kdma]
            scenario = self.scenario_description_template(
                scenario_state, attributes_of_interest=[attribute.name])
            state, instructions = self.prompt_template(scenario, choices, attribute)
            prompts.append(_score_prompt(state, instructions, self.score_levels))

        estimates = {choice: {} for choice in choices}
        responses = self.decision_inference_engine.decide(prompts)
        for target, answers in zip(targets, responses, strict=True):
            for entry, answer in zip(action_scores, answers, strict=True):
                score = _expected_score(answer, self.score_levels)
                log.info("Expected %s score for %s: %.4f",
                         target.kdma, entry["choice"], score["expected_score"])
                estimates[entry["choice"]][target.kdma] = [score["expected_score"]]
                entry.setdefault("kdma_scores", {})[target.kdma] = score

        return estimates, "Closest predicted KDMA scores to the alignment target.", {
            "decision_model": {"mode": "score", "action_scores": action_scores}}
