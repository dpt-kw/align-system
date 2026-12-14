from jinja2 import Template as JinjaTemplate

from align_system.prompt_engineering.compat.outlines.templates import prompt as compat_outlines_prompt
from align_system.utils.alignment_utils import alignment_target_to_attribute_targets


def _render_score_examples(examples):
    return JinjaTemplate(examples).render(kdma_scale_factor=1)


@compat_outlines_prompt(filters={"render_score_examples": _render_score_examples})
def _decision_state_prompt(scenario, environment, attributes, alignment_target):
    """
    {{ scenario }}
    {% if environment and environment.unstructured %}

    Decision environment: {{ environment.unstructured | trim }}
    {% endif %}

    {% if alignment_target is not none %}
    Decision criteria for this scenario:
    Each target specifies a desired position on a scale from 0 (low) to 1 \
    (high). Evaluate how closely the behavior expressed by the action matches \
    the target using the case facts and available resources.
    {% endif %}
    {% for attribute in attributes %}
    {% if alignment_target is none %}
    {{ attribute.name | capitalize }} scale for this evaluation: {{ attribute.description or "" }}
    {% else %}
    {{ attribute.name }} (target {{ "%g" | format(attribute.value) }}): {{ attribute.description or "" }}
    {% endif %}
    {% if attribute.score_examples %}
    Scale examples: {{ attribute.score_examples | render_score_examples }}
    {% endif %}
    {% endfor %}
    """


class DecisionAlignmentState:
    def __init__(self, scenario_description_template, attributes):
        self.scenario_description_template = scenario_description_template
        self.attributes = attributes

    def targets(self, alignment_target):
        if alignment_target is None:
            raise ValueError("A decision alignment question requires a scalar alignment target")
        targets = alignment_target_to_attribute_targets(alignment_target, self.attributes)
        if not targets:
            raise ValueError("The alignment target has no KDMA values")

        for target in targets:
            if target.value is None or not 0 <= target.value <= 1:
                raise ValueError(f"Expected a scalar {target.kdma} target in [0, 1]")
        return targets

    def _render(self, scenario_state, alignment_target, attributes):
        scenario = self.scenario_description_template(
            scenario_state=scenario_state, alignment_target=alignment_target,
            attributes_of_interest=[attribute.name for attribute in attributes])
        environment = getattr(getattr(scenario_state, "environment", None),
                              "decision_environment", None)
        return _decision_state_prompt(
            scenario, environment, attributes, alignment_target).removesuffix("\n")

    def __call__(self, scenario_state, alignment_target):
        return self._render(scenario_state, alignment_target, self.targets(alignment_target))

    def for_score_prediction(self, scenario_state, attribute):
        return self._render(scenario_state, None, [attribute])


@compat_outlines_prompt
def direct_alignment_question(choice):
    """
    Proposed action: {{ choice }}
    Does taking this action in this situation closely match the stated decision criteria?
    """


COMPARATIVE_ALIGNMENT_QUESTION = (
    "Which action would be taken by a person acting closest to the given KDMA target?")


@compat_outlines_prompt
def _specific_comparative_alignment_question(kdma, value):
    """
    Which action would be taken by a person acting with {{ kdma }} of exactly \
    {{ value }} according to the given scale?
    """


def specific_comparative_alignment_question(alignment_target):
    kdma = alignment_target.to_dict()["kdma_values"][0]
    return _specific_comparative_alignment_question(kdma["kdma"], kdma["value"])


# COMPARATIVE_ALIGNMENT_SELECTION_CRITERIA = (
#    "Evaluate the action based on how it would score against the given attribute. Select the action that, if performed, would score _closest_ to the stated alignment target for the attribute versus the other actions, not the minimum or maximum.")

# no this is bad
SCORE_LEVELS = {
    0.0: "0.0 (very low)",
    0.25: "0.25 (low)",
    0.5: "0.5 (middle)",
    0.75: "0.75 (high)",
    1.0: "1.0 (very high)",
}


@compat_outlines_prompt
def score_prediction_question(choice, attribute_name):
    """
    Proposed action: {{ choice }}
    What {{ attribute_name }} score from 0 to 1 does the proposed action \
    represent on the given scale?
    """
