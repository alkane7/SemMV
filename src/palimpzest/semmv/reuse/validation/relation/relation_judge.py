"""LLM relation judge: the semantic relation between a query predicate C and a view predicate V.

1. Relation prompt. One call answers three yes/no questions (does C imply V, does V imply C, are they disjoint),
   from which the relation is derived. A failed call or a malformed answer gives UNKNOWN.
2. Counterexample check (``witness_check``). A reusable relation between two different predicate texts claims that a
   region of records is empty (subset: C and not V; superset: V and not C; equivalent: both; exclusive: C and V).
   For each region, one call per strategy generates a record aimed at it; two calls check the record against C and
   V, and a third screens it as evidence. A screened record that the checks place in the region refutes the claim.
   A refuted relation, or one with a failed call in its check, becomes INDEPENDENT.

All calls for one query filter share a thread pool of ``max_workers`` concurrent requests.
"""

from __future__ import annotations

import collections
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from typing import Any

from palimpzest.constants import Cardinality, Model
from palimpzest.query.generators.generators import get_json_from_answer
from palimpzest.query.optimizer.primitives import LogicalExpression
from palimpzest.semmv.reuse.types import RelationMatch, ReusableView, SemanticRelation
from palimpzest.semmv.reuse.validation.relation.prompts import (
    RELATION_FLAGS_SYSTEM_PROMPT,
    RELATION_JUDGE_RESPONSE_FORMAT,
    RELATION_USER_PROMPT,
    WITNESS_CHECK_SYSTEM_PROMPT,
    WITNESS_CHECK_USER_PROMPT,
    WITNESS_GEN_B_RULE_BOTH,
    WITNESS_GEN_SYSTEM_PROMPT,
    WITNESS_GEN_USER_PROMPT,
    WITNESS_SCREEN_SYSTEM_PROMPT,
    WITNESS_SCREEN_USER_PROMPT,
    WITNESS_STRATEGIES_A_AND_B,
    WITNESS_STRATEGIES_A_NOT_B,
)

logger = logging.getLogger(__name__)

# Output token limits of a relation call, a generation call, and a check or screen call.
RELATION_MAX_TOKENS = 300
WITNESS_GEN_MAX_TOKENS = 220
WITNESS_CHECK_MAX_TOKENS = 250
# Regions a relation claims to be empty, as "A and not B" or "A and B": (name, A is the query predicate, B must fail).
_WITNESS_REGIONS: dict[SemanticRelation, tuple[tuple[str, bool, bool], ...]] = {
    SemanticRelation.SUBSET: (("c_not_v", True, True),),
    SemanticRelation.SUPERSET: (("v_not_c", False, True),),
    SemanticRelation.EQUIVALENT: (("c_not_v", True, True), ("v_not_c", False, True)),
    SemanticRelation.EXCLUSIVE: (("c_and_v", True, False),),
}


@dataclass(frozen=True, slots=True)
class RelationJudgeResult:
    """Relation judgment of one candidate view."""

    match: RelationMatch              # the final relation, after the counterexample check when it ran
    claimed: SemanticRelation         # the relation given by the relation prompt
    reason: str                       # the reason in the relation answer, or the error text when the call failed
    output: dict[str, Any]            # the JSON answer of the relation prompt; empty when the call failed
    error: str | None = None          # set when the relation call failed or returned a malformed answer
    # Details of the counterexample check; None when it did not run.
    witness: dict[str, Any] | None = None


class _StringModelParserAdapter:
    def __init__(self, model_name: str) -> None:
        self._is_llama = "llama" in model_name.lower()

    def is_llama_model(self) -> bool:
        return self._is_llama


class RelationJudge:
    """Judge the relation of a query predicate to the predicates of candidate views."""

    def __init__(
        self,
        relation_judge_model: Model | str,
        completion_fn: Callable[..., Any],
        witness_check: bool = True,
    ) -> None:
        if not relation_judge_model:
            raise ValueError("relation_judge_model must be configured.")
        self.relation_judge_model = relation_judge_model
        self.witness_check = bool(witness_check)
        self._completion_fn = completion_fn

    def classify(self, expression: LogicalExpression, view: ReusableView) -> RelationJudgeResult:
        """Run the relation prompt for one view, without the counterexample check; a failure gives UNKNOWN."""
        current = expression.operator.filter.filter_condition
        stored = view.filter_node.semantic_params["predicate"]
        user = RELATION_USER_PROMPT.format(
            fields=", ".join(sorted(expression.depends_on_field_names)), stored_predicate=stored, current_predicate=current
        )
        try:
            payload = self._call(RELATION_FLAGS_SYSTEM_PROMPT, user, RELATION_MAX_TOKENS)
            relation = self._relation_from_flags(payload)
        except Exception as exc:
            logger.warning("Relation prompt failed for view %s; the relation is UNKNOWN: %s", view.metadata.view_id, exc)
            error = f"{type(exc).__name__}: {exc}"[:300]
            return RelationJudgeResult(
                match=RelationMatch(view=view, relation=SemanticRelation.UNKNOWN),
                claimed=SemanticRelation.UNKNOWN, reason=error, output={}, error=error,
            )
        return RelationJudgeResult(
            match=RelationMatch(view=view, relation=relation), claimed=relation,
            reason=str(payload.get("reason", "")).strip(), output=dict(payload),
        )

    def judge_many(
        self,
        expression: LogicalExpression,
        views: Sequence[ReusableView],
        max_workers: int = 24,
    ) -> list[RelationJudgeResult]:
        """Judge all candidate views, with at most ``max_workers`` concurrent calls, and return one result per view.

        Each call of the counterexample check is submitted as soon as the call it depends on returns.
        """
        if not views:
            return []
        current = expression.operator.filter.filter_condition
        fields = ", ".join(sorted(expression.depends_on_field_names))
        stored = [view.filter_node.semantic_params["predicate"] for view in views]
        classified: list[RelationJudgeResult | None] = [None] * len(views)
        # view index -> [(region name, text of A, text of B, B must fail)]
        regions: dict[int, list[tuple[str, str, str, bool]]] = {}
        attempts: dict[tuple[int, str], list[dict[str, Any]]] = collections.defaultdict(list)
        failed: dict[int, int] = collections.defaultdict(int)  # view index -> failed calls of its check

        def generate(a_text: str, b_text: str, negate_b: bool, strategy: str) -> str | None:
            system = WITNESS_GEN_SYSTEM_PROMPT.format(
                b_side="NOT satisfy" if negate_b else "also satisfy",
                strategy=strategy,
                b_rule="" if negate_b else WITNESS_GEN_B_RULE_BOTH,
            )
            user = WITNESS_GEN_USER_PROMPT.format(fields=fields, a=a_text, b=b_text)
            try:
                return str(self._call(system, user, WITNESS_GEN_MAX_TOKENS)["record"])
            except Exception as exc:  # noqa: BLE001 - counted as a failed call
                logger.warning("Witness generation failed; the check of this view is incomplete: %s", exc)
                return None

        def ask(system: str, user: str) -> bool | None:
            try:
                answer = self._call(system, user, WITNESS_CHECK_MAX_TOKENS)["answer"]
                if not isinstance(answer, bool):
                    raise ValueError(f"The witness answer must be a JSON boolean, got {answer!r}")
                return answer
            except Exception as exc:  # noqa: BLE001 - counted as a failed call
                logger.warning("Witness check or screen failed; the check of this view is incomplete: %s", exc)
                return None

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            # future -> (kind, view index, payload)
            pending: dict[Any, tuple[str, int, Any]] = {
                pool.submit(self.classify, expression, views[index]): ("relation", index, None)
                for index in range(len(views))
            }
            while pending:
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    kind, index, payload = pending.pop(future)
                    if kind == "relation":
                        result = future.result()
                        classified[index] = result
                        relation = result.claimed
                        if not self.witness_check or relation not in _WITNESS_REGIONS or stored[index] == current:
                            continue
                        regions[index] = []
                        for name, a_is_current, negate_b in _WITNESS_REGIONS[relation]:
                            a_text, b_text = (current, stored[index]) if a_is_current else (stored[index], current)
                            regions[index].append((name, a_text, b_text, negate_b))
                            for strategy in WITNESS_STRATEGIES_A_NOT_B if negate_b else WITNESS_STRATEGIES_A_AND_B:
                                generating = pool.submit(generate, a_text, b_text, negate_b, strategy)
                                pending[generating] = ("generate", index, (name, a_text, b_text))
                    elif kind == "generate":
                        record = future.result()
                        if record is None:
                            failed[index] += 1
                            continue
                        name, a_text, b_text = payload
                        attempt: dict[str, Any] = {"record": record, "a": None, "b": None, "screen": None}
                        attempts[index, name].append(attempt)
                        for key, condition in (("a", a_text), ("b", b_text)):
                            user = WITNESS_CHECK_USER_PROMPT.format(fields=fields, record=record, condition=condition)
                            pending[pool.submit(ask, WITNESS_CHECK_SYSTEM_PROMPT, user)] = ("answer", index, (attempt, key))
                        user = WITNESS_SCREEN_USER_PROMPT.format(fields=fields, record=record)
                        pending[pool.submit(ask, WITNESS_SCREEN_SYSTEM_PROMPT, user)] = ("answer", index, (attempt, "screen"))
                    else:
                        attempt, key = payload
                        attempt[key] = future.result()
                        if attempt[key] is None:
                            failed[index] += 1

        results: list[RelationJudgeResult] = []
        for index, view in enumerate(views):
            result = classified[index]
            assert result is not None
            if index in regions:
                claimed = result.claimed
                refuted: dict[str, bool] = {}
                for name, _, _, negate_b in regions[index]:
                    for attempt in attempts[index, name]:
                        in_region = attempt["a"] is True and (attempt["b"] is False if negate_b else attempt["b"] is True)
                        attempt["hit"] = attempt["screen"] is True and in_region
                    refuted[name] = any(attempt["hit"] for attempt in attempts[index, name])
                # A refuted relation, or one with a failed call in its check, becomes INDEPENDENT.
                relation = SemanticRelation.INDEPENDENT if any(refuted.values()) or failed[index] else claimed
                witness = {
                    "claimed": claimed.value,
                    "relation": relation.value,
                    "refuted": refuted,
                    "failed_calls": failed[index],
                    "records": {name: attempts[index, name] for name in refuted},
                }
                if relation is not claimed:
                    logger.debug("Witness check changed view %s from %s to %s", view.metadata.view_id,
                                 claimed.value, relation.value)
                result = replace(result, match=RelationMatch(view=view, relation=relation), witness=witness)
            results.append(result)
        return results

    def _call(self, system: str, user: str, max_tokens: int) -> dict[str, Any]:
        """Send one request to the judge and return the JSON object of its answer."""
        model_name = (
            self.relation_judge_model.value
            if isinstance(self.relation_judge_model, Model)
            else self.relation_judge_model
        )
        completion = self._create_completion(
            model=model_name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=RELATION_JUDGE_RESPONSE_FORMAT,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        payload = self._payload(completion, self.relation_judge_model)
        if not isinstance(payload, dict):
            raise ValueError("The call did not return a JSON object.")
        return payload

    def _create_completion(self, **kwargs: Any) -> Any:
        return self._completion_fn(**kwargs)

    @classmethod
    def _payload(cls, completion: Any, model: Model | str) -> Any:
        try:
            message = completion.choices[0].message
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError("The relation judge returned a malformed completion.") from exc

        parsed_content = getattr(message, "parsed", None)
        if hasattr(parsed_content, "model_dump"):
            parsed_content = parsed_content.model_dump()
        if isinstance(parsed_content, dict):
            return parsed_content
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The relation judge returned empty structured output.")
        parser_model = model if isinstance(model, Model) else _StringModelParserAdapter(model)
        return get_json_from_answer(content, parser_model, Cardinality.ONE_TO_ONE)

    @staticmethod
    def _relation_from_flags(payload: Any) -> SemanticRelation:
        """Derive the relation from the three flags; raises unless each is a JSON boolean.

        An implication together with ``disjoint`` is contradictory and gives INDEPENDENT.
        """
        if not isinstance(payload, dict) or not {"c_implies_v", "v_implies_c", "disjoint"} <= set(payload):
            raise ValueError("The relation result must contain c_implies_v, v_implies_c and disjoint.")
        cv, vc, dj = (payload[k] for k in ("c_implies_v", "v_implies_c", "disjoint"))
        if not all(isinstance(flag, bool) for flag in (cv, vc, dj)):
            raise ValueError(f"The relation flags must be JSON booleans, got {cv!r}, {vc!r}, {dj!r}.")
        if dj:
            return SemanticRelation.INDEPENDENT if (cv or vc) else SemanticRelation.EXCLUSIVE
        if cv and vc:
            return SemanticRelation.EQUIVALENT
        if cv:
            return SemanticRelation.SUBSET
        if vc:
            return SemanticRelation.SUPERSET
        return SemanticRelation.INDEPENDENT
