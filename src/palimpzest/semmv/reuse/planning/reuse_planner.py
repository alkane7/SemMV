"""Turn validated relations into reuse options for one query expression."""
from palimpzest.semmv.reuse.types import ReuseOption, SemanticRelation

# Relations under which a view can be reused.
REUSABLE_RELATIONS = frozenset({
    SemanticRelation.EQUIVALENT, SemanticRelation.SUBSET, SemanticRelation.SUPERSET, SemanticRelation.EXCLUSIVE,
})


class ReusePlanner:
    def plan(self, current_source, relation_matches, structural_matches=(), target_expression=None):
        if target_expression is None:
            return []
        options = []
        for relation in relation_matches:
            match = next((m for m in structural_matches if m.view is relation.view), None)
            if match is None or relation.relation not in REUSABLE_RELATIONS:
                continue
            options.append(ReuseOption(
                view=match.view,
                strategy=match.strategy,
                target_expr_id=target_expression.expr_id,
                target_group_id=target_expression.group_id,
                target_input_group_ids=tuple(target_expression.input_group_ids),
                source_group_id=match.source_group_id,
                source_key=current_source.source_key,
                input_path=match.input_path,
                relation=relation.relation,
                source_id=current_source.source_id,
                source_version=current_source.source_version,
            ))
        return options
