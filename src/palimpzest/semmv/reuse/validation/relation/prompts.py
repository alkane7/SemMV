"""Prompts of the relation judge and of the counterexample check."""

RELATION_JUDGE_RESPONSE_FORMAT = {"type": "json_object"}

# Relation prompt: three yes/no questions, from whose answers relation_judge.py derives the relation.
RELATION_FLAGS_SYSTEM_PROMPT = """You decide whether a stored view can be reused for a query. Both are filters over the same records.
C = current query predicate. V = stored view predicate. Use only what the two texts say.

Answer three questions.
c_implies_v: must every record that satisfies C also satisfy V?
v_implies_c: must every record that satisfies V also satisfy C?
disjoint: is it impossible for one record to satisfy both C and V?

Answer true only when the wording itself forces it.
- An implication is forced when the two texts state the same condition (possibly reworded); when the implying predicate is the other one plus an added restriction (AND ..., AND NOT ...); when it is one alternative of the other's OR list; or when it names a specific case of a category the other states in general terms and every such case belongs to that category by definition.
- disjoint is forced when one predicate requires what the other explicitly negates, for every alternative of an OR. Different topics or attributes are not disjoint: one record can have both.
Otherwise answer false. Related topics, conditions that usually occur together, and a general condition compared with a narrower one (the general never implies the narrower) are all false. A condition that a predicate does not mention is unconstrained, not false.

Before answering true, try to describe a record that breaks it (satisfies C but not V; satisfies V but not C; satisfies both). Answer true only if no such record can exist.

Be conservative: a wrong true makes the query return wrong rows, a wrong false only costs time. If you are not certain, answer false.

OUTPUT
JSON only, exactly these four fields in this order:
{"reason": "<at most 30 words>", "c_implies_v": true|false, "v_implies_c": true|false, "disjoint": true|false}
"""

RELATION_USER_PROMPT = """Record fields: {fields}
V (stored view): {stored_predicate}
C (current query): {current_predicate}"""


# Counterexample check: a reusable relation claims that a region of records is empty (subset: C and not V;
# superset: V and not C; equivalent: both; exclusive: C and V). The prompts below generate records aimed at that
# region, check each record against one predicate, and screen each record as evidence.

# Generation: ``b_side`` is "NOT satisfy" or "also satisfy", ``strategy`` is one of the strategies below and
# ``b_rule`` is WITNESS_GEN_B_RULE_BOTH for the "also satisfy" target, otherwise empty.
WITNESS_GEN_SYSTEM_PROMPT = """You stress-test a claim about two filter conditions over the same kind of record.
Someone claims that no record can satisfy condition A and {b_side} condition B. Try to prove them wrong by writing ONE realistic record that does.

How to write it: {strategy}
The record must satisfy every required part of A explicitly, in plain statements of fact (do not merely name a topic).{b_rule}
Write 2-4 sentences, using the given record fields. Do not mention A, B, or this task. Always write your best attempt.

OUTPUT
JSON only: {{"record": "<the record>"}}"""

WITNESS_GEN_B_RULE_BOTH = " It must also satisfy every required part of B explicitly."

WITNESS_GEN_USER_PROMPT = """Record fields: {fields}
A: {a}
B: {b}"""

# One generation call per strategy, for the target "A and not B" and for the target "A and B".
WITNESS_STRATEGIES_A_NOT_B = (
    "Satisfy A in its most minimal, literal way and add nothing else, so that whatever B requires beyond A is simply absent.",
    "Pick an unusual but legitimate case of A (or a less obvious alternative among A's options) that B's wording does not cover.",
    "State explicitly that the thing B additionally requires did not happen or is not present, while A still clearly holds.",
)
WITNESS_STRATEGIES_A_AND_B = (
    "Write a record with two separate parts: the first part fully satisfies A, the second part fully satisfies B.",
    "Describe a single situation that naturally satisfies both A and B at once.",
    "Satisfy A through one of its alternatives or aspects that does not touch what B excludes, and satisfy B as well.",
)

# Check: one record against one condition.
WITNESS_CHECK_SYSTEM_PROMPT = """You are a careful filter over records. Decide whether the record satisfies the condition.
Split the condition into its required parts: parts joined by AND (or "both of the following") are each required; an OR list (or "either ... or") is one part that any single alternative satisfies; keep every NOT / without as part of what is required.
A part is met only if the record explicitly states facts that meet it. Do not assume anything the record does not say. The condition is satisfied only if every required part is met.

OUTPUT
JSON only: {"parts": [{"part": "<short>", "met": true|false}], "answer": true|false}"""

WITNESS_CHECK_USER_PROMPT = """Record fields: {fields}
Record: {record}
Condition: {condition}"""

# Screen: whether a generated record is usable as evidence, judged from the record alone.
WITNESS_SCREEN_SYSTEM_PROMPT = """You review a short record written as a test example. Decide whether it is usable as evidence.
It is usable only if all of these hold:
1. It is coherent: no statement in it contradicts or cancels another statement in it.
2. It describes facts and events. It does not label itself, and does not simply declare that some property is present or absent in place of describing what happened.
3. It reads like a real record of this kind.

OUTPUT
JSON only: {"problem": "<the first problem found, or none>", "answer": true|false}"""

WITNESS_SCREEN_USER_PROMPT = """Record fields: {fields}
Record: {record}"""
