"""English prompts and publication for the small paired step-transfer experiment."""


def obj(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


def array(item, limit):
    return dict(type='array', items=item, maxItems=limit)


TEXT = {'type': 'string'}
INT = {'type': 'integer'}

OUTLINE = """Work out the physics of the given problem before reading a student's solution. Identify up to three decisive intermediate relationships. Give each relation with its conditions and a short independent calculation, boundary condition, or counterexample that could test a derivation of it. Prioritize changes of regime, signs, numerical factors and the distinction between neighboring physical quantities when relevant. Alternative valid derivations are welcome. Return checkpoints and up to three short English retrieval phrases naming the physical operations involved."""
OUTLINE_SCHEMA = obj(checkpoints=array(TEXT, 3), queries=array(TEXT, 3))

BUILD = """Read two historical physics solutions, their official construction references and a previous review. Verify the review of the first solution directly. Treat disagreement with the reference or a different correct derivation as insufficient evidence of student error. If you cannot demonstrate an actual mistake in the first solution, return skip.

Derive one portable diagnostic from that mistake. Use the second historical problem to test the scope: which conditions matter, and when would applying the same conclusion be wrong? Work out the essential relation. Preserve the difference between the original example and its generalization. If only a narrow check is justified, state its narrow scope.

Write three representations of the same insight. The case is a short worked historical example identifying the erroneous transition and the corrected calculation. The skill is a procedure that redoes an operation on a new student's own quantities. The rule is an explicit observable precondition, test and exception. Each representation must stand on its own. Include one discriminating calculation or relation where possible. Never require a historical value or coordinate convention on a different problem. Use English. Return status and the three representations; for skip use empty texts."""
BUILD_SCHEMA = obj(status={'type':'string','enum':['keep','skip']}, case=TEXT, skill=TEXT,
                   rule=obj(when=TEXT, test=TEXT, exception=TEXT))

CHECK = """Audit the intermediate reasoning in the numbered student solution to this physics problem. Start from the student's actual steps. Compare them to independently derived relations and redo the consequential transitions, including calculations that cancel out of the final answer. The preparatory checkpoints are fallible. A historical note can suggest a test only when the conditions match the present problem.

Follow the student's definitions, coordinate and sign conventions. For each candidate error, recompute the same physical quantity under the stated premises; identify what the student actually claims and what follows instead. Inspect the full solution for later corrections. A different method, an omitted optional explanation, or an unconfirmed suspicion is insufficient. The earlier findings will be retained automatically. Add at most two distinct new, demonstrable underlying errors. Return the shortest inclusive original line range for each erroneous transition and a self-contained explanation giving the failed claim, cause and correction on this problem. Use an empty findings list if there is no supported addition."""
CHECK_SCHEMA = obj(findings=array(obj(start_line=INT, end_line=INT, diagnosis=TEXT), 2))


def publish(output, prediction):
    """Pin the evidence to exactly the submitted lines. Retain invalid proposals in the receipt."""
    lines = prediction.splitlines()
    accepted, rejected = [], []
    for finding in output.get('findings', []):
        start, end = finding['start_line'], finding['end_line']
        if not (type(start) is type(end) is int and 1 <= start <= end <= len(lines)):
            rejected.append('outside_original')
            continue
        quote = '\n'.join(lines[start-1:end])
        if not (quote.strip() and finding['diagnosis'].strip()):
            rejected.append('empty_evidence')
            continue
        accepted.append(dict(message=finding['diagnosis'].strip(), evidence=dict(quote=quote)))
    return accepted, rejected
