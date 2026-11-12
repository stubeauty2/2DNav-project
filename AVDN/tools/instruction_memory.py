"""Source-grounded constraints and temporal corrections from public dialogue."""
SYSTEM = '''Extract a compact constraint memory from the supplied dialogue.
Return one JSON object with exactly {"action":"instruction_memory","reason":"brief extraction rationale",
"nodes":[{"id":"c1","turn_id":"t0","quote":"exact contiguous source text",
"kind":"target_attribute|spatial_relation|motion|progress",
"frame":"world|speaker|object|none","supersedes":["earlier node ID"]}]}.
Use at most 16 nodes. Every quote must be copied exactly from its named turn.
Retain target appearance, distinguishing landmark relations, direction/turn frames,
and reports that a movement or arrival already occurred. A reported event is a
language claim requiring visual interpretation. Distinguish the destination from
intermediate landmarks. Use source text rather than inventing positions or objects.
Add a supersedes edge ONLY when a later statement explicitly corrects an earlier
constraint. A new direction alone does not erase consistent target attributes or
landmark relationships. Speaker-relative directions belong to the viewpoint of
that utterance; their world bearing can remain unknown. Preserve uncertain or
apparently conflicting source clauses when no explicit correction resolves them.
Use an empty supersedes list when there is no explicit correction. Nodes must
follow source turn order. A single-turn instruction can still contain multiple
target, relational, and motion constraints. Return nodes=[] if no constraints exist.
Do not use maps, evaluator annotations, or outside knowledge.'''


def validate_memory(value, turns):
    if set(value) != {'action', 'reason', 'nodes'} or value['action'] != 'instruction_memory':
        raise ValueError('Expected instruction_memory action, reason and nodes')
    if not isinstance(value['nodes'], list) or len(value['nodes']) > 16:
        raise ValueError('Instruction memory requires at most 16 nodes')
    sources = {turn['turn_id']: (index, turn['text']) for index, turn in enumerate(turns)}
    seen = {}
    previous_index = -1
    for node in value['nodes']:
        if not isinstance(node, dict) or set(node) != {'id', 'turn_id', 'quote', 'kind', 'frame', 'supersedes'}:
            raise ValueError('Invalid constraint node fields')
        if not isinstance(node['id'], str) or not node['id'] or node['id'] in seen:
            raise ValueError('Constraint IDs must be unique nonempty strings')
        if node['turn_id'] not in sources:
            raise ValueError('Unknown source turn')
        index, source = sources[node['turn_id']]
        if index < previous_index:
            raise ValueError('Constraint nodes must follow turn order')
        if not isinstance(node['quote'], str) or not node['quote'].strip() or node['quote'] not in source:
            raise ValueError(f"Constraint {node['id']} quote {node['quote']!r} must be an exact source span in {node['turn_id']}")
        kinds = node['kind'].split('|') if isinstance(node['kind'], str) else []
        if not kinds or any(kind not in ('target_attribute', 'spatial_relation', 'motion', 'progress')
                            for kind in kinds):
            raise ValueError('Unknown constraint kind')
        if node['frame'] not in ('world', 'speaker', 'object', 'none'):
            raise ValueError('Unknown coordinate frame')
        if not isinstance(node['supersedes'], list) or any(
                not isinstance(ident, str) or ident not in seen or seen[ident] >= index
                for ident in node['supersedes']):
            raise ValueError('Corrections must reference constraints from earlier turns')
        seen[node['id']] = index
        previous_index = index
    return value


def retrieve_memory(memory, temporal=True):
    superseded = {ident for node in memory['nodes'] for ident in node['supersedes']} if temporal else set()
    nodes = [dict(node, state='superseded' if node['id'] in superseded else 'retained')
             for node in memory['nodes']]
    if not temporal:
        nodes = [dict(node, supersedes=[]) for node in nodes]
    return dict(nodes=nodes, policy=(
        'Use retained constraints to distinguish the final destination and intermediate landmarks. '
        'Superseded constraints remain as provenance. Reported completed actions describe dialogue history. '
        'Preserve each speaker-relative frame and use observed RGB to resolve referents. '
        'These language claims provide constraints, not visual confirmation.'))
