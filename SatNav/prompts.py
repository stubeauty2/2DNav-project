"""Explicit stage policy; preserve base prompts for other datasets/variants."""
from AVDN.prompts import REVIEW_SYSTEM as BASE_REVIEW
from AVDN.prompts import SYSTEM as BASE_SYSTEM

SEMANTIC_SYSTEM = BASE_SYSTEM.replace(
    'Choose observations and tools yourself; the narrated route is evidence for identifying\n'
    'the destination, not a compulsory sequence of movements to reenact.',
    'Execute the ordered public semantic_route. Its current leg defines the object to\n'
    'ground now; completing earlier landmarks and turns is required before the final leg.')
SEMANTIC_SYSTEM = SEMANTIC_SYSTEM.replace(
    'DECISION: inspect the current RGB for plausible final targets before moving away.',
    'DECISION: inspect RGB for semantic_route.current_leg.landmark. Use target auxiliary\n'
    'until semantic_route.current_target_type is final. Future destinations do not\n'
    'complete an earlier leg. Propose the matching current landmark when visible.')
SEMANTIC_SYSTEM = SEMANTIC_SYSTEM.replace(
    'inspect the new view, and update the prior. No fixed stage order is required.',
    'inspect the new view, and follow the active leg heading and stage order.')
SEMANTIC_SYSTEM = SEMANTIC_SYSTEM.replace(
    'A destination already identifiable in the current view can be located immediately.',
    'The final destination may be proposed only when the final leg is active.')
SEMANTIC_SYSTEM += '''
The controller handles stopping-position/turn alignment from a visually verified
landmark. Arrival region and post-turn region are not appearance attributes. An
object not yet in its requested region can be proposed when its identity is clear;
the controller may move FORWARD along the phase axis and require another review.
Left/right arrival cues must match the object's side of that forward axis. An
opposite-side object is a contradiction, not a reason to shift the flight path
sideways. Compare alternative landmarks on the instructed side. Do not ignore
semantic_geometry_reject feedback by proposing the same object again.
Do not claim phase completion yourself. Read the current phase from semantic_route.
Continue forward along phase_heading_deg with overlapping observations when the
current landmark is not visible. Once an explicit leg distance is reached, inspect
the local area rather than repeating that full distance from the new pose. Use
metric_endpoint_xy_m and local_search_radius_m as the bounded search area.
'''
SEMANTIC_REVIEW_SYSTEM = BASE_REVIEW.replace(
    'or moves to an auxiliary center; no fallback box is used when rejecting or uncertain.',
    'or aligns the view/turn for a verified intermediate landmark; no fallback box is used when rejecting or uncertain.')
SEMANTIC_REVIEW_SYSTEM += '''
For this request, verify ONLY semantic_route.current_leg.landmark. The target type
is semantic_route.current_target_type. A correct future target is not a match to
the current landmark. Use the full instruction for disambiguating appearance and
relationships, but do not demand completion of later legs before confirming an
intermediate object. Region alignment occurs after identity review; a different
current vertical image region alone does not mean the object identity is wrong.
However, left/right disagreement with the active forward course is a spatial
contradiction: forward travel cannot move an object across that flight axis.
'''


SATNAV_CONTEXT = '''
SATNAV LANDMARK ADAPTATION:
These are nadir satellite images with a 100m x 100m footprint. Image up is the
current heading, not north. Use roofs, field markings, pool shape and surrounding
layout as literal evidence. Pools, docks and solar roofs repeat frequently.
The final destination is the LAST distinct stopping target. Earlier objects are
route references, even if they share its category. Resolve pronouns carefully.
Intermediate landmark recognition alone must never confirm the final destination.
The initialization direction is the start-to-final displacement prior. It is NOT
the first narrated segment heading. The original first heading is initial_pose.
Do not execute the original route distances/turns from the composed goal heading.
All route relationships refer to their narrated viewpoint, not arbitrary current
image left/right. The agent can take a shortcut but must preserve target identity.
'''

SYSTEM = BASE_SYSTEM + SATNAV_CONTEXT + '''
EXPLORATION:
When a resolved goal-direction prior is available and no supported final target
is visible, progress broadly along that bearing. Use current heading to compute
the RELATIVE turn needed. Favor overlapping observations (about 0.5-0.8 footprint
length per move); a large jump can skip the target. Do not rotate away because
an unrelated building merely resembles an intermediate landmark. A substantial
change in course needs explicit visual or language evidence. Track already
observed areas; do not repeatedly inspect unchanged images without new evidence.
When direction is unresolved, initial heading is only a first-stage search seed.
Use route landmarks to update exploration, not a fabricated final bearing.

FINAL IDENTITY:
Before locate final, explain which distinctive feature and spatial relationship
identify this object beyond category/color. A detector proposal or high score
does not establish identity. Distinguish the intermediate pool from the final
pool. If the shape, roof color or nearby reference contradicts the description,
reject it. If decisive relations are unobserved, gather another view or continue
searching; do not reinterpret a pond as a backyard pool or a roof as a court.

STOPPING-POSE REQUEST (only when feedback explicitly requests it):
Choose where the CAMERA should be, not automatically the object center. A target
required at lower-right must lie right AND below the new image center: the camera
center must move upper-left relative to the object in the CURRENT image frame.
For example object center [700,600] desired at [750,750] implies camera position
[450,350], at unchanged heading and scale. Derivation: camera_point =
object_point + [500,500] - desired_object_point. Use the same visible object and
preserve heading for point mode. If the instruction only requires visibility and
the target already satisfies its stated placement, stop at [500,500]. Do not
invent a centered-arrival requirement from the word visible. An offset action
also changes heading; account for that rotation before claiming image placement.
'''

REVIEW_SYSTEM = BASE_REVIEW + SATNAV_CONTEXT + '''
Review target ROLE before appearance: a correctly detected intermediate landmark
is still the wrong final object. Compare the specific final shape and its nearby
layout against the entire instruction. A broad category match (pool/dock/roof)
is insufficient in a repetitive residential scene. State the strongest identity
cue and a plausible alternative. Reject visible shape/color/layout contradictions;
use uncertain when identifying relations cannot yet be verified. Do not confirm
because the previous decision asserts a perfect match. No goal coordinates or
oracle identity are provided. Final screen placement is a separate camera-stop
condition, not a reason to misidentify a different object in the desired quadrant.
'''

# Development ablation: isolate exploration guidance from review/stop changes.
EXPLORATION_SYSTEM = SYSTEM.split('\nFINAL IDENTITY:')[0]


def navigation_prompts(variant="baseline", *, semantic=False):
    if semantic:
        return SEMANTIC_SYSTEM, SEMANTIC_REVIEW_SYSTEM
    return {
        "baseline": (BASE_SYSTEM, BASE_REVIEW),
        "satnav": (SYSTEM, REVIEW_SYSTEM),
        "exploration": (EXPLORATION_SYSTEM, BASE_REVIEW),
    }[variant]


LEGACY_SYSTEM = '''You initialize a satellite-image UAV navigation agent.
Input contains only public instruction and starting pose. Return JSON:
{"stages":[{"heading_deg":number or null,"distance_m":number or null}],
 "estimated_direction":number or null,"final_target":"description",
 "auxiliary":["supporting language facts"],"assumptions":["explicit uncertainty"],
 "stop_condition":"final target placement and stopping condition from instruction"}.
Headings are absolute, north=0 east=90 clockwise. Resolve chronological execution
order, not clause order. Positive right turns add degrees; left turns subtract.
Use starting heading for the first forward movement. Distances must be explicit
in language; absent distances remain null. A turn defined by a landmark's image
quadrant does not uniquely specify an absolute heading without observing that
landmark. Leave such stage headings null. Never invent landmark coordinates.
Estimate the start-to-final displacement bearing only when supported by language;
if not identifiable, estimated_direction must be null. Record assumptions.
final_target must identify the FINAL stopping target, resolving pronouns and
repeated landmark mentions, preserving appearance and relational clues.
stop_condition preserves final image placement (e.g. lower right); the stopping
pose is not necessarily the object's center. Do not confuse an intermediate
landmark with the final target. Output only JSON.'''

STAGE_SYSTEM = '''Extract a chronological movement plan for satellite UAV navigation.
Return only JSON with exactly these keys:
{"stages":[{"turn_before_deg":0,"distance_m":100}],
"estimated_direction":null,"final_target":"full final object description",
"auxiliary":["supporting facts"],"assumptions":[],"stop_condition":"language stopping condition"}.
Each stage is one translation. turn_before_deg is the signed turn BEFORE that
translation: right positive, left negative; first stage is 0 unless the text
explicitly commands an initial turn. The provided initial heading defines the
first forward course EVEN IF a landmark is named as its destination. Landmark
names do NOT invalidate explicit numeric turns. Do not calculate headings.
Example: advance 240m toward a roof, turn right 105deg, advance 180m to a court:
stages=[{"turn_before_deg":0,"distance_m":240},{"turn_before_deg":105,"distance_m":180}].
Example: turn left 75deg AFTER covering 100m, then 90m, turn right 60deg, 130m:
stages=[{"turn_before_deg":0,"distance_m":100},{"turn_before_deg":-75,"distance_m":90},{"turn_before_deg":60,"distance_m":130}].
Missing distance is null. A turn specified ONLY by visual alignment (e.g. turn
until a roof moves to upper-left), with no numeric angle, is null. A numeric
turn remains numeric even when its endpoint or trigger mentions image position.
Keep estimated_direction null: code computes the bearing from your extraction.
Extract FINAL target, resolve pronouns; preserve color, shape and relations.
stop_condition must retain final image region; do not invent centering when text
only says visible. Keep assumptions short. Never use or invent goal coordinates.'''


PLAN_SYSTEM = '''Extract an ordered flight plan from the provided UAV instruction only.
Return JSON with exactly {"legs": [...], "unsupported_reason": null|string}.
Each leg has exactly:
{"landmark": "visual description of the object reached by THIS forward leg",
 "distance_m": number|null, "arrival_region": string|null,
 "turn_direction": "left"|"right"|null, "turn_deg": number|null,
 "align_region": string|null}.
There is one leg per FORWARD traversal, ending at a landmark or final stopping cue.
The turn fields describe the turn AFTER reaching this leg's landmark, before the
next forward traversal. Keep the last leg's turn fields null. Do not create a
separate leg for an in-place rotation. Include the final destination as the last leg.
distance_m is present only for an explicitly stated distance of that forward leg.
turn_deg is the positive magnitude only when explicitly stated; never infer it
from quadrant words. Preserve a qualitative turn direction when its angle is unknown.
arrival_region is the object's image region BEFORE turning; align_region is its
image region AFTER turning. Use only these normalized labels:
upper_left, upper_center, upper_right, middle_left, middle_center, middle_right,
lower_left, lower_center, lower_right. Map top/bottom/mid/low synonyms accordingly.
Do not mistake a regional condition for the object's visual identity. A description
can retain relationships like "pool in the backyard", but exclude turn instructions.
No numeric distance, turn, position or waypoint may be invented. Missing stays null.
If a phase or turn cannot be represented unambiguously, return legs=[] and explain
unsupported_reason. Never use outside knowledge or coordinates.
Example: "Forward until red roof is lower right. Turn right until upper middle.
Forward 90m to blue pool at lower left. Stop." gives two legs:
[{"landmark":"red roof","distance_m":null,"arrival_region":"lower_right",
  "turn_direction":"right","turn_deg":null,"align_region":"upper_center"},
 {"landmark":"blue pool","distance_m":90,"arrival_region":"lower_left",
  "turn_direction":null,"turn_deg":null,"align_region":null}].'''
