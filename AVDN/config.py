"""Public runtime defaults. Credentials are read only from process environment."""
import os
MODEL = 'qwen3.7-flash'
ENABLE_THINKING = False
MAX_ROUNDS = 12
MAX_TOOLS_PER_ROUND = 2
MAX_REQUESTS = 48
MAX_OUTPUT_TOKENS = 2048
# User removed the spending cap on 2026-10-14; accounting remains enabled.
BUDGET_CNY = None
SAM3_URL = os.getenv('SAM3_URL') or os.getenv('VISION_TOOL_URL')
DINO_URL = os.getenv('DINO_URL')
LOCATE_ANYTHING_URL = os.getenv('LOCATE_ANYTHING_URL')

# Frozen history experiments use these mode names in saved manifests.
EVIDENCE_BASE_MODES = (
    'off', 'full', 'no_association', 'no_conditional_negative', 'no_proposals',
    'active', 'consensus', 'visual', 'visual_evidence', 'visual_alternatives',
    'alternatives_no_write', 'visual_independent', 'independent_no_write',
    'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated',
)
EVIDENCE_MODE_ALIASES = {
    'deferred_instruction': 'instruction_graph',
    'adaptive_instruction': 'instruction_graph',
    'history_independent': 'independent_no_write',
    'review_instruction': 'instruction_graph',
    'review_evidence': 'history_evidence',
    'review_decision_only': 'history_evidence',
    'review_independent': 'independent_no_write',
}
EVIDENCE_MODES = (*EVIDENCE_BASE_MODES, *EVIDENCE_MODE_ALIASES)
