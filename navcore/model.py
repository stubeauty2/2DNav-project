"""Model-facing navigation requests, durable journal and exact-prefix replay."""

import base64
import hashlib
import json
from pathlib import Path

from navcore.runtime import MAX_OUTPUT_TOKENS

from .io import digest, load_json, save_json
from .runtime import Halt, model_context, replay_prefix


def fold_review_evidence(action):
    """Preserve the reviewer's explanatory text in the existing reason field."""
    if not isinstance(action.get('reason'), str):
        return action
    keys = ('support', 'contradiction', 'unobservable', 'unresolved_alternatives')
    fields = [key for key in keys if key in action]
    if not fields:
        return action
    result = action.copy()
    reasons = [result['reason']]
    for key in fields:
        value = result.pop(key)
        if value is None or value == []:
            continue
        if not isinstance(value, str):
            raise ValueError('Review evidence fields must be text')
        reasons.append(key + ': ' + value)
    result['reason'] = '\n'.join(reasons)
    return result


class NavigationModel:
    halt = Halt
    think_in_review = True
    replay_prefix = staticmethod(replay_prefix)

    def __init__(
        self,
        directory,
        model,
        key,
        *,
        max_requests,
        url,
        decision_prompt,
        review_prompt,
        decision_model=None,
        enable_thinking=False,
        thinking_budget=1024,
        prefix_directory=None,
        request_timeout=90,
        connect_timeout=None,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model, self.key, self.url = model, key, url
        self.timeouts = dict(timeout=request_timeout)
        if connect_timeout is not None:
            self.timeouts['connect_timeout'] = connect_timeout
        self.max_requests = max_requests
        self.enable_thinking = bool(enable_thinking)
        if self.enable_thinking and (
            isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or thinking_budget <= 0
        ):
            raise ValueError('thinking_budget must be a positive integer')
        self.thinking_budget = thinking_budget if self.enable_thinking else 0
        self.decision_model = decision_model or model
        self.cursor = 0
        self.successful_views = set()
        self.decision_prompt = decision_prompt
        self.review_prompt = review_prompt
        self.prefix_directory = Path(prefix_directory) if prefix_directory else None
        self.prefix_active = (
            self.prefix_directory is not None and not (self.directory / 'prefix_divergence.json').exists()
        )

    def request(self, context, views):
        if self.cursor >= self.max_requests:
            raise self.halt('model_request_limit')
        decision_modes = ('decision', 'target_evidence', 'history_referent_vote')
        request_model = self.decision_model if context.get('mode') in decision_modes else self.model
        thinking = self.enable_thinking and (self.think_in_review or context.get('mode') != 'review')
        thinking_budget = self.thinking_budget if thinking else 0
        safe = model_context(dict(context, views=[self.safe_view(v) for v in views]))
        if context.get('mode') == 'review':
            # Preserve full navigation memory in traces/decisions; review the current
            # object without anchoring on earlier guesses about different candidates.
            safe['memory'] = {'confirmed_auxiliary': safe.get('memory', {}).get('confirmed_auxiliary', [])}
        system = self.review_prompt if context.get('mode') == 'review' else self.decision_prompt
        if context.get('mode') == 'target_evidence':
            from .target_evidence import SYSTEM
            system = SYSTEM
        if context.get('mode') == 'history_referent_vote':
            from navcore.history_registration import VOTE_SYSTEM
            system = VOTE_SYSTEM
        if context.get('mode') == 'instruction_memory':
            from navcore.evidence_policy import SYSTEM as MEMORY_SYSTEM

            system = MEMORY_SYSTEM
        if context.get('mode') == 'review' and context.get('alternative_candidate_contract'):
            system += (
                '\nAlso return an alternatives array with zero to two nearby visible candidate objects '
                'that could better match the instruction. Each item must contain view_id, bbox in '
                '[0,1000] coordinates, and reason explaining its visible distinguishing relationship '
                'to the current proposal. Use only the supplied camera views. Use [] when no '
                'specific alternative is visible. Keep the verdict about the CURRENT proposal. '
                'Alternatives are unverified hypotheses requiring their own later review.'
            )
        assets = [
            dict(
                view_id=v['view_id'],
                image_path=v['image_path'],
                sha256=hashlib.sha256(Path(v['image_path']).read_bytes()).hexdigest(),
            )
            for v in views
        ]
        signature = digest(
            dict(
                system=system,
                context=safe,
                assets=assets,
                model=request_model,
                request_format='labelled-views-v6-json-object',
                temperature=0,
                enable_thinking=thinking,
                thinking_budget=thinking_budget,
                response_format={'type': 'json_object'},
            )
        )
        path = self.directory / f'{self.cursor:03d}.json'
        self.cursor += 1
        if path.exists():
            record = load_json(path)
            if record['signature'] != signature:
                raise self.halt('resume_input_mismatch')
            if record['status'] == 'pending':
                raise self.halt('uncertain_request_pending')
            if record['status'] == 'ok':
                self.successful_views.update(v['view_id'] for v in views)
            return record
        if self.prefix_active:
            record = self.replay_prefix(
                self,
                path,
                signature,
                safe,
                assets,
                request_model,
                system,
                thinking,
                thinking_budget,
                MAX_OUTPUT_TOKENS,
                digest,
                save_json,
            )
            if record is not None:
                return record
        content = [dict(type='text', text=json.dumps(safe, ensure_ascii=False))]
        for index, view in enumerate(views, 1):
            label = dict(
                image_number=index,
                view_id=view['view_id'],
                purpose=view['source'],
                image_coordinates='[0,1000]; x right, y down',
                image_up_heading_deg=self.safe_view(view)['image_up_heading_deg'],
                parent_view_id=view.get('parent_id'),
                annotation=view.get('annotation'),
            )
            if context.get('candidate'):
                candidate = context['candidate']
                projection = candidate.get('projection_in_review', {})
                if projection.get('view_id') == view['view_id']:
                    label['current_unconfirmed_proposal_bbox'] = projection['bbox']
                elif candidate.get('view_id') == view['view_id']:
                    label['current_unconfirmed_proposal_bbox'] = candidate['bbox']
            content.append(dict(type='text', text='The NEXT image is ' + json.dumps(label)))
            content.append(
                dict(
                    type='image_url',
                    image_url=dict(
                        url='data:image/png;base64,'
                        + base64.b64encode(Path(view['image_path']).read_bytes()).decode()
                    ),
                )
            )
        messages = [dict(role='system', content=system), dict(role='user', content=content)]
        record = dict(
            signature=signature,
            status='pending',
            model=request_model,
            system_prompt=system,
            enable_thinking=thinking,
            thinking_budget=thinking_budget,
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0,
            response_format={'type': 'json_object'},
            request_format='labelled-views-v6-json-object',
            context=safe,
            assets=assets,
        )
        save_json(path, record)
        try:
            response = self.transport(
                self.url,
                request_model,
                self.key,
                messages,
                **self.timeouts,
                enable_thinking=thinking,
                thinking_budget=thinking_budget,
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=0,
                response_format={'type': 'json_object'},
            )
            record.update(response=response, status='ok' if response['status'] == 200 else 'api_error')
        except Exception as exc:
            record.update(status='api_error', error=type(exc).__name__)
        save_json(path, record)
        if record['status'] == 'ok':
            self.successful_views.update(v['view_id'] for v in views)
        return record
