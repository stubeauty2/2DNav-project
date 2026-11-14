"""Retrieve failed action outcomes under their observed execution conditions."""
import copy
import json
import math

from .history_agent import HistoryAgent


class ExecutionMemoryAgent(HistoryAgent):
    def __init__(self, *args, execution_memory=True, **kwargs):
        self.execution_memory_enabled = execution_memory
        self.failed_executions = {}
        super().__init__(*args, **kwargs)

    def event(self, kind, **details):
        if self.execution_memory_enabled and kind == 'invalid_action':
            action = {key: value for key, value in details['action'].items() if key != 'reason'}
            condition = dict(position_xy_m=list(self.position), heading_deg=self.heading)
            key = json.dumps(dict(condition=condition, action=action), sort_keys=True)
            previous = self.failed_executions.get(key)
            self.failed_executions[key] = dict(
                condition=condition, action=copy.deepcopy(action), outcome=details['error'],
                attempts=previous['attempts'] + 1 if previous else 1,
                last_request=self.model.cursor, last_round=self.round + 1)
        super().event(kind, **details)

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        if mode != 'decision' or not self.execution_memory_enabled:
            return context
        records = []
        for record in self.failed_executions.values():
            condition = record['condition']
            distance = math.dist(condition['position_xy_m'], self.position)
            heading_change = abs((condition['heading_deg'] - self.heading + 180) % 360 - 180)
            if distance < 1 and heading_change < 1:
                records.append(record)
        if records:
            recent = sorted(records, key=lambda record: record['last_request'], reverse=True)[:8]
            context['execution_memory'] = dict(
                failed_actions=copy.deepcopy(recent),
                instruction='These actions failed at the current position and heading. '
                            'Their attempt counts represent repeated failures, not new observations. '
                            'Choose a materially different valid action using the reported execution feedback '
                            'and currently delivered observations. An out-of-map offset may require a '
                            'shorter step or different direction. These failures establish action feasibility '
                            'at this pose only and do not identify or exclude the destination.')
        return context
