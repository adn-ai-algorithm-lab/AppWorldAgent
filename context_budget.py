"""Bound prompt size by dropping oldest complete exchanges, then old text prefixes."""
from copy import deepcopy
import json
from pathlib import Path

DEFAULT_CONTEXT_SIZE = 130084
DEFAULT_CONTEXT_MARGIN = 1024
DEFAULT_COMPLETION_TOKENS = 8192


class ContextBudgetError(ValueError):
    pass


class ContextBudget:
    def __init__(self, config):
        self.size = config.get('context_size', DEFAULT_CONTEXT_SIZE)
        self.margin = config.get('context_margin', DEFAULT_CONTEXT_MARGIN)
        self.tokenizer = None
        self.method = 'conservative_utf8_bytes'
        self.warned = False
        path = config.get('context_tokenizer')
        if path:
            path = Path(path).expanduser().resolve()
            if not path.is_dir():
                raise ContextBudgetError('--context-tokenizer must be an existing local tokenizer directory')
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                                               trust_remote_code=False)
            except Exception as exc:
                raise ContextBudgetError(f'Cannot load local context tokenizer: {type(exc).__name__}: {exc}') from exc
            self.method = 'local_chat_template'

    def count(self, messages, tools, thinking):
        if self.tokenizer is not None:
            try:
                options = dict(tokenize=True, add_generation_prompt=True, enable_thinking=thinking)
                if tools:
                    options['tools'] = tools
                tokens = self.tokenizer.apply_chat_template(messages, **options)
                if isinstance(tokens, dict):
                    tokens = tokens['input_ids']
                return len(tokens)
            except Exception as exc:
                raise ContextBudgetError('Local tokenizer cannot render this message/tool format: '
                                         f'{type(exc).__name__}: {exc}') from exc
        # Deliberately conservative for text-only byte-level tokenizers. Count
        # JSON-escaped strings and extra framing, not a misleading chars/4 guess.
        encoded = json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False).encode('utf-8')
        return len(encoded) + 64*len(messages) + 64

    @staticmethod
    def boundaries(messages):
        # Keep all leading system/developer instructions and the initial task.
        pinned = 0
        while pinned < len(messages) and messages[pinned].get('role') in ('system', 'developer'):
            pinned += 1
        if pinned < len(messages) and messages[pinned].get('role') == 'user':
            pinned += 1
        groups = []
        i = pinned
        while i < len(messages):
            start = i
            i += 1
            if messages[start].get('role') == 'assistant' and messages[start].get('tool_calls'):
                while i < len(messages) and messages[i].get('role') == 'tool':
                    i += 1
            elif messages[start].get('role') == 'tool':
                raise ContextBudgetError('Refusing to send an orphan tool result in context')
            groups.append((start, i))
        return pinned, groups

    def fit(self, messages, tools, completion_tokens, thinking, budget_override=None, protect_last_content=False):
        budget = self.size - self.margin - completion_tokens
        if budget_override is not None:
            budget = min(budget, budget_override)
        if budget <= 0:
            raise ContextBudgetError('Context size must exceed output allowance plus context margin')
        kept = deepcopy(messages)
        before = self.count(kept, tools, thinking)
        removed_messages = removed_groups = removed_chars = 0
        while self.count(kept, tools, thinking) > budget:
            pinned, groups = self.boundaries(kept)
            if len(groups) > 1:
                start, end = groups[0]
                removed_messages += end-start
                removed_groups += 1
                del kept[start:end]
                continue
            # A single recent observation/proposal can itself be oversized.
            # Never cut tool-call IDs, function names, or JSON arguments.
            candidates = [i for i in range(pinned, len(kept))
                if isinstance(kept[i].get('content'), str) and kept[i]['content']
                and not kept[i].get('tool_calls') and not (protect_last_content and i==len(kept)-1)]
            if not candidates:
                raise ContextBudgetError('Pinned task/instructions or tool-call structure alone exceed the context budget')
            index = candidates[0]
            text = kept[index]['content']
            marker = '[Earlier text removed to fit context]\n'
            # Find a fitting suffix at Unicode character boundaries.
            low, high = 1, len(text)
            best = None
            while low <= high:
                cut = (low+high)//2
                kept[index]['content'] = marker+text[cut:] if cut < len(text) else ''
                if self.count(kept, tools, thinking) <= budget:
                    best = cut
                    high = cut-1
                else:
                    low = cut+1
            if best is None:
                kept[index]['content'] = ''
                removed_chars += len(text)
            else:
                kept[index]['content'] = marker+text[best:] if best < len(text) else ''
                removed_chars += best
        event = {'count_method': self.method, 'context_size': self.size, 'context_margin': self.margin,
            'completion_allowance': completion_tokens, 'input_budget': budget,
            'input_count_before': before, 'input_count_after': self.count(kept, tools, thinking),
            'removed_messages': removed_messages, 'removed_groups': removed_groups,
            'removed_content_chars': removed_chars}
        return kept, event
