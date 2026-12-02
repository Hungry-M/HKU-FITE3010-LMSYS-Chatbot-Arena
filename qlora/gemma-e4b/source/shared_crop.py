"""Render both answer orders from the original encoder's shared text spans."""

from itertools import zip_longest

from arena.llm_f0 import PackedPreference, PreferenceEncoder, _head_tail, _render, _turns


class SharedCropEncoder(PreferenceEncoder):
    def encode_pair(self, prompt, a, b, label):
        turns = list(zip_longest(_turns(prompt), _turns(a), _turns(b), fillvalue=""))
        if not turns or label not in (0, 1, 2):
            raise ValueError("A preference row needs turns and an A/B/tie label")

        # Preserve the original suffix selection and character-budget search.
        # The rendered order affects neither fit test nor the retained spans.
        start = 0
        while start < len(turns) - 1 and not self._fits(turns[start:]):
            start += 1
        kept = turns[start:]
        truncated = start > 0
        if not self._fits(kept):
            question, answer_a, answer_b = kept[0]
            lo, hi = 0, max(len(question) * 5, len(answer_a) * 3, len(answer_b) * 3)
            kept = [("", "", "")]
            while lo <= hi:
                budget = (lo + hi) // 2
                candidate = [(
                    _head_tail(question, budget // 5),
                    _head_tail(answer_a, 2 * budget // 5),
                    _head_tail(answer_b, 2 * budget // 5),
                )]
                if self._fits(candidate):
                    kept = candidate
                    lo = budget + 1
                else:
                    hi = budget - 1
            truncated = True

        ab = self._token_ids(self.tokenizer, _render(kept))
        ba = self._token_ids(self.tokenizer, _render(kept, swap=True))
        if not 0 < len(ab) <= self.max_tokens or not 0 < len(ba) <= self.max_tokens:
            raise ValueError("The shared input template exceeds the token limit")
        return (
            PackedPreference(ab, label, truncated, len(kept)),
            PackedPreference(ba, 1 - label if label != 2 else label, truncated, len(kept)),
        )
