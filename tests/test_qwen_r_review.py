import numpy as np

from arena.qwen_r_review import REVIEW_RUBRIC, QwenRReview, answer_orders_disagree, calibrated_order_mean


class ByteTokenizer:
    bos_token_id = None

    def encode(self, text, *, add_special_tokens):
        return list(text.encode())


def test_second_pass_runs_only_when_restored_orders_disagree():
    for first, reviewed in (([[.7, .2, .1], [.2, .7, .1]], False),
                            ([[.7, .2, .1], [.7, .2, .1]], True)):
        calls = []
        review_scores = np.array([[.5, .2, .3], [.2, .5, .3]])

        def predict(batch):
            calls.append([bytes(tokens).decode() for tokens in batch])
            return first if len(calls) == 1 else review_scores

        judge = QwenRReview(ByteTokenizer(), predict, max_tokens=400, rubrics=("", REVIEW_RUBRIC))
        baseline, result, triggered = judge.predict_pair('["Question"]', '["Left"]', '["Right"]')
        assert triggered == reviewed
        assert len(calls) == (2 if reviewed else 1)
        np.testing.assert_allclose(baseline, calibrated_order_mean(np.array(first))[0])
        if reviewed:
            for text, second in zip(calls[0], calls[1], strict=True):
                assert second.replace("\n" + REVIEW_RUBRIC, "") == text
            np.testing.assert_allclose(result, (baseline + calibrated_order_mean(review_scores)[0]) / 2)
        else:
            np.testing.assert_array_equal(result, baseline)


def test_order_disagreement_and_probability_mapping_are_swap_equivariant():
    raw = np.array([[[.45, .45, .10], [.40, .40, .20]],
                    [[.36, .36, .28], [.40, .50, .10]],
                    [[.15, .30, .55], [.25, .25, .50]]])
    np.testing.assert_array_equal(answer_orders_disagree(raw), [False, True, False])
    np.testing.assert_array_equal(answer_orders_disagree(raw), answer_orders_disagree(raw[:, ::-1]))
    np.testing.assert_allclose(
        calibrated_order_mean(raw)[:, [1, 0, 2]],
        calibrated_order_mean(raw[:, ::-1]),
    )
