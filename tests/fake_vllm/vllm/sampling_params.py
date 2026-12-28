class RepetitionDetectionParams:
    def __init__(self, max_pattern_size=0, min_pattern_size=0, min_count=0):
        assert 0 <= min_pattern_size <= max_pattern_size and (not max_pattern_size or min_count >= 2)


class SamplingParams:
    def __init__(self, n=1, temperature=1.0, top_p=1.0, top_k=0, seed=None, max_tokens=16, repetition_detection=None):
        assert max_tokens <= 1024
        self.n, self.seed = n, seed
