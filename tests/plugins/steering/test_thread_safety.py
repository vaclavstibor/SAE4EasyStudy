"""Thread safety of the phrase-embedding cache under gthread workers (APP_ISSUES A-24). Portable: numpy only."""
import threading

import numpy as np

from server.plugins.steering.recommendation import latent_steering as ls


class _Grounder:
    _embed = ls.TextGrounder._embed

    def __init__(self):
        self._embedded = {}
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return np.full(4, float(len(text)), dtype=np.float32)


def test_concurrent_embed_never_raises_and_returns_the_right_vector():
    g, errors = _Grounder(), []

    def work(t):
        try:
            for i in range(400):  # > 256 distinct texts: the cache is cleared while others read
                text = f"phrase {t}-{i}"
                assert float(g._embed(text)[0]) == float(len(text))
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert not errors, errors[:3]
    assert len(g._embedded) <= 257
