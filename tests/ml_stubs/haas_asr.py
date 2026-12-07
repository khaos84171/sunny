"""測試用的假 haas_asr（說明見 fake_asr_common.py）。"""
from fake_asr_common import Module, answer, check_installed, log

check_installed("haas", "haas_asr")


class Vocabulary:
    def __init__(self, words, alpha=2.0):
        self.words = dict(words)

    def __bool__(self):
        return bool(self.words)


def load_model(model, device="cuda", dtype="auto"):
    log(f"load haas {model} {device}")
    return Module("haas")


def transcribe(model, audios, batch_size=64, vocabulary=None, guard=True):
    log(f"haas transcribe n={len(audios)} vocabulary={vocabulary.words if vocabulary else None}")
    return [answer("haas", a) for a in audios]


def transcribe_longform(model, audio, batch_size=64, vocabulary=None, **kwargs):
    log(f"haas longform sec={len(audio) / 16000:g}")
    return answer("haas", audio)
