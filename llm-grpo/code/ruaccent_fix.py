# -*- coding: utf-8 -*-
"""Патчи ruaccent 1.5.8.3:

1. accent_model: ONNX-модель требует token_type_ids, которых не отдаёт
   CharTokenizer (сломано с onnxruntime>=1.20).
2. ВСЕ 4 ONNX-сессии ruaccent создаются с дефолтным пулом потоков
   (десятки spinning-потоков на сессию в 14-CPU контейнере) — заменяем на
   однопоточные с отключённым spinning, иначе акцентуация захлёбывается.
3. TOKENIZERS_PARALLELISM=false: rust-токенизайзеры не плодят rayon-потоки.
"""
import json
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _thin_session_options():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    try:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    except Exception:
        pass
    return so


def _thin_load(orig_load):
    def load(self, path, device="CPU"):
        orig_load(self, path, device)
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider"] if device == "CUDA" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(f"{path}/model.onnx", _thin_session_options(),
                                            providers=prov)
    return load


def patch_ruaccent_onnx():
    try:
        import numpy as np
        import onnxruntime as ort
        from ruaccent.accent_model import AccentModel
        from ruaccent.char_tokenizer import CharTokenizer

        def load(self, path, device="CPU"):
            prov = ["CUDAExecutionProvider"] if device == "CUDA" else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(f"{path}/model.onnx", _thin_session_options(),
                                                providers=prov)
            with open(f"{path}/config.json") as f:
                self.id2label = json.load(f)["id2label"]
            self.tokenizer = CharTokenizer.from_pretrained(path)

        def put_accent(self, word):
            lower_word = word.lower()
            inputs = self.tokenizer(lower_word, return_tensors="np")
            inputs = {k: v.astype(np.int64) for k, v in inputs.items()}
            need = {i.name for i in self.session.get_inputs()}
            if "token_type_ids" in need and "token_type_ids" not in inputs:
                inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"])
            outputs = self.session.run(None, inputs)
            output_names = {o.name: idx for idx, o in enumerate(self.session.get_outputs())}
            logits = outputs[output_names["logits"]]
            probs = np.exp(logits - logits.max(-1, keepdims=True))
            probs = probs / probs.sum(-1, keepdims=True)
            scores = np.max(probs, axis=-1)[0]
            labels = np.argmax(logits, axis=-1)[0]
            pred = [{"label": self.id2label[str(l)], "score": float(s)}
                    for l, s in zip(labels, scores)]
            return self.render_stress(word, pred)

        AccentModel.load = load
        AccentModel.put_accent = put_accent

        # тонкие сессии для остальных трёх ONNX-моделей ruaccent
        import ruaccent.omograph_model as om
        import ruaccent.stress_usage_model as su
        import ruaccent.yo_homograph_model as yo
        om.OmographModel.load = _thin_load(om.OmographModel.load)
        su.StressUsagePredictorModel.load = _thin_load(su.StressUsagePredictorModel.load)
        yo.YoHomographModel.load = _thin_load(yo.YoHomographModel.load)
    except Exception as e:
        print("ruaccent patch skipped:", e)
