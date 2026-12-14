"""No CUDA, Python packages, external connections or model downloads needed."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import environment
import knowledge
import lianmo
import studio


def model_input(*extra):
    return lianmo.project(lianmo.parser().parse_args(["train", *extra]))


class Tokenizer:
    """Deterministic test double, with a header and suffix for every message."""
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_tensors=None):
        role_ids = {"system": 3, "user": 4, "assistant": 5}
        ids = [1]
        for m in messages:
            ids += [role_ids[m["role"]]] + [6 + ord(c) % 50 for c in m["content"]] + [2]
        if add_generation_prompt:
            ids += [5]
        if return_tensors == "pt":
            import torch
            return torch.tensor([ids])
        return ids

    def decode(self, ids, skip_special_tokens):
        return " ".join(str(i) for i in ids)


class SetupTests(unittest.TestCase):
    def test_nvidia_drivers(self):
        for version,channel in [("13.0","cu128"),("12.8","cu128"),("12.7","cu126"),
                                ("12.6","cu126"),("12.5","cu118"),("11.8","cu118")]:
            info=f"|  Driver Version: 573.00      CUDA Version: {version}   |"
            self.assertEqual(environment.choose_backend("auto",info,"Windows"), channel)
        for info in ("", "CUDA Version: 11.7", "CUDA Version: N/A"):
            with self.assertRaises(RuntimeError):
                environment.choose_backend("auto", info, "Windows")

    def test_manual_backend(self):
        self.assertEqual(environment.choose_backend("cpu","","Windows"),"cpu")
        self.assertEqual(environment.choose_backend("auto","","Darwin"),"mps")
        self.assertEqual(environment.choose_backend("cu128","","Linux"),"cu128")
        with self.assertRaises(ValueError):
            environment.choose_backend("mps","","Windows")

    def test_cuda_required(self):
        fake=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules,{"torch":fake}), self.assertRaisesRegex(RuntimeError,"CUDA"):
            environment.resolve_device("cuda")

    def test_channels_and_pins(self):
        calls=[]
        with patch.object(environment,"PYTHON",Path(sys.executable)), \
             patch.object(environment,"nvidia_info",return_value="CUDA Version: 12.8"), \
             patch("environment.platform.system",return_value="Windows"), \
             patch("environment.subprocess.run",side_effect=lambda args,**kw:calls.append(args)), \
             patch("sys.stdout",new=io.StringIO()):
            environment.setup("auto")
        self.assertIn("torch==2.7.1+cu128",calls[2])
        self.assertIn("https://download.pytorch.org/whl/cu128",calls[2])
        self.assertEqual(calls[-1][-3:],["check_environment.py","--device","cuda"])

    def test_local_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp)/"config.json"
            config.write_text("{}",encoding="utf-8")
            before = studio.local_sha256(temp)
            (Path(temp)/"README.md").write_text("memo",encoding="utf-8")
            self.assertEqual(before,studio.local_sha256(temp))
            config.write_text('{"different":true}',encoding="utf-8")
            self.assertNotEqual(before,studio.local_sha256(temp))
        with patch.dict(os.environ,LIANMO_MODEL_05=""), self.assertRaises(RuntimeError):
            studio.model_source({"model":studio.MODELS[0],"local_sha256":before})

    def test_model_source(self):
        mid=studio.MODELS[0]
        config={"model":mid,"revision":"abcdef"}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,LIANMO_MODEL_05=folder):
            with self.assertRaises(RuntimeError):
                studio.model_source(config)
            for name in ("config.json","model.safetensors"):
                (Path(folder)/name).touch()
            self.assertEqual(studio.model_source(config),(str(Path(folder).resolve()),{"local_files_only":True}))
        with patch.dict(os.environ,LIANMO_MODEL_05=""):
            self.assertEqual(studio.model_source(config),(mid,{"revision":"abcdef"}))


class DataTests(unittest.TestCase):
    def test_jsonl_roundtrip(self):
        project=model_input()
        rows=lianmo.read_jsonl(lianmo.ROOT/"examples/train.jsonl")
        self.assertEqual(len(rows),22)
        expected=[studio.messages(project["role"],e,True) for e in project["train"]]
        self.assertEqual([studio.messages(project["role"],e,True) for e in rows],expected)

    def test_smoke_config(self):
        args=lianmo.parser().parse_args(["smoke","--device","cuda","--epochs","6","--batch","2"])
        d=lianmo.project(args,smoke=True)
        self.assertEqual([len(d[k]) for k in ("train","valid","tests")],[2,1,1])
        self.assertEqual(d["config"],dict(device="cuda",model=studio.MODELS[0],rank=8,epochs=1,batch=1,lr=.0002))

    def test_jsonl_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"rows.jsonl"
            for line in ["null","{","{}",'{"messages":[{"role":"user","content":"hello"}]}']:
                p.write_text("\n"+line,encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"第 2 行"):
                    lianmo.read_jsonl(p)

    def test_split_integrity(self):
        for part in ("valid","tests"):
            d=model_input()
            d[part][0]["q"]=" "+d["train"][0]["q"]+"！"
            with self.assertRaisesRegex(ValueError,"重复"):
                studio.validate(d)

    def test_bad_samples(self):
        for k, value in [("prev",["odd"]),("prev",["q",4]),("a"," "),("q",None),("ctx",5)]:
            d=model_input()
            d["train"][0][k]=value
            with self.assertRaises(ValueError):
                studio.validate(d)

    def test_learning_rate(self):
        for bad in ("nan","0","1.0"):
            with self.assertRaises(ValueError):
                model_input("--lr",bad)

    def test_labels(self):
        e=dict(prev=["你好","你好呀"],ctx="四点",q="什么时候",a="下午四点")
        ids,labels=studio.build_tokens(Tokenizer(),"导师",e)
        self.assertEqual(labels[:-5],[-100]*(len(ids)-5))
        self.assertEqual(labels[-5:],ids[-5:])
        self.assertEqual(labels[-1],2)
        with self.assertRaisesRegex(ValueError,"768"):
            studio.build_tokens(Tokenizer(),"导师",{**e,"a":"字"*770})
        class WrongTemplate(Tokenizer):
            def apply_chat_template(self,*args,**kwargs):
                return [1,2] if kwargs["add_generation_prompt"] else [1,3,4]
        with self.assertRaisesRegex(ValueError,"模板"):
            studio.build_tokens(WrongTemplate(),"导师",e)

    def test_padding(self):
        pack=studio.collate([([1,8,3],[-100,8,3]),([1,2],[-100,2])],0)
        self.assertEqual(pack["input_ids"][1],[1,2,0])
        self.assertEqual(pack["labels"][1],[-100,2,-100])
        self.assertEqual(pack["attention_mask"][1],[1,1,0])

    def test_knowledge(self):
        q="回声小组下一次复盘安排在什么时候？"
        self.assertIn("周四",knowledge.context(q,lianmo.DATA))
        self.assertFalse(knowledge.context("电源容量",lianmo.DATA))
        with tempfile.TemporaryDirectory() as path:
            doc=Path(path)/"排期.md"
            for date in ("周六","周二"):
                doc.write_text("回声小组下一次复盘在"+date,encoding="utf-8")
                self.assertIn("[1] 排期｜回声小组下一次复盘在"+date,knowledge.context(q,path))

    def test_run_ids(self):
        with self.assertRaises(ValueError):
            studio.version("../runs")
        with tempfile.TemporaryDirectory() as folder, patch.object(studio,"RUNS",Path(folder)):
            for name,ts in [("q20260501-123456-ffffff",1),("q20260501-123456-000001",2)]:
                out=Path(folder)/name
                out.mkdir()
                studio.write(out/"version.json",dict(id=name,created=ts))
            self.assertEqual(studio.list_versions()[0]["created"],2)


if __name__ == "__main__":
    unittest.main()
