"""Offline tests. No model downloads, remote calls or user data."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from generate import plan
from workflow import Monitor
from local_qwen import locate
from pipeline import Project, evaluate, rank, outcome, dump, read, jsonlines, safe_path, scan
from vision import read_rgb, tensor, regions, weights


class FakeNet:
    def extract(self, path):
        val = read_rgb(path).getpixel((0,0))[0]/255
        return np.full((3,768), val), []

    def differences(self, q, g):
        return np.abs(q[None,:,0]-g[:,:,0])


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Project(self.tmp.name, log=lambda x: None)
        self.p.net = FakeNet()
        self.root = self.p.root
        self.file("input/甲/a.png", 10)
        self.file("input/乙/b.png", 200)
        self.p.build()

    def file(self, name, red, g=0):
        path = self.root/name
        path.parent.mkdir(exist_ok=True,parents=True)
        Image.new("RGB",(16,16),(red,g,0)).save(path)
        return path

    def validation(self):
        for i in range(5):
            self.file(f"validation/甲/{i}.png",11,i)
            self.file(f"validation/乙/{i}.png",199,i)
        self.file("validation/__unknown__/other.png",110)

    def test_calibration_and_auto(self):
        self.file("incoming/甲/a.png",12)
        with self.assertRaises(ValueError):
            self.p.audit(True)
        self.validation()
        fit = self.p.calibrate()
        self.assertTrue(fit["ready"])
        self.assertEqual(fit["known"],10)
        self.assertEqual(self.p.audit(True)["rows"][0]["decision"],"accepted")
        self.file("validation/甲/new.png", 13)
        with self.assertRaises(ValueError):
            self.p.audit(True)

    def test_duplicate_unseen_wrong(self):
        self.file("incoming/甲/ref.png",10)
        self.file("incoming/甲/wrong.png",199)
        self.file("incoming/无/a.png",201)
        self.file("incoming/甲/test.png",14)
        self.file("validation/甲/test.png",14)
        rows={r["path"].split("/")[-1]:r["decision"] for r in self.p.audit()["rows"]}
        self.assertEqual(rows,dict(zip(["ref.png","wrong.png","a.png","test.png"],
                                       ["blocked","rejected","blocked","blocked"])))

    def test_persistence_and_immutable_export(self):
        self.file("incoming/甲/图.png",12)
        d = self.p.audit()
        self.assertEqual(d["rows"][0]["decision"],"review")
        self.p.decide(d["batch"],0,"accepted")
        self.assertEqual(self.p.audit()["rows"][0]["manual"],"accepted")
        folder = self.root/"dataset"
        label = next(jsonlines(folder/"labels.jsonl"))
        self.assertEqual(label["character_id"],"甲")
        self.assertTrue((folder/label["file"]).is_file())
        self.file("incoming/甲/图.png",20)
        with self.assertRaises(ValueError):
            self.p.publish(self.p.audit()["rows"][0] | {"sha":"0"*64,"manual":"accepted"})
        self.assertNotIn("manual",self.p.audit()["rows"][0])

    def test_rank_per_operator_and_flags(self):
        rr = rank(np.array([[.1]*3,[.12]*3,[.3]*3]),
                  [dict(id=k,path=str(i)) for i,k in enumerate("AAB")],"均衡")
        self.assertEqual(len(rr),2)
        rule = dict(max_distance=.2,min_margin=.1)
        self.assertEqual(outcome(rr,"A",["遮挡"],rule,True)["decision"],"review")
        self.assertEqual(outcome(rr[:1],"A",[],rule,True)["decision"],"review")
        self.assertEqual(outcome(rr,"B",[],rule,True)["decision"],"rejected")

    def test_bad_reference_paths(self):
        with self.assertRaises(ValueError):
            safe_path(self.root, "../foo")
        self.file("input/甲/b.png",200)
        with self.assertRaises(ValueError):
            self.p.build()
        with self.assertRaises(ValueError):
            self.p.checked_gallery()

    def test_workflow_with_local_stub(self):
        class LocalStub:
            signature="dry-run"
            def __init__(stub,project,*args):
                stub.project=project
            def __enter__(stub):return stub
            def __exit__(stub,*a):pass
            def render(stub,t):
                return self.file("incoming/"+t["output"],11 if t["character_id"]=="甲" else 201)
        m=Monitor()
        settings={"model":"lite","job":"workflow","count":1}
        m.start(settings)
        with patch("workflow.LocalQwen",LocalStub):
            m.execute(self.p,settings)
        self.assertEqual(m.done,2)
        rows=list(jsonlines(self.p.root/"dataset"/"labels.jsonl"))
        self.assertEqual({r["character_id"] for r in rows},{"甲","乙"})
        for r in rows:
            with Image.open(self.p.root/"dataset"/r["file"]) as image:
                self.assertEqual(image.size,(1024,1024))
        self.assertGreater(len(locate(self.root)[2]),0)

    def test_live_rejection(self):
        from app import Console
        from pipeline import final_status
        c=Console()
        c.active_project=self.p
        def stream():
            for name,val in [("甲",11),("乙",201)]:
                rel=name+"/test.png"
                yield name,rel,self.file("incoming/"+rel,val)
                if name=="甲":
                    from concurrent.futures import ThreadPoolExecutor
                    self.assertEqual(final_status(self.p.live_report["rows"][0]),"accepted")
                    with ThreadPoolExecutor(1) as worker:
                        request=dict(job="decide",batch=self.p.live_report["batch"],index=0,value="rejected")
                        worker.submit(c.post,request).result(timeout=5)
        doc=self.p.audit(auto=True,stream=stream(),total=2)
        self.assertEqual(final_status(read(self.p.report)["rows"][0]),"rejected")
        self.assertEqual([r["character_id"] for r in jsonlines(self.root/"dataset/labels.jsonl")],["乙"])
        self.assertTrue((self.root/"incoming/甲/test.png").exists())
        self.assertTrue(list((self.p.state/"withdrawn").glob("*.png")))
        self.p.decide(doc["batch"],0,"accepted")
        self.p.decide(doc["batch"],0,"rejected")
        self.assertEqual(len(list(jsonlines(self.root/"dataset/labels.jsonl"))),1)

    def test_prompt_scope(self):
        from local_qwen import NEGATIVE
        self.assertEqual(NEGATIVE, "low quality, low resolution, blurry, jpeg artifacts, washed-out colors, sloppy lines, messy line art, extra fingers, missing fingers, badly drawn hands, deformed anatomy, 3d render, photograph, photorealistic")
        plan(self.p, 2, ref_count=3)
        for task in jsonlines(self.p.state/"tasks.jsonl"):
            self.assertEqual(set(task["tags"]), {"pose", "background"})
            self.assertEqual(task["prompt"], "keep the same character. {pose}，背景为{background}。".format(**task["tags"]))

    def test_retry_only_rejected(self):
        self.file("incoming/甲/错.png",199)
        self.file("incoming/甲/对.png",11)
        self.p.audit()
        plan(self.p,2)
        self.assertEqual(plan(self.p,1,retry=True),1)
        t = next(jsonlines(self.p.state/"retry.jsonl"))
        self.assertTrue(t["retry_of_sha256"])
        self.assertEqual(len(list(jsonlines(self.p.state/"tasks.jsonl"))),4)

    def test_detection_and_preprocess(self):
        src=Image.new("RGB",(100,200),"white")
        crops,flags=regions(src,[(25,20,70,70)],[(10,5,85,190)])
        self.assertFalse(flags)
        self.assertEqual(tensor(crops).shape,(3,3,384,384))
        self.assertTrue(regions(src,[],[])[1])
        self.assertTrue(regions(src,[(1,2,50,50)]*2,[])[1])

    def test_no_unrequested_download(self):
        with patch("vision.urllib.request.urlopen") as mock:
            with self.assertRaises(ValueError):
                weights(self.root/"models","lite")
            mock.assert_not_called()

    def test_indexed_folder_and_nested_forms(self):
        folder=self.root/"立绘 (3)"
        names=["A/阿米娅/精一.png","A/阿米娅/近卫升变/皮肤/形态1.png",
               "A/阿米娅/近卫升变/皮肤/形态2.png","#/12F/精一.png",
               "N/能天使/精一.png","N/能天使/新约能天使/精二.png"]
        for name,n in zip(names,[10,22,23,111,200,210]):
            self.file("立绘 (3)/"+name,n)
        
        pr=Project(self.root,log=lambda x:None)
        pr.net=FakeNet()
        pr.references=folder
        refs=pr.build()["refs"]
        self.assertEqual({r["id"] for r in refs},{"阿米娅","12F","能天使"})
        fit=pr.calibrate()
        self.assertEqual(fit["single"],["12F"])
        self.assertEqual(fit["leave_out"],5)
        self.assertEqual(fit["simulated"],5)
        for detail in fit["reports"]["均衡"]["details"]:
            self.assertNotEqual(detail["path"],detail["reference"])
            if "形态" in detail["path"]:
                self.assertEqual(detail["reference"], names[0])
        self.assertEqual(len(pr.gallery()[0]["refs"]),6)
        plan(pr,1)
        task=next(t for t in jsonlines(pr.state/"tasks.jsonl") if t["character_id"]=="阿米娅")
        self.assertEqual(task["refs"][0],names[0])
        self.assertTrue(task["output"].startswith("阿米娅/"))
        self.file("incoming/阿米娅/测试.png",11)
        self.assertEqual(pr.audit()["rows"][0]["top"][0]["id"],"阿米娅")
        self.assertEqual(len(list(folder.rglob("*.*"))),6)

        self.assertEqual(Project(self.root).references,self.root/"input")

    def test_reference_only_auto(self):
        for op,n in [("甲",10),("乙",200),("丙",100)]:
            for i in range(4):
                self.file(f"input/{op}/{i}.png",n+i+1)
        self.p.build()
        fit=self.p.calibrate()
        self.assertEqual(fit["known"],14)
        self.assertEqual(fit["unknown"],0)
        self.assertTrue(fit["ready"])
        self.assertEqual(fit["simulated"],14)
        self.file("incoming/甲/新服饰.png",17)
        self.assertEqual(self.p.audit(True)["rows"][0]["decision"],"accepted")

    def test_empty_folder_and_single_letter(self):
        self.file("flat/W/精一.png",1)
        self.file("flat/W/皮肤/二形态.png",2)
        self.assertEqual([r[0] for r in scan(self.root/"flat",grouped=True)],["W","W"])



class ComfyTests(unittest.TestCase):
    def test_noct_graph(self):
        from local_qwen import FILES, graph
        files = {k: Path(v) for k,v in FILES.items()}
        for count in (1,2,3):
            nodes = graph({"prompt":"anime","seed":123},files,25,["ref.png"]*count)
            self.assertEqual(nodes["1"]["inputs"]["unet_name"],"NoctQA_V1_int8_convrot.safetensors")
            self.assertEqual(nodes["5"]["inputs"]["latent_image"],["4",2])
            self.assertEqual(nodes["5"]["inputs"]["cfg"],3)
            self.assertEqual(nodes["4"]["inputs"][f"images.image_{count}"],[str(count+10),0])

    def test_no_model_fallback(self):
        from local_qwen import FILES, overview
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            base=root/"ComfyUI"
            for name in ["main.py",".venv/Scripts/python.exe",".venv/bin/python"]:
                path=base/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.touch()
            for rel in FILES.values():
                path=base/"models"/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.touch()
            self.assertTrue(overview(root)["ready"])
            dit=base/"models"/FILES["dit"]
            dit.rename(dit.with_name("qwen-image-2.1-Q8_0.gguf"))
            self.assertFalse(overview(root)["ready"])


if __name__=="__main__":
    unittest.main(verbosity=2)
