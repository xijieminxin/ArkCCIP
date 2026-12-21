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
                return self.file("incoming/"+t["output"],11 if t["character_id"]=="甲" else 201, int(bool(t["retry_of_sha256"])))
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

        report = json.loads(self.p.report.read_text("utf8"))
        self.p.decide(report["batch"],0,"rejected")
        retry = dict(settings,retry="one",index=0,batch=report["batch"])
        with patch("workflow.LocalQwen",LocalStub):
            Monitor().execute(self.p,retry)
        updated = json.loads(self.p.report.read_text("utf8"))
        old, kept, new = updated["rows"]
        self.assertEqual(old["manual"],"rejected")
        self.assertEqual(kept,report["rows"][1])
        self.assertEqual(new["retry_of_sha256"],old["sha"])
        self.assertEqual(old["retried_by"],new["path"])
        self.assertEqual(old["id"],new["id"])
        self.assertNotEqual(old["path"],new["path"])
        with self.assertRaises(ValueError):
            plan(self.p,1,retry=True,batch=updated["batch"])

    def test_priority_during_render(self):
        from app import Console
        monitor=Console()
        settings=dict(job="workflow",model="lite",count=2)
        monitor.start(settings)
        monitor.active_project=self.p
        order=[]
        class Engine:
            signature="priority-test"
            def render(stub,t):
                order.append(t)
                if len(order)==2:
                    batch=self.p.live_report["batch"]
                    request=dict(job="decide",batch=batch,index=0,value="rejected")
                    monitor.post(request)
                    priority=dict(job="priority",batch=batch,index=0,retry="one")
                    monitor.post(priority)
                    with self.assertRaises(ValueError):
                        monitor.post(priority)
                    monitor.post(dict(request,value=None))
                    self.assertIsNone(self.p.live_report["rows"][0]["manual"])
                    monitor.post(request)
                return self.file("incoming/"+t["output"],11,len(order))
        with patch("workflow.LocalQwen") as loader:
            loader.return_value.__enter__.return_value=Engine()
            monitor.execute(self.p,settings)
        rows=read(self.p.report)["rows"]
        self.assertEqual(len(order),5)
        self.assertEqual(order[2]["retry_of_sha256"],rows[0]["sha"])
        self.assertEqual(rows[0]["retried_by"],rows[2]["path"])
        self.assertFalse(order[3]["retry_of_sha256"])
        self.assertEqual(monitor.done,monitor.count)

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
            self.assertEqual(task["prompt"], "keep the same character. Show the character {pose}. The setting is {background}.".format(**task["tags"]))

    def test_english_prompt_sampling(self):
        path = self.p.state/"tasks.jsonl"
        plan(self.p, 1000, seed=42)
        first = path.read_bytes()
        groups = {}
        for task in jsonlines(path):
            self.assertTrue(task["prompt"].isascii())
            groups.setdefault(task["character_id"], set()).add(task["prompt"])
        self.assertTrue(groups)
        for prompts in groups.values():
            self.assertEqual(len(prompts), 1000)
        plan(self.p, 1000, seed=42)
        self.assertEqual(first, path.read_bytes())
        plan(self.p, 1000, seed=43)
        self.assertNotEqual(first, path.read_bytes())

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

    def test_mixed_letter_import(self):
        from generate import ref_priority
        cases = {"A/阿米娅/精一.png":"阿米娅","阿米娅/精二.png":"阿米娅",
                 "b/白面鸮/皮肤/形态一.png":"白面鸮","#/12F/默认.png":"12F",
                 "W/精一.png":"W","W/皮肤/二形态.png":"W","阿/精零.png":"阿"}
        for i,path in enumerate(cases):
            self.file("mixed/"+path,i)
        rows=list(scan(self.root/"mixed",grouped=True))
        self.assertEqual({rel:op for op,rel,_ in rows},cases)
        refs=[dict(id=op,path=rel) for op,rel,_ in rows if op=="阿米娅"]
        self.assertEqual(min(refs,key=ref_priority)["path"],"A/阿米娅/精一.png")
        self.assertEqual({op for op,_,_ in scan(self.root/"mixed")},{"A","阿米娅","b","#","W","阿"})

    def test_empty_folder_and_single_letter(self):
        self.file("flat/W/精一.png",1)
        self.file("flat/W/皮肤/二形态.png",2)
        self.assertEqual([r[0] for r in scan(self.root/"flat",grouped=True)],["W","W"])



class ComfyTests(unittest.TestCase):
    @unittest.skipUnless(os.name=="nt","Windows portable layout")
    def test_moved_install(self):
        from local_qwen import comfy_paths
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            root=base/"中文 路径 (1)"/"ArkCCIP"
            (root/"model").mkdir(parents=True)
            cfg=root/"model/local.json"
            cfg.write_text(json.dumps(dict(comfyui="Z:/old/missing/ComfyUI",
                                           comfy_models="Z:/old/missing/models")))
            home=root.parent/"ComfyUI_windows_portable"/"ComfyUI"
            (home/"models").mkdir(parents=True)
            (home/"main.py").touch()
            py=home.parent/"python_embeded/python.exe"
            py.parent.mkdir()
            py.touch()
            self.assertEqual(comfy_paths(root),(home,py,home/"models",[]))
            cfg.write_text(json.dumps(dict(comfyui="../ComfyUI_windows_portable/ComfyUI")))
            self.assertEqual(comfy_paths(root)[0],home)
            py.unlink()
            (home/".venv/Scripts").mkdir(parents=True)
            (home/".venv/Scripts/python.exe").touch()
            (home/".venv/pyvenv.cfg").write_text("home = Z:/missing/python")
            self.assertIn("comfy_python",comfy_paths(root)[3][0])

    def test_krea_reference_workflow(self):
        from local_qwen import KREA, STYLE, FOLDERS, discover, graph
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root/"ComfyUI"/"models"
            weights = [models/FOLDERS[k]/name for k,name in KREA.items()]
            for file in [*weights, root/"ComfyUI"/"main.py", root/"ComfyUI"/".venv/Scripts/python.exe",
                         root/"ComfyUI"/".venv/bin/python"]:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            selected = {"workflow":"krea2"}
            self.assertIn(str(models/"loras"/STYLE), discover(root,selected)[2])
            (models/"loras").mkdir()
            (models/"loras"/STYLE).touch()
            _,files,missing,_,base = discover(root,selected)
            self.assertFalse(missing)
            for count in (1,2,3):
                nodes = graph(dict(prompt="keep the same character",seed=7),files,8,["ref.png"]*count,base)
                self.assertEqual(nodes["2"]["inputs"]["type"],"krea2")
                self.assertEqual(nodes["4"]["inputs"][f"image{count}"],[str(10+count),0])
                self.assertEqual(nodes["5"]["inputs"]["cfg"],1)
                self.assertEqual(nodes["5"]["inputs"]["latent_image"],["15",0])
                self.assertEqual(nodes["15"]["inputs"]["pixels"],["11",0])
                self.assertEqual(nodes["5"]["inputs"]["denoise"],0.42)
                edit = {k:v for k,v in files.items() if k!="style"}
                dual = graph(dict(prompt="walk",seed=7),files,8,["ref.png"]*count,base,edit)
                self.assertEqual(dual["15"]["inputs"],dict(pixels=["26",0],vae=["3",0]))
                self.assertEqual(dual["26"]["inputs"]["vae"],["23",0])
                self.assertEqual(dual["25"]["inputs"]["latent_image"],["24",2])
                self.assertEqual(dual["24"]["inputs"][f"images.image_{count}"],[str(10+count),0])
                self.assertEqual(dual["5"]["inputs"]["denoise"],0.10)
                self.assertEqual(nodes["8"]["inputs"]["lora_name"],STYLE)
                self.assertEqual(nodes["10"]["inputs"]["reference_latents_method"],"index_timestep_zero")
                self.assertEqual(nodes["7"]["inputs"]["images"],["6",0])

    def test_small_profile(self):
        from local_qwen import LocalQwen, overview, SMALL_QWEN, SMALL_KREA, SMALL_FLAGS
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = SimpleNamespace(root=root)
            home = root/"ComfyUI"
            for rel in ("main.py",".venv/Scripts/python.exe",".venv/bin/python"):
                path = home/rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            assets = overview(root)["small"]["assets"]
            self.assertEqual(len(assets),7)
            for item in assets:
                self.assertFalse(item["ready"])
                dest = home/"models"/item["folder"]/item["name"]
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.touch()
            self.assertTrue(all(a["ready"] for a in overview(root)["small"]["assets"]))
            for mode, edit in (("qwen",False),("krea2",False),("krea2",True)):
                engine = LocalQwen(project,None,device="8g",selected=dict(workflow=mode,edit_first=edit))
                expected = SMALL_QWEN if mode=="qwen" else SMALL_KREA
                for key,name in expected.items():
                    self.assertEqual(engine.files[key].name,name)
                self.assertEqual(bool(engine.edit_files),edit)
                if edit:
                    self.assertEqual(engine.edit_files["text"].name,SMALL_QWEN["text"])
            (home/"models/text_encoders"/SMALL_QWEN["text"]).unlink()
            with self.assertRaises(ValueError):
                LocalQwen(project,None,device="8g",selected={"workflow":"krea2"})
            self.assertIn("--lowvram",SMALL_FLAGS)

    def test_render_brightness(self):
        from vision import lift_dark_scene
        from PIL import Image
        normal = Image.new("RGB",(8,8),(150,160,170))
        self.assertEqual(lift_dark_scene(normal).tobytes(),normal.tobytes())
        dark = Image.new("RGBA",(8,8),(30,40,50,128))
        dark.putpixel((0,0),(255,255,255,255))
        result = lift_dark_scene(dark)
        self.assertGreater(result.getpixel((1,1))[1],40)
        self.assertEqual(result.getpixel((0,0)),(255,255,255,255))
        self.assertEqual(result.getchannel("A").tobytes(),dark.getchannel("A").tobytes())

    def test_noct_graph(self):
        from local_qwen import graph, FOLDERS
        files = {k: Path(k+".safetensors") for k in FOLDERS}
        for count in (1,2,3):
            nodes = graph({"prompt":"anime","seed":123},files,25,["ref.png"]*count)
            self.assertEqual(nodes["1"]["inputs"]["unet_name"],"dit.safetensors")
            self.assertEqual(nodes["5"]["inputs"]["latent_image"],["4",2])
            self.assertEqual(nodes["5"]["inputs"]["cfg"],3)
            self.assertEqual(nodes["4"]["inputs"][f"images.image_{count}"],[str(count+10),0])

    def test_no_model_fallback(self):
        from local_qwen import FOLDERS, overview, discover, graph
        FILES={k:v+"/"+k+".safetensors" for k,v in FOLDERS.items()}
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
            sub=dit.parent/"其他"
            sub.mkdir()
            renamed=sub/"custom.safetensors"
            dit.rename(renamed)
            self.assertTrue(overview(root)["ready"])
            dit.touch()
            self.assertFalse(overview(root)["ready"])
            _,files,missing,_,models=discover(root,{"dit":"其他/custom.safetensors"})
            self.assertFalse(missing)
            g=graph(dict(prompt="test",seed=1),files,25,["ref.png"],models)
            self.assertEqual(g["1"]["inputs"]["unet_name"],str(Path("其他/custom.safetensors")))
            self.assertTrue(discover(root,{"dit":"../outside.safetensors"})[2])
            renamed.rename(renamed.with_suffix(".part"))
            dit.rename(dit.with_name("qwen-image-2.1-Q8_0.gguf"))
            self.assertFalse(overview(root)["ready"])


if __name__=="__main__":
    unittest.main(verbosity=2)
