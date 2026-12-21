"""Single Python workflow shared by the local web controls."""
from collections import deque
import re
import threading
import time

from pipeline import final_status, scan, jsonlines
from generate import plan
from local_qwen import LocalQwen
from vision import weights

NAMES = {"workflow":"运行工作流","models":"校验 CCIP","build":"标准化与建库",
         "calibrate":"校准","plan":"生成提示词","audit":"身份审核","generate":"ComfyUI 生图",
         "save":"数据集入库"}


class Stopped(Exception):
    pass


class Monitor:
    def __init__(self):
        self.priority = {}
        self.accept_priority = False
        self.events = deque(maxlen=60)
        self.job = ""
        self.error = ""
        self.serial = 0
        self.gate = threading.Event()
        self.gate.set()
        self.cancel = threading.Event()
        self.stage = "等待开始"
        self.current = self.total = 0
        self.started = self.duration = 0
        self.finished = False
        self.model = "lite"
        self.done = self.count = 0

    def control(self, cmd):
        if not self.job:
            raise ValueError("当前没有进行中的任务")
        if cmd == "pause":
            self.gate.clear()
        elif cmd == "resume":
            self.gate.set()
        elif cmd == "stop":
            self.cancel.set()
            self.gate.set()

    def check(self):
        self.gate.wait()
        if self.cancel.is_set():
            raise Stopped()

    def enqueue(self, project, args):
        with project.review_lock:
            doc = project.live_report
            if not self.accept_priority or not doc or doc["batch"] != args.get("batch"):
                raise ValueError("队列已结束或批次已更新，请刷新后重试")
            target = int(args["index"]) if args.get("retry")=="one" else None
            added = 0
            for i,row in enumerate(doc["rows"]):
                if target is not None and target!=i:
                    continue
                if final_status(row)!="rejected" or row.get("retried_by") or row["sha"] in self.priority:
                    continue
                self.priority[row["sha"]] = i
                added += 1
            if not added:
                raise ValueError("已排队或没有可重生成的拒绝图")
            self.count += added
            self.serial += 1
            self.events.append(f"已插队 {added} 张，当前图片完成后优先生成")

    def start(self, args):
        self.priority.clear()
        self.accept_priority = False
        self.model = args["model"]
        self.done = self.count = 0
        self.cancel.clear()
        self.gate.set()
        self.finished = False
        self.job = args["job"]
        self.error = ""
        self.stage = NAMES[self.job]
        self.current = self.total = 0
        self.started = time.monotonic()
        self.events.append("开始 · "+self.stage)

    def log(self, message):
        self.check()
        match = re.match(r"^(建库|审核|验证|请求|导出|规划) (\d+)/(\d+)",message)
        if match:
            self.current, self.total = map(int,match.groups()[1:])
        self.events.append(message)

    def status(self):
        return dict(priority=list(self.priority),job=self.job, stage=self.stage, logs=list(self.events), serial=self.serial,
                    error=self.error, paused=not self.gate.is_set(), stopping=self.cancel.is_set(),
                    current=self.current,total=self.total,done=self.done,count=self.count, finished=self.finished, model=self.model,
                    elapsed=int(time.monotonic()-self.started if self.job else self.duration))

    def finish(self, error="", stopped=False):
        self.accept_priority = False
        self.priority.clear()
        self.duration = time.monotonic()-self.started
        self.error = error
        self.finished = not error and not stopped
        if stopped:
            self.events.append("已停止，已完成的标准化图片和特征会在下次运行时复用")
        if error:
            self.events.append("任务失败 · "+error)
        self.job = ""
        self.serial += 1

    def execute(self, project, args):
        cmd = args["job"]
        count = int(args.get("count") or 1)
        seed = int(args.get("seed") or 42)
        retry = args.get("retry") in ("one","all")
        selected = args.get("files") or {}
        default_steps = 8 if selected.get("workflow") == "krea2" else 25
        steps = int(args.get("steps") or default_steps)
        device = args.get("device","auto")
        def stage(name):
            self.check()
            self.stage = NAMES[name]
            self.current = self.total = 0
            self.events.append("正在进行 · "+self.stage)
        if cmd == "models":
            weights(project.root/"models",project.model,self.log,True,args.get("mirror",False))
            self.log("CCIP 已就绪")
            return
        if cmd != "workflow":
            raise ValueError("未知任务")
        if not any(scan(project.references,grouped=True)):
            raise ValueError("请把干员文件夹放进 input")
        with LocalQwen(project,self,steps,device,selected) as engine:
            stage("build")
            meta=project.build()
            ids={x["id"] for x in meta["refs"]}
            if len(ids)>=2:
                stage("calibrate")
                project.calibrate()
            else:
                self.log("仅一位干员 · 使用 CCIP 默认参考阈值，跳过跨干员校准")
            stage("plan")
            self.count=plan(project,1 if retry else count,seed,retry=retry,signature=engine.signature,
                            retry_index=int(args["index"]) if args.get("retry")=="one" else None,
                            batch=args.get("batch","") if retry else None,
                            ref_count=1 if device=="8g" else int(args.get("refCount",1)))
            normal = deque(jsonlines(project.state/("retry.jsonl" if retry else "tasks.jsonl")))
            self.accept_priority = True
            def stream():
                while True:
                    self.check()
                    source = None
                    with project.review_lock:
                        if self.priority:
                            source = next(iter(self.priority))
                            pos = self.priority[source]
                            row = project.live_report["rows"][pos]
                            if final_status(row)!="rejected" or row.get("retried_by"):
                                del self.priority[source]
                                self.count -= 1
                                continue
                        elif normal:
                            t = normal.popleft()
                        else:
                            self.accept_priority = False
                            return
                    if source:
                        t = plan(project,1,seed,signature=engine.signature,
                             ref_count=1 if device=="8g" else int(args.get("refCount",1)),
                             priority_row=row)
                    index = self.done+1
                    stage("generate")
                    self.log(f"请求 {index}/{self.count} · {t['character_id']} · "+t["tags"]["pose"]+" · "+t["tags"]["background"])
                    dest=engine.render(t)
                    stage("audit")
                    yield t["character_id"],t["output"],dest,t
                    if source:
                        with project.review_lock:
                            self.priority.pop(source,None)
            def progress(row):
                self.done+=1
                self.serial+=1
                self.stage=NAMES["save"]
                status={"accepted":"已写入 dataset","review":"待复核","blocked":"已拦截","rejected":"已拒绝"}
                self.log(row["id"]+" · "+status[final_status(row)])
            results=project.audit(auto=True,stream=stream(),total=self.count,update=progress,append_retry=retry)
            good=sum(final_status(r)=="accepted" for r in results["rows"][-self.count:])
            self.log(f"完成 {self.count} 张 · 通过 {good} 张 · 已同步 dataset")
