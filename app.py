"""ArkCCIP local web monitor."""
import http.client
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import secrets
import threading
import webbrowser
from urllib.parse import urlsplit, parse_qs

from pipeline import Project, DEFAULT, ROOT, dump, final_status, read, safe_path, scan, ref_folder, write, jsonlines
from vision import read_rgb, FILES
from workflow import Monitor, Stopped
from local_qwen import overview


class Console(Monitor):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.active_project = None
        self.token = secrets.token_hex(20)

    def run(self, project, args):
        try:
            self.execute(project,args)
        except Stopped:
            self.finish(stopped=True)
        except Exception as e:
            self.finish(str(e) or type(e).__name__)
        else:
            self.finish()
        finally:
            with project.review_lock:
                project.live_report = None
                self.active_project = None
            self.lock.release()

    def post(self, args):
        if args["job"] in ("pause","resume","stop"):
            self.control(args["job"])
            return
        active = self.active_project
        if args["job"] == "priority" and active is not None:
            self.enqueue(active,args)
            return
        if args["job"] == "decide" and active is not None:
            active.decide(args["batch"], int(args["index"]), args["value"], live=True)
            self.serial += 1
            return
        if not self.lock.acquire(False):
            raise ValueError("已有任务在运行")
        threaded = False
        try:
            project = Project(ROOT, args["model"], self.log)
            if args["job"] == "decide":
                project.decide(args["batch"], int(args["index"]), args["value"])
                self.serial += 1
            elif args["job"] in ("workflow","models"):
                self.start(args)
                self.active_project = project
                threading.Thread(target=self.run, args=(project,args), daemon=True).start()
                threaded = True
            else:
                raise ValueError("任务不存在")
        finally:
            if not threaded:
                self.lock.release()

    def info(self, model):
        project = Project(ROOT, model)
        doc = read(project.report, {"rows":[]})
        counts = Counter(final_status(row) for row in doc["rows"])
        files = [FILES[k][1].replace("/", "-") for k in ["head","person",model,model+"_metric"]]
        ready = all((ROOT/"models"/f).is_file() for f in files)
        result = dict(retry_ready=sum(final_status(r)=="rejected" and not r.get("retried_by") for r in doc["rows"]), root=str(ROOT), local=overview(ROOT),
                      accepted_total=sum(1 for _ in jsonlines(ROOT/"dataset"/"labels.jsonl")), refPath=str(project.references), ready=ready, tasks=(project.state/"tasks.jsonl").exists(),
                      retry=(project.state/"retry.jsonl").exists(), counts=counts, n=len(doc["rows"]),
                      batch=doc.get("batch"), runmodel=doc.get("model"), rule=doc.get("rule"),
                      gallery=0, refs=0, calibration=None, skipped=[], inputs={})
        for kind in ("references","incoming","validation"):
            try:
                if kind == "references":
                    entries = list(scan(project.references, grouped=True))
                    result["inputs"][kind] = len(entries)
                    result["ids"] = len({x[0] for x in entries})
                else:
                    result["inputs"][kind] = sum(1 for _ in scan(ROOT/kind))
            except ValueError:
                result["inputs"][kind] = "检查目录"
        if project.index.exists() and result.get("ids"):
            try:
                meta = project.gallery()[0]
            except (ValueError,KeyError,OSError):
                result["stale"] = True
                return result
            if not result.get("ids") or {rel:op for op,rel,p in entries} != {
                    rel:info[0] for rel,info in meta["source"].items()}:
                result["stale"] = True
                return result
            result["gallery"] = len({r["id"] for r in meta["refs"]})
            result["refs"] = len(meta["refs"])
            result["skipped"] = read(project.state/(model+"-skipped_refs.json"), [])
            fit = read(project.fit, {})
            if fit.get("sig") == meta["sig"]:
                for report in fit["reports"].values():
                    report.pop("details")
                fit.pop("hashes", None)
                result["calibration"] = fit
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, mime="application/json; charset=utf-8", code=200):
        if not isinstance(data, bytes):
            data = dump(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; object-src 'none'; "
                         "base-uri 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(data)

    def valid_host(self):
        return self.headers.get("Host") in ("127.0.0.1:"+str(self.server.server_port),
                                            "localhost:"+str(self.server.server_port))

    def do_POST(self):
        if (not self.valid_host() or self.path != "/run"
            or self.headers.get("X-Ark-Key") != self.server.app.token
            or self.headers.get("Content-Type") != "application/json"):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length","0"))
            if n <= 0 or n > 4096:
                return self.send_error(400)
            args = json.loads(self.rfile.read(n))
            if args.get("job") == "exit":
                if self.server.app.job:
                    raise ValueError("请先停止当前任务")
                self.respond({"ok":True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            self.server.app.post(args)
            self.respond({"ok":True})
        except Exception as e:
            self.respond({"error":str(e)}, code=400)

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        app = self.server.app
        url = urlsplit(self.path)
        args = {k: v[0] for k,v in parse_qs(url.query).items()}
        try:
            if url.path == "/favicon.ico":
                return self.respond(b"", "image/x-icon", 204)
            if url.path == "/":
                html = (DEFAULT/"index.html").read_text("utf-8").replace("{{TOKEN}}", app.token)
                return self.respond(html.encode(), "text/html; charset=utf-8")
            if url.path == "/status":
                return self.respond({**app.status(),"instance":self.server.instance})
            if url.path == "/info":
                return self.respond(app.info(args["model"]))
            if url.path == "/labels":
                return self.respond((ROOT/"dataset/labels.jsonl").read_bytes(),"text/plain; charset=utf-8")
            if url.path == "/engine-log":
                p=ROOT/"state/engine.log"
                return self.respond(p.read_bytes()[-24000:] if p.is_file() else b"", "text/plain; charset=utf-8")
            if url.path == "/csv":
                return self.respond((ROOT/"state/latest.csv").read_bytes(), "text/csv; charset=utf-8")
            if url.path == "/calibration":
                path = Project(ROOT, args["model"]).fit.with_suffix(".csv")
                return self.respond(path.read_bytes(), "text/csv; charset=utf-8")
            if url.path in ("/tasks", "/retry"):
                return self.respond((ROOT/"state"/(url.path[1:]+".jsonl")).read_bytes(), "text/plain; charset=utf-8")
            if url.path in ("/rows", "/thumb"):
                doc = read(ROOT/"state/latest.json", {"rows":[]})
                if url.path == "/rows":
                    mode = args.get("filter", "all")
                    term = args.get("q", "").casefold()
                    rows = [dict(r, index=i, status=final_status(r)) for i,r in enumerate(doc["rows"])
                            if (mode=="all" or final_status(r)==mode) and term in r["path"].casefold()]
                    offset = max(0,int(args.get("offset", "0")))
                    return self.respond(dict(rows=rows[offset:offset+12], batch=doc.get("batch"), total=len(rows)))
                if args.get("batch") != doc.get("batch"):
                    return self.send_error(404)
                row = doc["rows"][int(args["i"])]
                kind = args["kind"]
                if kind == "query":
                    p = safe_path(ROOT/"incoming", row["path"])
                else:
                    rec = row["target"] if kind == "target" else next(r for r in row["top"] if r["id"] != row["id"])
                    p = safe_path(ref_folder(ROOT), rec["ref"])
                im = read_rgb(p)
                dim = 1600 if "large" in args else 440
                im.thumbnail((dim, dim))
                data = io.BytesIO()
                im.save(data, "JPEG", quality=90)
                return self.respond(data.getvalue(), "image/jpeg")
            return self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            self.respond({"error":str(e)}, code=400)


def serve(launch=True):
    project = Project()
    bookmark = project.state/"web.json"
    old = read(bookmark,{})
    if old:
        try:
            client = http.client.HTTPConnection("127.0.0.1",int(old["port"]),timeout=1)
            client.request("GET","/status")
            previous = json.loads(client.getresponse().read())
            client.close()
            if previous.get("instance")==old["instance"]:
                if launch:
                    webbrowser.open(f"http://127.0.0.1:{old['port']}/")
                return
        except (OSError,ValueError,KeyError,http.client.HTTPException):
            pass
    server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
    server.app = Console()
    server.instance = secrets.token_hex(16)
    write(bookmark,dump(dict(port=server.server_port,instance=server.instance)))
    try:
        if launch:
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        server.serve_forever()
    finally:
        server.server_close()
        if read(bookmark,{}).get("instance")==server.instance:
            bookmark.unlink(missing_ok=True)


if __name__ == "__main__":
    serve()
