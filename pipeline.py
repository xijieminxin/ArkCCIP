"""Gallery, held-out comparisons, auditable decisions and dataset exports."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import threading
import hashlib
import io
import json
import os
import uuid

import numpy as np
from vision import BASE, Engine, MODEL_NAMES, PARTS, WEIGHT, digest, weights, SIZE, standard_png

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SCHEMES = {"均衡": [.4, .25, .35], "偏重头部": WEIGHT.tolist(),
           "全身": [0, 0, 1], "半身": [0, 1, 0], "头部": [1, 0, 0]}
REV = "v1.3-1024"
DEFAULT = Path(__file__).resolve().parent
ROOT = Path(os.getenv("ARK_HOME") or DEFAULT).resolve()


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("."+uuid.uuid4().hex+".tmp")
    try:
        temp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read(path, default=None):
    return json.loads(path.read_text("utf-8-sig")) if path.is_file() else default


def jsonlines(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def safe_path(root, rel):
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("路径超出数据目录")
    return p


def scan(folder, *, grouped=False):
    items = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() not in EXT or not p.is_file():
            continue
        rel = p.relative_to(folder)
        if any(x.startswith(".") for x in rel.parts):
            continue
        if len(rel.parts) < 2:
            raise ValueError(f"{p.name} 缺少干员子目录，请放在 {folder.name}/干员ID/ 内")
        safe_path(folder, rel)
        items.append((rel, p))
    # Detect the whole tree, not individual files: a flat operator named W
    # can itself contain skin folders.
    use_letters = grouped and bool(items) and all(
        len(r.parts) >= 3 and len(r.parts[0]) == 1
        and r.parts[0].upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ#" for r, _ in items)
    for rel, p in items:
        yield rel.parts[int(use_letters)], rel.as_posix(), p


def ref_folder(root):
    return (root/"input").resolve()


def stamp(p):
    stat = p.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def png_rel(rel):
    return rel if rel.lower().endswith(".png") else rel+".png"


def holdout_group(ref):
    # Multi-state images of a single skin must leave the gallery together.
    p = Path(ref["path"])
    form = p.stem.startswith("形态") or p.stem.endswith("形态")
    return (ref["id"], p.parent.as_posix() if form else ref["path"])


def timestamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def rank(dist, refs, scheme):
    scores = dist @ SCHEMES[scheme]
    best = {}
    for i in np.argsort(scores):
        r = refs[i]
        if r["id"] not in best:
            best[r["id"]] = dict(id=r["id"], ref=r["path"], score=round(float(scores[i]), 6),
                                 regions=dict(zip(PARTS, np.round(dist[i].astype(float), 6).tolist())))
    return list(best.values())


def outcome(ranking, expected, flags, rule, auto):
    top = ranking[0]
    target = next((r for r in ranking if r["id"] == expected), None)
    margin = round(ranking[1]["score"]-top["score"], 6) if len(ranking) > 1 else None
    reasons = list(flags)
    if target is None:
        reasons.append("目标不在特征库")
    if margin is None and not rule.get("single"):
        reasons.append("只有一位干员，无法比较")
    if target and top != target:
        reasons.append("最相似的是其他干员")
    if target and target["score"] > rule["max_distance"]:
        reasons.append("目标距离偏大")
    if margin is not None and margin < rule["min_margin"]:
        reasons.append("前两名过于接近")
    status = "review"
    if not reasons:
        if auto:
            status = "accepted"
        else:
            reasons.append("符合建议条件，等待人工确认")
    elif not flags and target and margin is not None and margin >= rule["min_margin"] and top != target:
        status = "rejected"
    return dict(target=target, margin=margin, top=ranking[:3], reasons=reasons, decision=status)


def evaluate(samples, refs, model):
    # For each positive we also simulate an out-of-gallery query by withholding
    # the entire identity. This is a stress test, not independent validation.
    labels = np.asarray([r["id"] for r in refs])
    simulate = len(set(labels)) >= 3
    reports = {}
    for scheme in SCHEMES:
        rows, contrasts = [], []
        for identity, dist, path in samples:
            # Negative distances mark withheld pictures. They cannot win any
            # ranking, even under a one-region scheme.
            scores = dist @ SCHEMES[scheme]
            scores[dist[:,0] < 0] = np.inf
            def nearest(values):
                first = int(np.argmin(values))
                others = values[labels != labels[first]]
                score = round(float(values[first]), 6)
                gap = round(round(float(others.min()), 6)-score, 6) if others.size else 0
                return dict(path=path, expected=identity, predicted=refs[first]["id"],
                            reference=refs[first]["path"], score=score, gap=gap,
                            correct=refs[first]["id"]==identity)
            rows.append(nearest(scores))
            if identity != "__unknown__" and simulate:
                scores[labels == identity] = np.inf
                contrasts.append(nearest(scores))
        known = [x for x in rows if x["expected"] != "__unknown__"]
        hits = sum(x["correct"] for x in known)
        # Search a fixed small grid with zero observed false accepts. Do not
        # report this in-sample result as an independent accuracy estimate.
        best = (0, 0, 0)
        for pct in [70, 80, 90, 100, 110, 120, 135]:
            cutoff = round(BASE[model]*pct/100, 6)
            for gap in [.10, .075, .05, .035, .02]:
                chosen = [x for x in rows+contrasts if x["score"] <= cutoff and x["gap"] >= gap]
                if len(chosen) > best[0] and all(x["correct"] for x in chosen):
                    best = len(chosen), cutoff, gap
        reports[scheme] = dict(hits=hits, total=len(known), kept=best[0], max_distance=best[1],
                               min_margin=best[2], details=rows)
    winner = max(reports, key=lambda k: (reports[k]["kept"], reports[k]["hits"]))
    report = reports[winner]
    ids = set(x[0] for x in samples) - {"__unknown__"}
    # Sample floors are workflow safeguards, not statistical guarantees.
    ready = (report["total"] >= 10 and len(ids) >= 2 and (len(samples) > report["total"] or bool(contrasts))
             and report["kept"] > 0)
    return dict(scheme=winner, ready=ready, reports=reports, known=report["total"],
                unknown=len(samples)-report["total"], simulated=len(contrasts), classes=len(ids),
                max_distance=report["max_distance"], min_margin=report["min_margin"])


def csv_text(records):
    stream = io.StringIO(newline="")
    output = csv.writer(stream)
    output.writerow(["图片", "指定干员", "第一名", "第二名", "目标差异", "第一二名差值",
                     "头部", "半身", "全身", "初筛", "人工决定", "结果", "原因"])
    for r in records:
        ids = [v["id"] for v in r["top"]] + ["", ""]
        target = r.get("target") or {}
        cols = [r["path"], r["id"], ids[0], ids[1], target.get("score"), r.get("margin"),
                *(target.get("regions", {}).get(k) for k in PARTS), r["decision"], r.get("manual"),
                final_status(r), " / ".join(r["reasons"])]
        output.writerow(["'"+x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
                          else x for x in cols])
    return "\ufeff"+stream.getvalue()


def final_status(row):
    return row.get("manual") or row["decision"]


class Project:
    def __init__(self, root=ROOT, model="lite", log=print):
        if model not in MODEL_NAMES:
            raise ValueError("未知模型")
        self.root, self.model, self.log = Path(root).resolve(), model, log
        for name in ["input", "model", "incoming", "models", "state", "dataset"]:
            (self.root/name).mkdir(parents=True, exist_ok=True)
        self.state = self.root/"state"
        self.references = ref_folder(self.root)
        self.index = self.state/(model+"-gallery.npz")
        self.fit = self.state/(model+"-calibration.json")
        self.report = self.state/"latest.json"
        self.review_lock = threading.RLock()
        self.live_report = None
        self.net = None

    def engine(self):
        if self.net is None:
            self.log("校验权重并启动 ONNX · "+self.model)
            self.net = Engine(weights(self.root/"models", self.model), self.model)
        return self.net

    def extract(self, p, checksum):
        cache = self.state/"cache"/REV/self.model/(checksum+".npz")
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as data:
                return data["features"], data["flags"].tolist()
        features, flags = self.engine().extract(p)
        if digest(p) != checksum:
            raise ValueError("处理期间图片发生变化")
        buf = io.BytesIO()
        np.savez(buf, features=features, flags=np.asarray(flags, dtype=str))
        write(cache, buf.getvalue())
        return features, flags

    def normalize_ref(self, rel, p):
        """Shared 1024px PNG replicas, independent of model choice."""
        dest = safe_path(self.root/"references_1024", png_rel(rel))
        if dest == p.resolve():
            raise ValueError("立绘目录与标准化目录不能重叠")
        key = hashlib.sha256(rel.encode("utf8")).hexdigest()
        index = self.state/"sizes"/(key+".json")
        current = [str(p), stamp(p), REV]
        info = read(index, {})
        if (info.get("source") == current and dest.is_file() and info.get("copy") == stamp(dest)):
            return dest, info["sha"], info["normalized"]
        h = digest(p)
        content = standard_png(p)
        if stamp(p) != current[1]:
            raise ValueError("处理期间参考图发生变化")
        checksum = hashlib.sha256(content).hexdigest()
        write(dest, content)
        write(index, dump(dict(source=current, copy=stamp(dest), sha=h, normalized=checksum)))
        return dest, h, checksum

    def gallery(self):
        if not self.index.is_file():
            raise ValueError("当前型号尚未建库")
        with np.load(self.index, allow_pickle=False) as data:
            meta = json.loads(str(data["info"]))
            if meta["rev"] != REV:
                raise ValueError("请重新建库")
            return meta, data["features"]

    def checked_gallery(self):
        meta, vectors = self.gallery()
        current = {rel:(op,p) for op,rel,p in scan(self.references, grouped=True)}
        indexed = meta["source"]
        if current.keys() != indexed.keys() or any(
                op != indexed[rel][0] or (stamp(p) != indexed[rel][1] and digest(p) != indexed[rel][2])
                for rel,(op,p) in current.items()):
            raise ValueError("参考图有变化，请重新建库")
        return meta, vectors

    def build(self):
        entries = list(scan(self.references, grouped=True))
        if not entries:
            raise ValueError(f"没有找到立绘，请检查参考目录 · {self.references}")
        refs, vectors, skipped, seen, source = [], [], [], {}, {}
        uncertain = {}
        for i, (op, rel, p) in enumerate(entries, 1):
            self.log(f"建库 {i}/{len(entries)} · {rel}")
            if op == "__unknown__":
                raise ValueError("__unknown__ 仅用于验证集")
            stats = stamp(p)
            try:
                copy, h, norm = self.normalize_ref(rel,p)
            except (OSError,ValueError) as e:
                source[rel] = [op,stats,digest(p),None]
                skipped.append([rel,str(e)])
                continue
            source[rel] = [op, stats, h, norm]
            if norm in seen:
                if seen[norm] != op:
                    raise ValueError("重复图片分配给不同干员 · "+rel)
                skipped.append([rel, "重复"])
                continue
            try:
                v, flags = self.extract(copy, norm)
            except (OSError, ValueError) as e:
                skipped.append([rel, str(e)])
                continue
            # Allow single-head portraits. Exclude ambiguous reference images.
            if set(flags)-{"未检出完整人物区域"}:
                skipped.append([rel, " / ".join(flags)])
                uncertain.setdefault(op, (rel,h,norm,v,flags))
                continue
            seen[norm] = op
            vectors.append(v)
            refs.append(dict(id=op, path=rel, sha=h, flags=flags))
        # A non-humanoid operator can have no head detections. Keep a source
        # for generation, but its identity cannot be safely auto-accepted.
        good_ids={r["id"] for r in refs}
        for op,(rel,h,norm,v,flags) in uncertain.items():
            if op in good_ids or norm in seen:
                continue
            seen[norm]=op
            vectors.append(v)
            refs.append(dict(id=op,path=rel,sha=h,flags=flags,manual_only=True))
            skipped=[x for x in skipped if x[0]!=rel]
        write(self.state/(self.model+"-skipped_refs.json"), dump(skipped))
        if not refs:
            raise ValueError(f"没有可用参考图，请检查 input/干员名/ 和跳过记录")
        sig = hashlib.sha256(dump([REV, self.model, refs]).encode()).hexdigest()
        meta = dict(refs=refs, sig=sig, rev=REV, model=self.model, source=source)
        buf = io.BytesIO()
        np.savez(buf, features=np.stack(vectors), info=dump(meta))
        write(self.index, buf.getvalue())
        self.log(f"建库完成 · {len(set(seen.values()))} 位干员，{len(refs)} 张参考，跳过 {len(skipped)} 张")
        return meta

    def calibrate(self):
        meta, vectors = self.checked_gallery()
        refs = meta["refs"]
        ids = {r["id"] for r in refs}
        if len(ids) < 2:
            raise ValueError("校准至少需要两位参考干员")
        self.log("用同一套参考图逐组留出校准 · 不与自身或同皮肤形态匹配")
        entries = list(scan(self.root/"validation"))
        seen = {h for item in meta["source"].values() for h in item[2:]}
        samples, skipped, used, source = [], [], [], []
        groups = {}
        counts = Counter(r["id"] for r in refs)
        for i,r in enumerate(refs):
            groups.setdefault(holdout_group(r), []).append(i)
        net = self.engine()
        if hasattr(net, "pairwise") and len(refs) <= 3000:
            distances = net.pairwise(vectors)
        else:
            distances = None
        single = set()
        for i,r in enumerate(refs):
            exclude = groups[holdout_group(r)]
            if counts[r["id"]] == len(exclude):
                single.add(r["id"])
                skipped.append([r["path"], "只有一组有效立绘，保留作参考"])
                continue
            d = distances[i] if distances is not None else net.differences(vectors[i], vectors)
            d[exclude] = -1
            samples.append((r["id"], d, r["path"]))
        leave_out = len(samples)
        for i, (op, rel, p) in enumerate(entries, 1):
            self.log(f"验证 {i}/{len(entries)} · {rel}")
            if op not in ids and op != "__unknown__":
                raise ValueError("验证集干员未建库 · "+op)
            h = digest(p)
            source.append((rel,h))
            if h in seen:
                skipped.append([rel, "重复或与建库图相同"])
                continue
            seen.add(h)
            try:
                v, flags = self.extract(p, h)
            except (OSError, ValueError) as e:
                skipped.append([rel, str(e)])
                continue
            if flags:
                skipped.append([rel, " / ".join(flags)])
                continue
            samples.append((op, net.differences(v, vectors), "validation/"+rel))
            used.append(h)
        fit = evaluate(samples, refs, self.model)
        fit.update(sig=meta["sig"], skipped=skipped, hashes=used, leave_out=leave_out,
                   single=sorted(single), missing=sorted({item[0] for item in meta["source"].values()} - ids),
                   source=hashlib.sha256(dump(source).encode()).hexdigest())
        write(self.fit, dump(fit))
        r = fit["reports"][fit["scheme"]]
        details = io.StringIO(newline="")
        writer = csv.writer(details)
        writer.writerow(["被测立绘","目标干员","首位干员","最接近的参考图","首位差异","领先差值","首位命中","备注"])
        def safe_cell(text):
            return "'"+text if text.lstrip().startswith(("+","-","=","@")) else text
        for x in r["details"]:
            writer.writerow([*(safe_cell(x[k]) for k in ("path","expected","predicted","reference")),
                             x["score"], x["gap"], "是" if x["correct"] else "否", ""])
        for rel, reason in skipped+read(self.state/(self.model+"-skipped_refs.json"),[]):
            writer.writerow([safe_cell(rel), meta["source"].get(rel, [""])[0], "", "", "", "", "", safe_cell(reason)])
        write(self.fit.with_suffix(".csv"), "\ufeff"+details.getvalue())
        self.log(f"校准完成 · {fit['scheme']}，首位命中 {r['hits']}/{r['total']}，单组干员 {len(single)} 位，候选通过 {r['kept']} 张")
        if not fit["ready"]:
            self.log("仅供对比，自动通过未启用。请检查验证数量、库外样本和匹配结果。")
        return fit

    def save(self, doc):
        write(self.report, dump(doc))
        write(self.state/"latest.csv", csv_text(doc["rows"]))

    def audit(self, auto=False, stream=None, total=0, update=None, append_retry=False):
        meta, vectors = self.checked_gallery()
        refs = meta["refs"]
        fit = read(self.fit, {})
        restricted = {r["id"] for r in refs if r.get("manual_only")}
        validation = [(rel, digest(p)) for _, rel, p in scan(self.root/"validation")]
        val_sig = hashlib.sha256(dump(validation).encode()).hexdigest()
        valid = fit.get("sig") == meta["sig"] and fit.get("source") == val_sig
        if auto and stream is None and not (valid and fit.get("ready")):
            raise ValueError("自动放行需要当前库有效校准记录。可关闭自动通过先人工审核。")
        rule = (dict(scheme=fit["scheme"], max_distance=fit["max_distance"], min_margin=fit["min_margin"])
                if valid and fit.get("ready")
                else dict(scheme="均衡", max_distance=BASE[self.model], min_margin=.05))
        if stream is not None and not (valid and fit.get("ready")):
            rule.update(single=len({r["id"] for r in refs})==1, fallback=True)
        old = read(self.report, {})
        manual = {(r["path"], r["sha"]): r["manual"] for r in old.get("rows", []) if r.get("manual")}
        entries = list(scan(self.root/"incoming")) if stream is None else stream
        if not entries:
            raise ValueError("请将待审图放入 incoming/目标干员ID/")
        held = set(fit.get("hashes", []))
        blocked = {r["sha"] for r in refs} | held
        blocked.update(h for _, h in validation)
        blocked.update(h for item in meta["source"].values() for h in item[2:])
        rows = old.get("rows", []) if append_retry else []
        if append_retry and old.get("model") != self.model:
            raise ValueError("请切回原批次使用的 CCIP 模型")
        parents = {r["sha"]:r for r in rows if final_status(r)=="rejected" and not r.get("retried_by")}
        seen = {r["sha"] for r in rows}
        doc = dict(rows=rows, model=self.model, sig=meta["sig"], auto=auto, rule=rule,
                   validation=val_sig, batch=timestamp())
        if stream is not None:
            with self.review_lock:
                self.save(doc)
                self.live_report = doc
        tasks = {t["output"]: t for t in jsonlines(self.state/"tasks.jsonl")}
        tasks.update({t["output"]: t for t in jsonlines(self.state/"retry.jsonl")})
        for i, (op, rel, p) in enumerate(entries, 1):
            self.log(f"审核 {i}/{total or len(entries)} · {rel}")
            h = digest(p)
            row = dict(id=op, path=rel, sha=h, top=[], decision="blocked", reasons=[])
            task = tasks.get(rel)
            if len(Path(rel).stem) == 20:
                saved = read(self.state/"generated"/(Path(rel).stem+".json"), {})
                if saved.get("sha256") == h:
                    task = saved["task"]
                    row["generated_with"] = saved["model"]
            if task:
                row["request"] = task["tags"]
            if h in blocked or h in seen:
                row["reasons"] = ["与参考图、验证图或本批其他图重复"]
            else:
                try:
                    v, flags = self.extract(p, h)
                except (OSError, ValueError) as e:
                    row["reasons"] = ["图像读取失败 · "+str(e)]
                else:
                    d = self.engine().differences(v, vectors)
                    ranking = rank(d, refs, rule["scheme"])
                    if op in restricted:
                        flags = [*flags,"参考图识别不稳定，需要人工确认"]
                    # A close clothing/body match can conceal a changed head.
                    # When no calibrated rule is available, require independent
                    # agreement from a head crop of at least one target reference.
                    if rule.get("fallback") and ranking[0]["id"] == op:
                        head_best = min(float(d[j,0]) for j,ref in enumerate(refs) if ref["id"]==op)
                        row["best_head_distance"] = head_best
                        if head_best > BASE[self.model]:
                            flags = [*flags,"头部差异偏大，请核对耳、角、发型等身份特征"]
                    row.update(outcome(ranking, op, flags, rule, auto))
                    if not row["target"]:
                        row["decision"] = "blocked"
                    if row["decision"] != "blocked" and (rel, h) in manual:
                        row["manual"] = manual[rel, h]
            seen.add(h)
            with self.review_lock:
                if append_retry:
                    source = task["retry_of_sha256"]
                    row["retry_of_sha256"] = source
                    if row["decision"]!="blocked":
                        parents[source]["retried_by"] = rel
                rows.append(row)
                if stream is not None:
                    self.publish(row)
                    self.save(doc)
                    if update:
                        update(row)
        with self.review_lock:
            self.save(doc)
            self.live_report = None
        self.log(f"审核完成 · {len(rows)} 张，通过 {sum(final_status(r)=='accepted' for r in rows)} 张")
        return doc

    def decide(self, batch, index, value, *, live=False):
        with self.review_lock:
            doc = self.live_report if live else read(self.report)
            self._decide(doc, batch, index, value)

    def _decide(self, doc, batch, index, value):
        if not doc or batch != doc["batch"] or not (0 <= index < len(doc["rows"])):
            raise ValueError("批次已更新，请刷新页面")
        row = doc["rows"][index]
        if row["decision"] == "blocked" or value not in ["accepted", "rejected", None]:
            raise ValueError("此条记录不能修改")
        if digest(safe_path(self.root/"incoming", row["path"])) != row["sha"]:
            raise ValueError("图片已变化，请重新审核")
        revised = dict(row, manual=value)
        self.publish(revised)
        doc["rows"][index] = revised
        self.save(doc)

    def publish(self,row):
        """Only accepted images appear in the cumulative training manifest."""
        folder = self.root/"dataset"
        label = folder/"labels.jsonl"
        records = {x["source_sha256"]:x for x in jsonlines(label)}
        h = row["sha"]
        existing = records.get(h)
        if existing and existing["source"] != row["path"]:
            return
        if final_status(row) == "accepted":
            src = safe_path(self.root/"incoming",row["path"])
            if digest(src)!=h:
                raise ValueError("待审文件已经改变")
            dest = safe_path(folder, "images/"+row["id"]+"/"+h+".png")
            data = standard_png(src)
            check = hashlib.sha256(data).hexdigest()
            if not dest.exists():
                write(dest,data)
            elif digest(dest)!=check:
                raise ValueError("数据集文件已被修改，未覆盖")
            records[h] = dict(file=dest.relative_to(folder).as_posix(), character_id=row["id"],
                              width=SIZE,height=SIZE,sha256=check,source=row["path"],source_sha256=h,
                              verified_by="manual" if row.get("manual") else "ccip",
                              generated_with=row.get("generated_with"),
                              requested_tags_unverified=row.get("request",{}))
        elif existing:
            p=safe_path(folder,existing["file"])
            if p.exists() and digest(p)==existing["sha256"]:
                archive=self.state/"withdrawn"/(timestamp()+"-"+p.name)
                archive.parent.mkdir(exist_ok=True)
                p.replace(archive)
            del records[h]
        elif label.exists():
            return
        write(label,"".join(dump(v)+"\n" for v in records.values()))
