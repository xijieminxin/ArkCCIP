"""Deterministic local task planning with operator-specific reference images."""
import hashlib
import random
from pathlib import Path

from pipeline import DEFAULT, dump, read, write, final_status
from vision import SIZE

def ref_priority(ref):
    p = Path(ref["path"])
    order = {"精一":0, "精零":1, "默认":2, "精二":3}
    grouped = len(p.parts)>=3 and p.parts[0]!=ref.get("id") and p.parts[1]==ref.get("id")
    return len(p.parts)-int(grouped), order.get(p.stem, 4), p.as_posix()


def plan(project, count=12, seed=42, retry=False, *, signature="", ref_count=2, retry_index=None, batch=None, priority_row=None):
    config = read(project.root/"prompts.json") or read(DEFAULT/"prompts.json")
    keys = ["pose", "background"]
    rows = [config[k] for k in keys]
    if not all(isinstance(v, list) and v and all(isinstance(s,str) and s.strip() for s in v) for v in rows):
        raise ValueError("prompts.json 各字段需要非空文本列表")
    total = 1
    for values in rows:
        total *= len(values)
    if not 1 <= count <= min(total, 1000):
        raise ValueError(f"每人任务数应在 1 到 {min(total,1000)} 之间")
    groups = {}
    for ref in project.checked_gallery()[0]["refs"]:
        groups.setdefault(ref["id"], []).append(ref)
    tasks = []
    jobs = [(op, count, "") for op in groups]
    if priority_row is not None:
        jobs = [(priority_row["id"], 1, priority_row["sha"])]
    elif retry:
        doc = read(project.report, {})
        if batch is not None and batch != doc.get("batch"):
            raise ValueError("批次已更新，请刷新页面")
        jobs = [(r["id"], 1, r["sha"]) for i,r in enumerate(doc.get("rows", []))
                if final_status(r)=="rejected" and not r.get("retried_by")
                and (retry_index is None or retry_index==i)]
        if not jobs:
            raise ValueError("当前没有尚未重生成的拒绝图片")
    for index, (op, amount, original) in enumerate(jobs,1):
        project.log(f"规划 {index}/{len(jobs)} · {op}")
        if op not in groups:
            raise ValueError("请确认使用审核时的干员库")
        group = groups[op]
        rng = random.Random(f"{op}-{seed}-{original}")
        refs = sorted(group, key=ref_priority)[:max(1,min(3,ref_count))]
        paths = [r["path"] for r in refs]
        hashes = [r["sha"] for r in refs]
        for combo in rng.sample(range(total), amount):
            tags = {}
            for k, options in zip(keys, rows):
                combo, idx = divmod(combo, len(options))
                tags[k] = options[idx]
            prompt = "keep the same character. Show the character {pose}. The setting is {background}.".format(**tags)
            task_id = hashlib.sha256(dump([op, hashes, prompt, seed, original, SIZE, signature]).encode()).hexdigest()[:20]
            tasks.append(dump(dict(id=task_id, character_id=op, prompt=prompt, tags=tags, refs=paths,
                                   sha256=hashes, seed=int(task_id[:8], 16) % (2**31),
                                   width=SIZE, height=SIZE, output=f"{op}/{task_id}.png", retry_of_sha256=original or None)))
    if priority_row is not None:
        import json
        return json.loads(tasks[0])
    filename = "retry.jsonl" if retry else "tasks.jsonl"
    write(project.state/filename, "\n".join(tasks)+"\n")
    project.log(f"已写入 {len(tasks)} 项 · state/{filename}，仅生成文本")
    return len(tasks)
