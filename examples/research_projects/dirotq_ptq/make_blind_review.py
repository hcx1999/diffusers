import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from score_screening import read_run
from screening_plan import fingerprint


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>生成图片盲评</title><style>
body{font:16px system-ui;margin:24px auto;max-width:1200px;padding:0 16px;background:#f5f5f5;color:#222}
button,select{font:inherit;padding:8px;margin:6px} .pair{display:flex;gap:12px}.pair>div{width:50%}
img{width:100%;background:white}p{line-height:1.5}header{display:flex;align-items:center;justify-content:space-between}
</style><header><h2>生成图片盲评</h2><button onclick="download()">导出评分</button></header>
<p>两张图使用相同提示词和随机种子，左右顺序随机。分别判断画面观感和提示词符合程度；难以区分时选“相当”。
页面加载原始 1024 像素 PNG，点击图片可放大查看细节。完成后请点击“导出评分”保存结果。</p>
<div id="progress"></div><p id="prompt"></p>
<div class="pair"><div>A<a id="linkA" target="_blank"><img id="imageA"></a></div>
<div>B<a id="linkB" target="_blank"><img id="imageB"></a></div></div>
<div>画面观感（清晰度、细节、畸形）：<select id="visual" onchange="save()"><option value="">未评</option>
<option value="A">A 更好</option><option value="tie">相当</option><option value="B">B 更好</option><option value="unsure">无法判断</option></select></div>
<div>提示词符合程度：<select id="alignment" onchange="save()"><option value="">未评</option>
<option value="A">A 更好</option><option value="tie">相当</option><option value="B">B 更好</option><option value="unsure">无法判断</option></select></div>
<button onclick="move(-1)">上一组</button><button onclick="move(1)">下一组</button>
<script>
const data=__DATA__;
const key='dirotq-blind-'+data.plan_sha256;
let ratings={}, index=0;
try { ratings=JSON.parse(localStorage.getItem(key)||'{}')||{}; } catch {}
const el=id=>document.getElementById(id);
function show(){const r=data.items[index],rating=ratings[r.id]||{};
el('prompt').textContent=r.prompt;el('progress').textContent=`第 ${index+1}/${data.items.length} 组；已评分 ${Object.values(ratings).filter(r=>r.visual&&r.alignment).length} 组`;
for(const side of ['A','B']){el('image'+side).src=r[side];el('link'+side).href=r[side];}
for(const field of ['visual','alignment'])el(field).value=rating[field]||'';}
function save(){ratings[data.items[index].id]={visual:el('visual').value,alignment:el('alignment').value};try{localStorage.setItem(key,JSON.stringify(ratings));}catch{}}
function move(step){save();index=Math.max(0,Math.min(data.items.length-1,index+step));show();}
function download(){save();const blob=new Blob([JSON.stringify({plan_sha256:data.plan_sha256,ratings},null,2)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='blind-ratings.json';a.click();URL.revokeObjectURL(a.href);}
show();</script>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["plan", "fp16", "dirotq", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for mode in ["fp16", "dirotq"]:
        read_run(getattr(args, mode), plan, mode)
    args.output.mkdir(parents=True, exist_ok=False)
    images = args.output / "blind_images"
    images.mkdir()
    items = list(plan["evaluation"])
    rng = random.Random(20261212)
    rng.shuffle(items)
    page_items, answer_key = [], {}
    for index, item in enumerate(items):
        order = ["fp16", "dirotq"]
        rng.shuffle(order)
        row = {"id": item["id"], "prompt": item["prompt"]}
        answer_key[item["id"]] = {}
        for side, method in zip(["A", "B"], order):
            path = getattr(args, method) / "images" / (item["id"] + ".png")
            name = f"{index:03d}_{side}.png"
            shutil.copyfile(path, images / name)
            row[side] = "blind_images/" + name
            answer_key[item["id"]][side] = {
                "method": method,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        page_items.append(row)
    payload = json.dumps({"plan_sha256": fingerprint(plan), "items": page_items}, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    (args.output / "review.html").write_text(PAGE.replace("__DATA__", payload))
    (args.output / "answer_key.json").write_text(json.dumps(answer_key, indent=2) + "\n")
