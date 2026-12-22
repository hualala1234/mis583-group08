"""依入口檔列出的順序執行，各步透過 state 交接資料。"""
import argparse
from pathlib import Path
from types import SimpleNamespace


def execute(steps, *, demo=False):
    names = [step.__name__.split('.')[-1] for step in steps]
    parser = argparse.ArgumentParser(description="MIS583 第八組穿搭實驗")
    parser.add_argument('--list', action='store_true', help='列出步驟與原始碼位置後結束')
    parser.add_argument('--until', choices=names, help='從頭執行到指定步驟（含）')
    if demo:
        parser.add_argument('--images', type=Path, help='放有 2 到 19 張單品圖的資料夾')
    args = parser.parse_args()
    state = SimpleNamespace(images=getattr(args, 'images', None))
    for number, (name, step) in enumerate(zip(names, steps), 1):
        print(f"[{number}/{len(steps)}] {step.__name__.replace('.', '/')}.py  {step.__doc__}", flush=True)
        if args.list:
            continue
        if step.run(state) is False or name == args.until:
            break
