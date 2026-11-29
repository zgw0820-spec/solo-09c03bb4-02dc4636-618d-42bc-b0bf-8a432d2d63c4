"""端到端冒烟：暂停隔离 + 恢复排空（对真实 uvicorn 进程发 HTTP 请求）。"""

import json
import random
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def _request(method, path, payload=None, retries=20):
    data = json.dumps(payload).encode() if payload is not None else None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE + path, data=data,
                headers={"Content-Type": "application/json"}, method=method,
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read()), e.code
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(0.25)
    raise RuntimeError("服务不可达")


def post(path, payload):
    return _request("POST", path, payload)


def get(path):
    return _request("GET", path)


def wait_status(sid, target, timeout=8.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = get(f"/samples/{sid}")
        if last["status"] == target:
            return last
        time.sleep(0.05)
    raise AssertionError(f"{sid} 未进入 {target}，最后状态 {last}")


def main():
    # 只恢复专家 1、2，专家 0 保持暂停
    post("/experts/0/pause", {"paused": True})
    post("/experts/1/pause", {"paused": False})
    post("/experts/2/pause", {"paused": False})

    rng = random.Random(0)

    # 找一个只路由到 1、2 的向量
    ind_sid = None
    for _ in range(300):
        v = [rng.gauss(0, 1) for _ in range(16)]
        r = post("/samples", {"vector": v})
        ids = [x["expert_id"] for x in r["selected_experts"]]
        if 0 not in ids:
            ind_sid = r["sample_id"]
            break
    assert ind_sid, "找不到不经过专家 0 的样本"

    # 找一个依赖专家 0 的向量（队列可能满，循环到被受理）
    dep_sid = None
    for _ in range(300):
        v = [rng.gauss(0, 1) for _ in range(16)]
        r = post("/samples", {"vector": v})
        if isinstance(r, tuple):  # 503 等
            time.sleep(0.1)
            continue
        ids = [x["expert_id"] for x in r["selected_experts"]]
        if 0 in ids:
            dep_sid = r["sample_id"]
            break
    assert dep_sid, "无法受理依赖专家 0 的样本"

    st = wait_status(ind_sid, "completed")
    print("不依赖专家0的样本 ->", st["status"],
          "专家:", st["selected_experts"], "分数:", round(st["final_score"], 4))

    time.sleep(0.3)
    dep_before = get(f"/samples/{dep_sid}")
    print("依赖专家0的样本（专家0仍暂停）->", dep_before["status"])
    assert dep_before["status"] != "completed"

    post("/experts/0/pause", {"paused": False})
    st2 = wait_status(dep_sid, "completed")
    print("恢复专家0后 ->", st2["status"], "分数:", round(st2["final_score"], 4),
          "复检:", st2["reinspect"])

    time.sleep(0.5)
    experts = get("/experts")
    print("最终专家状态:")
    for e in experts:
        print("  expert", e["expert_id"], "depth:", e["queue_depth"],
              "paused:", e["paused"], "batches:", e["total_batches"],
              "samples:", e["total_samples"])
    assert all(e["queue_depth"] == 0 for e in experts)


if __name__ == "__main__":
    main()
