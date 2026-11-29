"""复算演示：原批重跑 + 淘汰后拒收。

适合对真实 uvicorn / docker compose 起的服务运行：

    python tests/recalc_demo.py
    # 或指定演示用的小留存：
    # docker compose 中 ONLINE_BATCH_RETENTION=2 时淘汰演示更容易触发

流程：
1. 提交一批 6 条样本，等它们全部出分（线上原分）；
2. 对第一条样本发起复算，轮询到完成，打印每位专家逐位的
   原批号 / 批内样本号 / 原分 / 整批重跑分 / 单跑分；
3. 继续提交若干新批次，把原批挤出留存窗口；
4. 再次对同一条样本发起复算，应被 422 拒绝并指出缺哪一批。
"""

import json
import random
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def _request(method, path, payload=None, retries=40):
    data = json.dumps(payload).encode() if payload is not None else None
    for _ in range(retries):
        try:
            req = urllib.request.Request(
                BASE + path,
                data=data,
                headers={"Content-Type": "application/json"},
                method=method,
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read()), resp.status
        except urllib.error.HTTPError as e:
            return json.loads(e.read()), e.code
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(0.25)
    raise RuntimeError("服务不可达")


def post(path, payload):
    return _request("POST", path, payload)


def get(path):
    return _request("GET", path)


def wait_completed(sid, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body, _ = get(f"/samples/{sid}")
        if body["status"] == "completed":
            return body
        time.sleep(0.03)
    raise AssertionError(f"{sid} 未完成")


def wait_recalc(recalc_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body, _ = get(f"/recalcs/{recalc_id}")
        if body["status"] != "running":
            return body
        time.sleep(0.05)
    raise AssertionError(f"复算 {recalc_id} 未结束")


def show_recalc(recalc):
    print(f"\n复算 {recalc['recalc_id']} 状态={recalc['status']}")
    results = recalc["results"]
    print(
        "目标样本线上原分={:.6f}  整批重跑合成={:.6f}  单跑合成={:.6f}".format(
            results["online_final_score"],
            results["batch_rerun_final_score"],
            results["single_run_final_score"],
        )
    )
    for expert in results["expert_results"]:
        print(
            f"  专家 {expert['expert_id']}  原批={expert['batch_id']}  "
            f"批大小={expert['batch_size']}"
        )
        print("    原批号       位  样本号                     原分      整批重跑  单跑")
        for p in expert["positions"]:
            single = p["single_run_score"]
            single_txt = f"{single:.6f}" if single is not None else "-"
            mark = " <-目标" if p["is_target"] else ""
            print(
                f"    {p['batch_id']:<12}{p['batch_index']:<4}"
                f"{p['sample_id']:<27}{p['original_score']:<10.6f}"
                f"{p['batch_rerun_score']:.6f}  {single_txt}{mark}"
            )


def main():
    rng = random.Random(7)

    print("1) 提交 6 条样本，等待线上出分")
    ids = []
    for _ in range(6):
        body, code = post("/samples", {"vector": [rng.gauss(0, 1) for _ in range(16)]})
        assert code == 202, body
        ids.append(body["sample_id"])
    finals = [wait_completed(sid) for sid in ids]
    target_id = ids[0]
    print(f"   目标样本 {target_id} 线上原分 {finals[0]['final_score']:.6f}")

    print("2) 发起复算（整批重跑 + 单跑）")
    body, code = post("/recalcs", {"sample_id": target_id})
    assert code == 202, (code, body)
    recalc = wait_recalc(body["recalc_id"])
    show_recalc(recalc)

    print("\n3) 继续提交新批次，挤出留存窗口（需 ONLINE_BATCH_RETENTION 较小）")
    for _ in range(40):
        post("/samples", {"vector": [rng.gauss(0, 1) for _ in range(16)]})
    time.sleep(1.0)
    experts, _ = get("/experts")
    print("   当前留存批次数:", {e["expert_id"]: e["retained_batches"] for e in experts})

    print("4) 再次对同一条样本发起复算，预期因原批淘汰被拒")
    body, code = post("/recalcs", {"sample_id": target_id})
    print(f"   HTTP {code}: {json.dumps(body, ensure_ascii=False)}")
    if code == 422:
        missing = body["detail"]["missing_batches"]
        print("   缺少的原批:", missing)
    else:
        print("   （留存窗口仍覆盖原批，未触发淘汰；调小 ONLINE_BATCH_RETENTION 再试）")


if __name__ == "__main__":
    main()
