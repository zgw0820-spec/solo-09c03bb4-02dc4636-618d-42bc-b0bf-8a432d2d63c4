# 质检线缺陷评分服务

质检线按缺陷分数挑出复检件。本服务用 FastAPI 接收工件特征向量，以 NumPy 运行
**固定门控**和**三个缺陷分类专家模型**：

1. 门控（softmax 线性层，权重启动时固定）为每条向量产出 3 个专家权重，
   挑选权重最高的两个专家，并按这两项权重之和重新归一化；
2. 向量被同时送入这两个专家，各专家是独立的小型 MLP（tanh 隐层 + sigmoid 输出），
   输出 0~1 的缺陷分数；
3. 两个专家都出分后，按归一化权重加权合成最终缺陷分数，
   达到 `REINSPECT_THRESHOLD`（默认 0.5）即标记 `reinspect=true`（建议复检）。

## 组批与排队规则

- 每个专家有**独立的等候队列**（容量 `EXPERT_QUEUE_MAX`，默认 32）和独立的消费者协程；
- 每个专家**同一时刻只推理一个批次**，每批不超过 `EXPERT_BATCH_SIZE`（默认 8）条，
  组批时最多额外等待 `BATCH_LINGER_MS`（默认 20ms）凑批；
- NumPy 推理在线程池中执行，不阻塞事件循环；
- **两个目标队列都有空位才受理**，样本在两边同时入队；任一队列满则整体拒绝
  （HTTP 503，`busy_experts` 指出忙的专家），**两边都不入队**；
- 专家可暂停/恢复：暂停期间不启动新批次、已入队样本保留；
  **不依赖该专家的样本照常出分**，恢复后积压样本继续处理；
- 样本状态：`queued`（已入队）→ `processing`（已有专家出分）→ `completed`（两分齐全）。

## 缺陷分数复算

质检值班员可对**已出最终分**的样本号发起复算，判断缺陷分数是否受同批输入影响：

- 按样本当时选中的两位专家，各自找到包含该样本的**原批**；
- 两位专家**各自独立开跑**：先按当时的输入顺序重跑整个原批，再单跑这个样本；
- 结果逐位列出每位专家的：原批号、批内样本号、原分、整批重跑分、单跑分
  （单跑分只对目标样本给出，其余位置为 `null`），并给出目标样本的
  线上原分 / 整批重跑合成 / 单跑合成；
- 每位专家**只留存最近 N 个成功的线上批次**（`ONLINE_BATCH_RETENTION`，默认 16），
  复算批次本身不计数、不留存；留存批次可通过 `/experts/{id}/batches` 查看；
- 缺任一原批（已被淘汰）则**拒绝**复算，并指出缺的是哪个专家的哪一批；
- **已受理的复算即使原批随后被淘汰也会跑完**（受理时已取原批快照）；
- 服务**一次只受理一轮复算**，再来返回 503 忙；
- 复算遵守专家的**暂停**和**单批上限**（按 `EXPERT_BATCH_SIZE` 切块）；
- 每位专家开始复算前先**处理自己等候中的线上样本**；两位专家各自有空就能开跑；
- 线上原分只用于比对；队列名额、批次计数与留存只按线上任务统计。

复算接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/recalcs` | 请求体 `{"sample_id": "..."}`，受理返回 202 + `recalc_id` |
| `GET` | `/recalcs/{recalc_id}` | 轮询复算状态与逐位结果 |
| `GET` | `/recalcs` | 列出本次进程内的复算任务 |
| `GET` | `/experts/{expert_id}/batches` | 查看该专家当前可查的留存线上批次 |

拒收状态码：样本不存在 404、尚未出最终分 409、原批已淘汰 422（带 `missing_batches`）、
已有复算在跑 503。


## 目录结构

```
app/
  config.py     # 环境变量配置
  models.py     # 固定门控 + 三个 NumPy 缺陷分类专家
  batching.py   # 专家组批工作线程、双队列受理、分数合成编排
  schemas.py    # API 模型
  main.py       # FastAPI 路由与生命周期
tests/
  test_service.py  # pytest 关键流程自测（含复算、淘汰、单轮、暂停/线上优先）
  smoke_http.py    # 对真实 uvicorn 进程的端到端冒烟脚本
  recalc_demo.py   # 复算演示：原批重跑 + 淘汰后拒收
Dockerfile
docker-compose.yml
requirements.txt
```

## 用 Docker Compose 启动

```bash
docker compose up --build -d
docker compose logs -f
curl http://localhost:8000/health
```

可调参数（见 `docker-compose.yml` 的 environment）：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `FEATURE_DIM` | 16 | 特征向量维度 |
| `EXPERT_BATCH_SIZE` | 8 | 每批最多条数 |
| `EXPERT_QUEUE_MAX` | 32 | 每个专家等候队列长度 |
| `BATCH_LINGER_MS` | 20 | 凑批等候毫秒数 |
| `INFERENCE_DELAY_MS` | 50 | 模拟推理耗时（毫秒） |
| `REINSPECT_THRESHOLD` | 0.5 | 复检分数门限 |
| `ONLINE_BATCH_RETENTION` | 16 | 每位专家留存最近 N 个成功的线上批次供复算查询 |

不用容器时的本地启动方式：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API 示例

### 1. 提交工件特征向量

```bash
curl -sS -X POST http://localhost:8000/samples \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.12, -0.83, 1.47, 0.05, -1.21, 0.66, 0.39, -0.54,
                  0.91, -0.27, 1.10, -0.68, 0.33, 0.74, -1.02, 0.48]}'
```

受理成功（HTTP 202）：

```json
{
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "queued",
  "selected_experts": [
    {"expert_id": 1, "raw_weight": 0.4714, "normalized_weight": 0.5463},
    {"expert_id": 0, "raw_weight": 0.3915, "normalized_weight": 0.4537}
  ],
  "queue_positions": {"1": 1, "0": 1}
}
```

目标队列满时拒收（HTTP 503，样本两边都未入队，可稍后重提）：

```json
{
  "detail": {
    "detail": "目标专家队列已满，样本被拒收（两边均未入队）",
    "busy_experts": [1],
    "selected_experts": [2, 1]
  }
}
```

### 2. 按号查分

```bash
curl -sS http://localhost:8000/samples/8c01337039fb409bb1d2b7f352cc8911
```

```json
{
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "completed",
  "selected_experts": [1, 0],
  "expert_scores": [
    {"expert_id": 1, "score": 0.4702, "normalized_weight": 0.5463, "done": true},
    {"expert_id": 0, "score": 0.4268, "normalized_weight": 0.4537, "done": true}
  ],
  "final_score": 0.4505,
  "reinspect": false,
  "detail": null
}
```

### 3. 暂停 / 恢复专家

```bash
# 暂停专家 0：不再启动新批次，已入队样本保留；不经过专家 0 的样本照常出分
curl -sS -X POST http://localhost:8000/experts/0/pause \
  -H 'Content-Type: application/json' -d '{"paused": true}'

# 恢复专家 0：积压样本继续处理
curl -sS -X POST http://localhost:8000/experts/0/pause \
  -H 'Content-Type: application/json' -d '{"paused": false}'
```

### 4. 查看专家队列与批次状态

```bash
curl -sS http://localhost:8000/experts
```

```json
[
  {"expert_id": 0, "paused": false, "queue_depth": 0, "queue_max": 32,
   "batch_size": 8, "running_batch": false, "total_batches": 4, "total_samples": 6}
]
```

## 自测

```bash
pip install pytest httpx
PYTHONPATH=. pytest tests/ -v
# 端到端冒烟（需先在本机起好服务）：
EXPERT_QUEUE_MAX=4 EXPERT_BATCH_SIZE=2 BATCH_LINGER_MS=0 \
  uvicorn app.main:app --port 8000 &
python tests/smoke_http.py
```

复算演示（需先起好服务；把留存窗口调小便于看到淘汰）：

```bash
ONLINE_BATCH_RETENTION=2 uvicorn app.main:app --port 8000 &
python tests/recalc_demo.py
```

## 复算 API 示例

```bash
# 对已出最终分的样本发起复算
curl -sS -X POST http://localhost:8000/recalcs \
  -H 'Content-Type: application/json' \
  -d '{"sample_id": "8c01337039fb409bb1d2b7f352cc8911"}'
```

```json
{
  "recalc_id": "b1eee2c41c1e4fe892e7ac3cefbcdf0c",
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "running",
  "selected_experts": [0, 2],
  "batch_ids": {"0": "E0-B0001", "2": "E2-B0001"}
}
```

轮询 `GET /recalcs/{recalc_id}`，完成后逐位结果如下（截取专家 0）：

```json
{
  "recalc_id": "b1eee2c41c1e4fe892e7ac3cefbcdf0c",
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "completed",
  "online_final_score": 0.404691,
  "results": {
    "online_final_score": 0.404691,
    "batch_rerun_final_score": 0.404691,
    "single_run_final_score": 0.404691,
    "expert_results": [
      {
        "expert_id": 0,
        "batch_id": "E0-B0001",
        "batch_size": 3,
        "batch_index": 0,
        "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
        "original_score": 0.448831,
        "batch_rerun_score": 0.448831,
        "single_run_score": 0.448831,
        "positions": [
          {"batch_id": "E0-B0001", "batch_index": 0,
           "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
           "original_score": 0.448831, "batch_rerun_score": 0.448831,
           "single_run_score": 0.448831, "is_target": true},
          {"batch_id": "E0-B0001", "batch_index": 1,
           "sample_id": "a01c7ba8806d4e54a3b85e9f35d683d5",
           "original_score": 0.316667, "batch_rerun_score": 0.316667,
           "single_run_score": null, "is_target": false}
        ]
      }
    ]
  }
}
```

原批已被淘汰时的拒收（HTTP 422）：

```json
{
  "detail": {
    "detail": "原批记录已被淘汰，无法复算",
    "missing_batches": [
      {"expert_id": 0, "batch_id": "E0-B0001"},
      {"expert_id": 2, "batch_id": "E2-B0001"}
    ],
    "missing_experts": [0, 2]
  }
}
```

```bash
# 查看某位专家当前可查的留存批次
curl -sS http://localhost:8000/experts/0/batches
```


## 说明与限制

- 模型权重由固定随机种子生成，重启后完全可复现；当前为 NumPy 参考实现，
  如需替换为真实训练权重，只需替换 `app/models.py` 中矩阵的初始化方式。
- 样本与队列状态保存在进程内存中，重启即清空，未做持久化与水平扩展。
- 样本号使用 UUID4，按号查分是内存字典查找；长期运行需要外加存储与淘汰策略。
- 复算只存取在进程内的留存批次（每专家最近 N 个），重启后不可复算旧样本。
