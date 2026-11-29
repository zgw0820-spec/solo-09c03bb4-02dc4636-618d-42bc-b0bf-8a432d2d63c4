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

## 目录结构

```
app/
  config.py     # 环境变量配置
  models.py     # 固定门控 + 三个 NumPy 缺陷分类专家
  batching.py   # 专家组批工作线程、双队列受理、分数合成编排
  schemas.py    # API 模型
  main.py       # FastAPI 路由与生命周期
tests/
  test_service.py  # pytest 关键流程自测
  smoke_http.py    # 对真实 uvicorn 进程的端到端冒烟脚本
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

## 说明与限制

- 模型权重由固定随机种子生成，重启后完全可复现；当前为 NumPy 参考实现，
  如需替换为真实训练权重，只需替换 `app/models.py` 中矩阵的初始化方式。
- 样本与队列状态保存在进程内存中，重启即清空，未做持久化与水平扩展。
- 样本号使用 UUID4，按号查分是内存字典查找；长期运行需要外加存储与淘汰策略。
