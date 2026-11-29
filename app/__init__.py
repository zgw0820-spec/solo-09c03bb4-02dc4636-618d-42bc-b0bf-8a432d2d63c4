"""质检线缺陷评分服务。

模块组成：
- models:      固定门控 + 三个 NumPy 缺陷分类专家
- batching:    每个专家独立的组批推理工作线程与编排器
- schemas:     API 请求/响应模型
- main:        FastAPI 路由与生命周期
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
