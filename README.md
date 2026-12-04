# 遥感影像零水印特征服务

上传一张图片，返回用于成果追溯的图像特征。服务使用 DCT 和多尺度 SIFT，在 CPU 上运行，无需训练或下载模型。

登记原图和查询待查图使用同一个提取接口。业务系统将原图特征与成果记录关联保存，查询时提取待查图特征，再与已保存的特征比较。

## Docker 部署

首次获取代码时，选择交付分支：

```bash
git clone --branch stateless-core --single-branch \
  https://github.com/LemonC19/remote-sensing-zero-watermark.git
cd remote-sensing-zero-watermark
```

在仓库根目录构建并启动服务：

```bash
docker build -t zero-watermark-core:1.1.0 .
docker run -d --name zero-watermark-core \
  --restart unless-stopped -p 8000:8000 \
  zero-watermark-core:1.1.0
```

镜像包含运行所需的依赖，不需要挂载数据目录或配置数据库。部署机器只需支持 Docker；镜像按构建机器的架构生成，跨架构部署时指定目标平台，例如：

```bash
docker build --platform linux/amd64 -t zero-watermark-core:1.1.0 .
```

检查服务：

```bash
curl http://localhost:8000/health
```

正常响应：

```json
{"status":"ok","algorithm":"image-features-v2","retrieval_enabled":false,"model_sha256":"none"}
```

接口调试页面为 `http://localhost:8000/docs`，机器可读接口定义为 `/openapi.json`。

## 提取一张图片的特征

接口为 `POST /v1/extract`，请求类型为 `application/json`。

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `image_base64` | 是 | 图片文件字节的标准 Base64，不包含 `data:image/...` 前缀 |

没有其他请求参数。支持 8 位灰度或 RGB 的 PNG、JPEG 图片。成功时返回 HTTP 200，响应中的 `features` 是完整特征对象。缺少参数、Base64 错误或图片不支持时返回 HTTP 422。

仓库提供只依赖 Python 标准库的调用示例。在仓库根目录执行：

```bash
python3 -m examples.extract /absolute/path/original.png \
  --url http://localhost:8000 \
  --output original.features.json
```

该文件保存完整 HTTP 响应，图像特征位于 `features` 字段。对待查图调用相同接口：

```bash
python3 -m examples.extract /absolute/path/query.png \
  --url http://localhost:8000 \
  --output query.features.json
```

完整输出字段、错误格式和匹配返回值见 [接口说明](docs/API.md)。

## 业务侧保存什么

登记一份成果时，建议保存以下记录：

| 内容 | 要求 | 用途 |
| --- | --- | --- |
| 成果 ID | 必填，由业务系统生成 | 将匹配结果关联到系统中的成果 |
| 完整 `features` 对象 | 必填，原样保存 | 后续比较所需的特征及格式、算法标识 |
| 成果版本号 | 按业务需要保存 | 同一成果存在多个版本时进行区分 |
| 登记时间、权属主体等业务信息 | 按业务需要保存 | 业务管理和展示 |
| 原图存储地址 | 可选 | 原图下载或预览 |

例如，在业务代码中组织一条记录：

```python
stored_record = {
    "asset_id": "RS-0001",
    "asset_version": "v1",
    "features": response["features"],
}
```

保存 `features` 时应保留全部字段和数值精度，包括 `schema_version`、`algorithm` 以及按行对应的 `points`、`sift_descriptors`、`point_colors`。可以使用 JSON 字段或序列化对象保存。成果 ID 和版本号不需要传给提取接口。

待查图的特征可以仅在本次查询中使用，是否保存由业务系统决定。后续特征比较不需要再次读取候选原图。

## 业务侧如何比较特征

`feature_match.py` 提供两个纯函数，业务系统可以直接集成：

```python
from feature_match import prepare_features, compare_features

reference = prepare_features(stored_record["features"])
query = prepare_features(query_response["features"])
result = compare_features(reference, query)
```

`result` 包含 `score` 及几何匹配证据。对候选成果分别比较后，可按 `score` 从高到低排序，并根据对应的成果 ID 返回业务结果。特征比较是相似度计算，应使用该匹配逻辑，不能通过整份 JSON 或文件摘要相等代替。

比较示例只读取已经保存的特征文件，在调用方执行：

```bash
python3 -m examples.match --query query.features.json \
  --references original.features.json other.features.json
```

提取示例只需 Python 标准库；比较示例需要 NumPy 和 OpenCV，可安装本仓库的 `requirements.txt`。分数用于候选排序，业务系统负责候选检索、匹配判定及结果展示。服务不管理成果记录或数据库，也不直接返回成果 ID。

本版对接范围为未经后处理图片的特征提取与匹配。图片格式、算法标识及特征格式应在业务侧保留，以便正确使用保存的记录。

## 本机运行与开发

使用 Python 3.11，在仓库根目录执行：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/uvicorn core_api:app --host 0.0.0.0 --port 8000
```

开发检查：

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
```

## 目录

```text
core_api.py            HTTP 服务入口
stateless_core.py      请求、响应及单图特征提取
content_keypoints.py   多尺度局部特征
image_features.py      图片解码及 DCT 指纹
feature_match.py       业务侧特征匹配函数
Dockerfile             容器构建
requirements.txt       服务运行依赖
requirements-dev.txt   开发检查依赖
examples/              提取与特征比较示例
docs/                  接口字段及 OpenAPI 定义
tests/                 当前服务及匹配函数的检查
```
