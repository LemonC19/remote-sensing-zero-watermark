# 遥感影像零水印特征服务

服务提供图像特征提取和特征比较两个 HTTP 接口，使用 DCT 和多尺度 SIFT，在 CPU 上运行，无需训练或下载模型。

登记原图和查询待查图使用同一个提取接口。业务系统将原图特征与成果记录关联保存，查询时提取待查图特征，再调用比较接口与已保存的特征比较。业务系统只需发送 HTTP/JSON 请求，无需安装 Python、NumPy 或 OpenCV。

## Docker 部署

首次获取代码时，选择交付分支：

```bash
git clone --branch stateless-core --single-branch \
  https://github.com/LemonC19/remote-sensing-zero-watermark.git
cd remote-sensing-zero-watermark
```

在仓库根目录构建并启动服务：

```bash
docker build -t zero-watermark-core:1.2.0 .
docker run -d --name zero-watermark-core \
  --restart unless-stopped -p 8000:8000 \
  zero-watermark-core:1.2.0
```

镜像包含运行所需的依赖，不需要挂载数据目录或配置数据库。部署机器只需支持 Docker；镜像按构建机器的架构生成，跨架构部署时指定目标平台，例如：

```bash
docker build --platform linux/amd64 -t zero-watermark-core:1.2.0 .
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

业务记录由 `asset_id`、按需保存的 `asset_version` 和完整 `features` 对象组成，其中 `features` 直接取自提取接口响应中的同名字段。

保存 `features` 时应保留全部字段和数值精度，包括 `schema_version`、`algorithm` 以及按行对应的 `points`、`sift_descriptors`、`point_colors`。可以使用 JSON 字段或序列化对象保存。成果 ID 和版本号不需要传给提取接口。

待查图的特征可以仅在本次查询中使用，是否保存由业务系统决定。后续特征比较不需要再次读取候选原图。

## 调用特征比较接口

接口为 `POST /v1/compare`，请求类型为 `application/json`。

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `reference_features` | 是 | 业务系统登记时保存的完整 `features` 对象 |
| `query_features` | 是 | 待查图提取响应中的完整 `features` 对象 |

两个值都直接传 JSON 对象，无需转成字符串或 Base64，不需要再次上传原图，也无需传入成果 ID。以服务端 JavaScript 调用为例：

```javascript
const comparisonResponse = await fetch("http://localhost:8000/v1/compare", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    reference_features: storedRecord.features,
    query_features: queryResponse.features
  })
});
if (!comparisonResponse.ok) {
  throw new Error(`特征比较失败：HTTP ${comparisonResponse.status}`);
}
const result = await comparisonResponse.json();
```

Java、Go、C# 等业务系统按相同字段发送 HTTP 请求即可。成功响应直接包含 `score`、`inliers`、`matches`、`descriptor_distance`、`color_error` 和 `affine`。无有效匹配证据时正常返回 HTTP 200，`score` 为 0；参数错误返回 HTTP 422。

业务系统对候选成果分别调用该接口，按 `score` 从高到低排序，并根据自己保存的成果 ID 返回业务结果。服务只处理本次传入的两份特征，不存储或检索成果记录。分数用于候选排序，匹配判定及结果展示由业务系统负责。

仓库也提供只使用 Python 标准库的 HTTP 调用示例：

```bash
python3 -m examples.match --url http://localhost:8000 \
  --query query.features.json \
  --references original.features.json other.features.json
```

示例读取已保存的 JSON 特征文件并请求比较接口，算法计算在 Docker 服务内完成。使用这些命令行示例才需要客户端具备 Python 环境，业务系统可直接使用自己的开发语言调用接口。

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
feature_match.py       服务内的特征比较算法
Dockerfile             容器构建
requirements.txt       服务运行依赖
requirements-dev.txt   开发检查依赖
examples/              仅依赖标准库的 HTTP 调用示例
docs/                  接口字段及 OpenAPI 定义
tests/                 当前服务及匹配函数的检查
```
