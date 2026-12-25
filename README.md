# 遥感影像零水印特征服务

上传单图或 ZIP 提取零水印，调用比对接口即可对一组候选分别打分。服务使用 DCT 和多尺度 SIFT，在 CPU 上运行，无需训练或下载模型。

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
docker build -t zero-watermark-core:1.3.0 .
docker run -d --name zero-watermark-core \
  --restart unless-stopped -p 8000:8000 \
  zero-watermark-core:1.3.0
```

镜像包含运行所需的依赖，不需要挂载数据目录或配置数据库。部署机器只需支持 Docker；镜像按构建机器的架构生成，跨架构部署时指定目标平台，例如：

```bash
docker build --platform linux/amd64 -t zero-watermark-core:1.3.0 .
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

没有其他请求参数。支持 8 位灰度或 RGB 的 PNG、JPEG、BMP、WebP、TIFF，另支持无符号 16 位灰度或 RGB TIFF。成功时返回 HTTP 200，响应中的 `features` 是完整特征对象。缺少参数、Base64 错误或图片不支持时返回 HTTP 422。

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

## 上传 ZIP 批量提取

直接上传 ZIP 文件，表单字段为 `file`。服务按压缩包内顺序处理子目录中的图片，跳过普通非图片文件。

```bash
curl -fS -F 'file=@images.zip' http://localhost:8000/v1/extract/batch -o batch.json
```

遍历 `batch.json` 的 `results` 数组。成功项包含 `filename` 和完整的 `features`，失败项包含 `filename` 和 `error`。请逐项检查，HTTP 200 允许部分甚至全部图片解码失败。单包最多 32 张，ZIP 最大 64 MiB。详细限制见[接口说明](docs/API.md)。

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

## 一份待查水印与多份候选比对

业务系统通过自己的索引选出候选，向 `POST /v1/compare` 提交一份 `query_features` 和 1 至 32 份 `candidates`。两者均使用提取结果中的完整特征对象。服务不访问数据库，无需传入原图或成果 ID。

下面的 JavaScript 示例可以在服务的 `/docs` 页面控制台运行，参数分别为单图提取响应和批量提取响应。

```javascript
async function compare(query, batch) {
  const candidates = batch.results.filter(item => item.features)
  if (!candidates.length) return []
  const response = await fetch('/v1/compare', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      query_features: query.features,
      candidates: candidates.map(item => item.features),
      method: 'both'
    })
  })
  if (!response.ok) throw new Error(await response.text())
  const {results} = await response.json()
  return results.map(row => ({...row, filename: candidates[row.index].filename}))
}
```

也可以用 Python 标准库示例提交单图提取保存的 JSON 文件。

```bash
python3 -m examples.match --query query.features.json \
  --references original.features.json other.features.json --method both
```

返回的 `results` 与候选顺序一致，`index` 从 0 开始。默认 `both` 分别返回 `dct_score` 和 `sift_score`，也可指定 `dct` 或 `sift`。同一算法内分数越高表示越相似。两种分数尺度不同，不能直接相加或解释为正确概率。候选召回、阈值、归属判定及展示由业务侧负责。本版面向未经后处理的图片。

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
batch_extract.py       ZIP 批量提取
content_keypoints.py   多尺度局部特征
image_features.py      图片解码及 DCT 指纹
feature_match.py       DCT 和 SIFT 特征比较
Dockerfile             容器构建
requirements.txt       服务运行依赖
requirements-dev.txt   开发检查依赖
examples/              提取和比对 HTTP 调用示例
docs/                  接口字段及 OpenAPI 定义
tests/                 当前服务及匹配函数的检查
```
