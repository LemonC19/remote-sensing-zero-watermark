# 单图零水印特征提取接口

算法服务上传一张图片，返回一份内容特征。原图入库与待查图查询使用相同接口。业务系统负责关联成果 ID、版本和权属信息，保存特征，并组织数据库检索及结果展示。

当前服务版本为 1.1.0，特征算法标识为 `image-features-v2`。默认使用 OpenCV 的对比度归一化、多尺度 SIFT 和 DCT。默认容器在 CPU 上运行，持久化由调用方实现。业务计算入口为 `POST /v1/extract`，另提供 `/health`、`/docs` 和 `/openapi.json`。

初版以未经后处理图片的特征提取与系统集成为验收范围。裁剪、缩放、旋转和压缩鲁棒性另行研究。默认不启用 SSCD，业务侧匹配示例使用局部特征；联合方案仅保留实验记录。

## 输入

请求使用 `Content-Type: application/json`。

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `image_base64` | 字符串 | 是 | 原始图片文件字节的标准 Base64 |

支持 8 位灰度或 RGB 图片，已验证 PNG、JPEG。服务从文件中解码像素。调用方将文件字节编码为 Base64 后发送。成果编号及版本在业务系统中关联保存。

## 输出

HTTP 200 的响应格式为 `{"features": {...}}`。以下字段位于 `features` 内。

| 字段 | 类型或形状 | 含义 |
| --- | --- | --- |
| `schema_version` | 整数 | JSON 格式版本，当前为 1 |
| `algorithm` | 字符串 | 当前固定为 `image-features-v2` |
| `model_sha256` | 字符串 | 可选 SSCD 模型的摘要，默认 `none` |
| `image_sha256` | 64 位十六进制字符串 | 输入文件字节的 SHA-256 |
| `width`、`height` | 整数 | 输入图像像素宽高 |
| `global_fingerprint` | 63 个布尔值 | 全图 DCT 内容指纹 |
| `fingerprint_sample_side` | 整数 | 局部 DCT 窗口采样边长，当前为 128 |
| `projection` | 3 个数 | 局部 DCT 使用的 BGR 灰度投影轴 |
| `regions` | 25×5 | 局部 DCT 窗口，每行为中心 x、中心 y、尺度、半径、方向 |
| `local_fingerprints` | 25×63 个布尔值 | 各窗口的 DCT 内容指纹 |
| `points` | N×2 | 增强多尺度 SIFT 点的 x、y，已映射回输入图坐标 |
| `sift_descriptors` | N×128 | 与点对应的 SIFT 描述子 |
| `point_colors` | N×3 | 对应点邻域在原始像素中的 B、G、R 均值 |
| `retrieval_vectors` | 数组 | 默认空数组。启用 SSCD 时为 19×512 的归一化检索向量 |

N 随图像内容变化，最多 2,048 个。纯色等内容可能返回 N=0。特征提取成功表示完成计算，来源匹配与歧义处理由业务流程产生。

`image_sha256` 仅描述原始文件字节的一致性；元数据或编码改变可能使其变化。`feature_match.py` 的图像特征评分不使用该摘要，摘要一致性校验不计作零水印特征识别的准确率。

`points`、`sift_descriptors` 和 `point_colors` 按行对应，应成套保存。它们与 `regions` 的网格窗口采用独立的采样位置。算法版本不同的特征应分别维护。SSCD 检索索引还应区分 `model_sha256`。

## 业务系统对接

入库时调用接口，保存 `features` 并关联业务 ID、版本。查询时再次调用接口，将待查特征与库中保存的特征进行检索和比较。

仓库的 `feature_match.py` 提供可用于业务侧的纯函数示例。它接收两份已经提取的特征，输出几何匹配证据。可先在业务侧进行候选召回，再调用示例进行候选排序。

```python
from feature_match import compare_features, prepare_features

# reference_features 和 query_features 均为 HTTP 响应中的 features 对象。
reference = prepare_features(reference_features)
query = prepare_features(query_features)
evidence = compare_features(reference, query)
```

返回字段包括 `score`、`inliers`、`matches`、`descriptor_distance`、`color_error` 和 `affine`。`affine` 为候选原图坐标到待查图坐标的 2×3 仿射矩阵。无有效几何匹配时分数为 0，其余证据可能为空。

示例使用互为最近邻的 RootSIFT 匹配及 RANSAC 几何核验，用内点数量、描述子距离和颜色差异组成排序分数。分数用于比较候选，不同图像的特征点数量也会影响分数。来源自动确认阈值应在业务数据上验收。现有实验的校准阈值和库外误接收计数随验收报告提供。

可运行以下客户端示例，演示调用接口和在调用方内存中比较候选。

```bash
python client_example.py --url http://localhost:8000 \
  --references original-A.png original-B.png --query suspicious.jpg
```

客户端与匹配示例位于容器外，业务系统可以按自己的存储和索引方式集成。匹配示例使用 NumPy 和 OpenCV。

## 错误

缺少图片、无效 Base64、不可解码的图片、位深或通道数不支持等输入错误，返回 HTTP 422，响应包含 `detail`。默认接口接收文件字节编码，成功时返回 JSON。

## 默认 CPU Docker 部署

```bash
docker build -t zero-watermark-core:1.1.0 .
docker run --rm -p 8000:8000 zero-watermark-core:1.1.0
```

使用交付镜像文件时，先加载与服务器架构对应的文件，再启动。

```bash
docker load -i zero-watermark-core-1.1.0-amd64.tar.gz
docker run --rm -p 8000:8000 zero-watermark-core:1.1.0-amd64
```

ARM 服务器使用 `arm64` 对应镜像。检查服务可访问 `http://localhost:8000/health`。接口试调用页面位于 `/docs`，机器可读字段定义位于 `/openapi.json`。服务的健康响应包含算法版本、是否启用 SSCD 和模型摘要。

默认部署应返回 `retrieval_enabled: false`、`model_sha256: "none"`。启动默认服务时不配置 `SSCD_MODEL_PATH`，无需下载模型。两幅 HLS 样图在同一 macOS CPU 环境的预热测量中，默认特征提取及 JSON 序列化中位耗时约 0.093 秒/张；目标服务器的时延和并发能力应单独测量。 [性能明细](evaluation/research/sscd-fusion/latency-comparison.json)

## 研究用途：可选 SSCD 向量

该配置只增加检索向量输出，现有业务侧示例仍按局部特征评分。SSCD 联合评分实验不属于初版默认交付路径。同环境样例加入 19 个图块的 SSCD 提取后约为 2.99 秒/张，相关结果见验收记录。

需要全局及瓦片向量索引时，可在构建阶段启用 SSCD，并在启动时提供模型。

```bash
docker build --build-arg INCLUDE_SSCD=true -t zero-watermark-core:1.1.0-sscd .
docker run --rm -p 8000:8000 \
  -e SSCD_MODEL_PATH=/models/sscd_disc_mixup.pt \
  -v /absolute/model-directory:/models:ro \
  zero-watermark-core:1.1.0-sscd
```

第一个向量对应全图，后续 18 个向量对应两种尺度的瓦片。业务侧可用待查图的全图向量与每份原图的 19 个向量计算余弦相似度，取最大值排序。向量均已归一化，内积即余弦相似度。

原实验权重 SHA-256 为 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`。本机 Python 环境可安装 `requirements-model.txt` 后配置同一环境变量。模型在启动时加载，调用输入仍为一张图片。 [SSCD 官方权重](https://github.com/facebookresearch/sscd-copy-detection#pretrained-models)

## 本机运行及测试

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-service.txt
.venv/bin/uvicorn core_api:app --host 0.0.0.0 --port 8000
```

开发和历史原型测试使用测试依赖。

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m unittest -v \
  test_stateless_core test_feature_match test_archive_replay test_derivation_receipts
```

此前 99.48% 的实测包含原图重演。当前接口的独立特征检索结果以本版本的验收报告为准。局部 DCT 指纹、相似度分数和候选排序都需要结合明确的匹配流程使用。
