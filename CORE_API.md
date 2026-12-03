# 无状态零水印核心接口

算法服务接收图片与参数，返回计算结果。业务系统保存原图、零水印记录及其业务关联，并在追溯时找出候选，将记录交给算法核验。每次调用使用的记录都由业务系统提供，重启服务后可以直接继续调用。

生产入口为 `core_api.py`，共两个计算接口，另有 `/health` 和 `/docs`。共享算法位于 `watermark_core.py`，沿用 v1.0 的 DCT/SIFT 核验和归档像素重演。镜像只复制计算所需模块，运行时为 CPU 推理。

## 提取记录

`POST /v1/extract`，Content-Type 为 `application/json`。

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `image_base64` | 字符串 | 是 | 原始图片文件字节的标准 Base64，建议 PNG 或 JPEG。支持 8 位灰度或 RGB 图片 |
| `asset_id` | 非空字符串 | 是 | 业务系统分配的成果 ID |
| `version` | 非空字符串 | 是 | 业务系统分配的成果版本 |

返回对象为 `{"record": ...}`。业务系统将完整 `record` 作为 JSON 保存，核验时原样回传。记录内各字段如下。

| 字段 | 含义 |
| --- | --- |
| `schema_version`、`algorithm` | 序列化版本 `1` 和算法标识 `dct-sift-v1` |
| `asset_id`、`version` | 原始成果的业务身份 |
| `original_sha256` | 服务根据原始文件字节计算的 SHA-256 |
| `policy` | 本条记录使用的窗口采样配置、重试选项、阈值及模型摘要 |
| `projection` | 用于后续核验的灰度投影轴 |
| `regions`、`watermarks` | 局部区域及其 63 位零水印 |
| `points`、`sift_descriptors` | 定位特征点与描述子 |
| `retrieval_vectors` | 配置 SSCD 后返回多尺度检索向量，未配置时为空数组 |

默认配置为 `oversample_retry`，阈值为 `59/63`，与原型选用的配置一致。所有算法字段共同构成一条记录，应成套保存与使用。记录的真实性与成果身份关联由业务系统维护。

## 核验一条候选

`POST /v1/verify`，Content-Type 为 `application/json`。

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `image_base64` | 字符串 | 是 | 待查图片文件字节的标准 Base64 |
| `record` | 对象 | 是 | 该候选原图提取时返回的完整记录 |
| `original_image_base64` | 字符串 | 可选 | 候选原始文件的标准 Base64。提供时先核对记录中的原图摘要，然后使用像素重演核验 |

调用方式和结果依据如下。

| 输入条件 | 核验方式 |
| --- | --- |
| 查询文件摘要与记录原图摘要相同 | 返回 `confirmed`，证据为 `original_sha256` |
| 文件摘要不同，提供了候选原图 | 按 v1.0 支持的加工链重演。成功返回 `candidate_review`，失败返回 `no_match`，证据为 `archive_pixel_replay` |
| 文件摘要不同，提供了候选记录 | 用 SIFT 对齐及局部零水印核验。通过返回 `candidate_review`，否则返回 `no_match`，证据为 `pixel_verification` |

第二行在提供原图时优先适用。候选原图与记录摘要不一致会返回 HTTP 422。无效 Base64、不可解码的图片、记录字段或形状错误等也返回 HTTP 422，与成功完成计算后得到的 `no_match` 分开处理。

成功核验请求统一返回三个字段。

| 字段 | 含义 |
| --- | --- |
| `status` | `confirmed`、`candidate_review` 或 `no_match` |
| `source` | 本次送入核验的候选身份，含 ID、版本、原图摘要。此字段在 `no_match` 时仍描述被核验候选，应结合 `status` 使用 |
| `evidence` | 核验方式及详细指标 |

特征核验的 `evidence` 可能包含 `score`、`usable`、`inliers`、`recovered_code` 等字段。`score` 是 63 位水印的位一致比例，范围为 0–1。定位失败等情形会返回空分数。归档重演返回 `exact_replay` 和重演参数。分数、位一致与像素重演均作为核验证据，相似度不能作为正确来源概率。

该接口判断本次候选是否满足核验条件。业务系统有多个候选时，可逐条调用，再聚合结果。多个成果记录对应相同原图或多个候选命中时，由业务系统处理来源歧义。

## 业务系统的调用顺序

1. 成果入库时提交原图、ID、版本到 `/v1/extract`。
2. 业务系统保存响应里的完整 `record`，并维护原始文件。
3. 来源待查时，业务系统读取候选记录，把待查图、候选 `record` 和可选候选原图交给 `/v1/verify`。
4. 根据各候选的 `status` 和 `evidence` 展示结果。

小规模数据可在业务系统中逐条核验。需要检索时，可在部署中配置 `SSCD_MODEL_PATH`，提取接口会返回 19 个 512 维向量。第一个向量对应全图，后续为局部瓦片。业务系统为登记向量建立索引，调用同一个提取接口获取待查图向量，用第一个全图向量召回候选后再核验。提取待查图时可传入临时的 ID、版本，仅将其中的 `retrieval_vectors` 用于检索。索引选型、全库召回性能和候选聚合属于业务系统集成工作。

此前 99.48% 的验收使用归档原图重演，该数值覆盖特定加工集合。仅用特征记录的核验应单独评估。同地跨传感器难负样本中，原 v1.0 的单窗 DCT 误接收较高，适合提供候选证据。任意裁剪、缩放、旋转与压缩的混合链路仍有漏检。

## 运行与部署

本机运行。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-service.txt
.venv/bin/uvicorn core_api:app --host 0.0.0.0 --port 8000
```

Docker 运行。

```bash
docker build -t zero-watermark-core:1.1 .
docker run --rm -p 8000:8000 zero-watermark-core:1.1
```

可选检索权重通过只读挂载提供。

```bash
docker run --rm -p 8000:8000 \
  -e SSCD_MODEL_PATH=/models/sscd_disc_mixup.pt \
  -v /absolute/model-directory:/models:ro \
  zero-watermark-core:1.1
```

原实验使用的模型 SHA-256 为 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`。模型只在服务启动时加载。 [SSCD 官方权重](https://github.com/facebookresearch/sscd-copy-detection#pretrained-models)

启动后访问 `http://localhost:8000/docs` 查看生成的字段定义和试调用页面，访问 `/openapi.json` 获取 OpenAPI 文档。请求体采用 Base64 JSON，可由现有系统直接发送文件字节。 [FastAPI 请求体说明](https://fastapi.tiangolo.com/tutorial/body/)

测试命令如下。

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m unittest -v test_stateless_core test_archive_replay test_derivation_receipts
```
