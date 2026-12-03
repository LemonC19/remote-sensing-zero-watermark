# 单图零水印特征提取接口

算法核心提供一个业务接口。上传一张图片，获得一份内容特征。原图入库和待查图查询使用相同接口。

业务系统把成果 ID、版本、权属等业务信息与原图特征关联保存。追溯时，业务系统获取待查图特征，用自己的数据库或检索索引匹配已保存的记录，再展示候选结果。

## 输入

`POST /v1/extract`，Content-Type 为 `application/json`。

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `image_base64` | 字符串 | 是 | 图片文件字节的标准 Base64，建议 PNG 或 JPEG。支持 8 位灰度或 RGB 图 |

例如请求体为 `{"image_base64": "<图片文件的Base64>"}`。成果 ID 和版本由业务系统在保存响应时关联。

## 输出

响应格式为 `{"features": {...}}`，以下字段均位于 `features` 内。

| 字段 | 含义与形状 |
| --- | --- |
| `schema_version`、`algorithm` | 特征格式版本 `1`，算法标识 `image-features-v1` |
| `model_sha256` | 检索模型的 SHA-256。服务未配置检索模型时为 `none` |
| `image_sha256` | 输入文件字节的 SHA-256 |
| `width`、`height` | 输入影像的像素宽高 |
| `global_fingerprint` | 全图 DCT 内容指纹，63 个布尔值 |
| `fingerprint_sample_side` | 局部窗口采样边长，当前为 128 |
| `projection` | 灰度投影轴，3 个数 |
| `regions` | 局部窗口，当前为 25×5，每行为中心 x、中心 y、尺度、半径、方向 |
| `local_fingerprints` | 每个局部窗口的 DCT 内容指纹，当前为 25×63 个布尔值 |
| `points` | SIFT 特征点，N×2，对应当前输入图像坐标 |
| `sift_descriptors` | SIFT 描述子，N×128，与 `points` 一一对应 |
| `retrieval_vectors` | 已归一化的检索向量，配置 SSCD 后为 19×512，未配置时为空数组 |

此输出直接描述图片内容，入库和查询时均独立从当前图片计算。它与原 v1.0 根据成果 ID、版本绑定的零水印登记记录使用不同的格式，应按 `algorithm` 和模型摘要维护索引。

## 业务对接

1. 原图入库时调用提取接口，保存完整 `features`，并关联业务成果 ID、版本。
2. 追溯时将待查图提交给相同接口，获取待查图特征。
3. 业务系统使用相同算法与模型版本的库内特征进行相似检索、候选匹配及业务判断。

配置 SSCD 后，第一个检索向量对应全图，后续 18 个向量对应两种尺度的局部瓦片。与原实验召回方式一致的查询方式是，用待查图的第一个向量与每份原图的 19 个向量分别计算余弦相似度，取最大值后排序。向量已经归一化，内积即余弦相似度。

DCT 指纹可用位一致率比较，文件摘要可用于字节级一致查询。裁剪与旋转会改变全图布局和局部网格，需结合检索向量或局部特征做匹配。SIFT 点坐标和描述子可供业务侧完成几何匹配。相似度阈值与误接收率需要按实际检索实现和业务数据验收。

此前 99.48% 的实测使用了候选原图像素重演。该统计不能直接用于本接口所返回特征的独立检索效果。本接口输出内容特征，具体来源判定由业务系统的检索与核验流程产生。

无效 Base64、不可解码的图片、缺少必填字段等返回 HTTP 422。成功响应为 HTTP 200。

## 启动

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-service.txt
.venv/bin/uvicorn core_api:app --host 0.0.0.0 --port 8000
```

Docker 配置已提供，构建与运行命令如下。

```bash
docker build -t zero-watermark-core:1.1 .
docker run --rm -p 8000:8000 zero-watermark-core:1.1
```

需要输出检索向量时，在部署时挂载冻结模型。

```bash
docker run --rm -p 8000:8000 \
  -e SSCD_MODEL_PATH=/models/sscd_disc_mixup.pt \
  -v /absolute/model-directory:/models:ro \
  zero-watermark-core:1.1
```

原实验权重 SHA-256 为 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`。模型只在服务启动时加载，调用者每次上传图片即可。 [SSCD 官方权重](https://github.com/facebookresearch/sscd-copy-detection#pretrained-models)

启动后可访问 `/docs` 查看请求和响应字段，通过 `/openapi.json` 获取 OpenAPI 文档，通过 `/health` 检查服务状态。

## 测试

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m unittest -v test_stateless_core test_archive_replay test_derivation_receipts
```
