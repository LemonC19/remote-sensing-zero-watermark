# 接口说明

服务版本为 `1.2.0`，图像特征算法标识为 `image-features-v2`。提供特征提取和特征比较两个 HTTP 接口。原图和待查图使用同一个提取接口，成果身份、存储及候选检索由业务系统管理。

## HTTP 接口

| 方法与路径 | 用途 |
| --- | --- |
| `POST /v1/extract` | 输入一张图片，返回图像特征 |
| `POST /v1/compare` | 输入两份已提取的特征，返回比较分数和证据 |
| `GET /health` | 检查服务运行状态 |
| `GET /docs` | 在线接口调试页面 |
| `GET /openapi.json` | OpenAPI 定义 |

静态接口定义见 [openapi.json](openapi.json)。

## 提取请求

请求头为 `Content-Type: application/json`。

```json
{"image_base64":"图片文件字节的标准Base64字符串"}
```

`image_base64` 是唯一必填参数，无可选参数。不包含 Data URL 前缀，不接受额外业务字段。支持 PNG、JPEG，图片必须是 8 位灰度或 RGB；带透明通道或 16 位像素的图片需由调用方先转换为支持的输入。

## 提取响应

成功返回 HTTP 200，响应结构为 `{"features": {...}}`。以下字段均在 `features` 内，业务侧应完整保存。

| 字段 | 类型或形状 | 含义 |
| --- | --- | --- |
| `schema_version` | 整数，当前为 1 | 特征 JSON 格式标识 |
| `algorithm` | 字符串 | 固定为 `image-features-v2` |
| `model_sha256` | 字符串 | 本版固定为 `none`，不加载外部模型 |
| `image_sha256` | 64 位十六进制字符串 | 输入文件字节的 SHA-256 |
| `width`、`height` | 整数 | 输入图片像素宽高 |
| `fingerprint_sample_side` | 整数，当前为 128 | 局部 DCT 采样边长 |
| `global_fingerprint` | 63 个布尔值 | 全图 DCT 内容指纹 |
| `projection` | 3 个数 | 局部 DCT 的 B、G、R 投影轴 |
| `regions` | M×5 | DCT 窗口的中心 x、中心 y、尺度、半径、方向 |
| `local_fingerprints` | M×63 个布尔值 | 各窗口的 DCT 内容指纹 |
| `points` | N×2 | 局部关键点的 x、y，坐标相对于输入图 |
| `sift_descriptors` | N×128 | 与关键点对应的局部描述子 |
| `point_colors` | N×3 | 对应关键点邻域的 B、G、R 均值 |
| `retrieval_vectors` | 数组 | 本版固定为空数组 |

通常 M 为 25，N 随图像内容变化，最多为 2,048。纯色或缺少纹理的图片可以返回 N=0。各数组按行对应：`points`、`sift_descriptors`、`point_colors` 必须成套保存；`regions` 与 `local_fingerprints` 也必须成套保存。

`image_sha256` 用于文件一致性记录。即使图片视觉内容相同，重新编码或修改元数据也可能改变该值。特征比较接口使用图像特征计算分数，不以文件摘要相等替代特征比较。

## 健康响应

```json
{
  "status": "ok",
  "algorithm": "image-features-v2",
  "retrieval_enabled": false,
  "model_sha256": "none"
}
```

## 错误响应

缺少图片、无效 Base64、图片不可解码、位深或通道数不支持、额外请求字段等输入错误返回 HTTP 422，响应包含 `detail`。`detail` 对于参数校验错误可能是数组，对于图片解码错误可能是字符串，调用方应先根据 HTTP 状态码处理。

## 比较特征：POST /v1/compare

请求头为 `Content-Type: application/json`。

| 请求字段 | 必填 | 类型 | 含义 |
| --- | --- | --- | --- |
| `reference_features` | 是 | 完整特征对象 | 原图登记时保存的 `features` |
| `query_features` | 是 | 完整特征对象 | 待查图提取响应中的 `features` |

这两个字段的对象结构与提取响应中的 `features` 相同，直接传对象，不传整个提取响应外壳、不传 JSON 字符串或 Base64。不需要图片、成果 ID 或版本等业务参数，无可选参数。

服务在内存中完成比较，只使用这次请求的两份特征，不读取原图、不访问数据库。算法和格式标识必须匹配当前支持的值。局部点、描述子及颜色数组的行数必须一致，每个描述子必须有 128 个非负有限数值。

成功返回 HTTP 200，以下字段直接位于响应顶层：

| 返回字段 | 含义 |
| --- | --- |
| `score` | 候选排序分数，越高表示匹配证据越强 |
| `inliers` | 满足几何关系的匹配点数量 |
| `matches` | 通过局部描述子筛选的匹配数量 |
| `descriptor_distance` | 几何内点的描述子距离中位数 |
| `color_error` | 几何内点邻域的颜色差异中位数 |
| `affine` | 候选原图坐标到待查图坐标的 2×3 变换矩阵 |

无有效匹配证据也属于成功完成比较，返回示例如下：

```json
{
  "score": 0.0,
  "inliers": 0,
  "matches": 0,
  "descriptor_distance": null,
  "color_error": null,
  "affine": null
}
```

缺少特征、格式或算法标识不支持、数组形状不一致、描述子长度错误或数值非法等返回 HTTP 422，响应包含 `detail`。

分数不是正确概率，也不直接表示版权归属。业务系统负责组织候选、关联成果 ID，以及结合歧义和自己的规则作匹配判定。服务不提供固定的自动确认阈值。
