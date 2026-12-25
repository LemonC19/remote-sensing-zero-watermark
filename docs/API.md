# 接口说明

服务版本为 `1.3.0`，图像特征算法标识为 `image-features-v2`。业务系统通过同一个接口提取原图和待查图的特征，成果身份、存储及检索由业务系统管理。

## HTTP 接口

| 方法与路径 | 用途 |
| --- | --- |
| `POST /v1/extract` | 输入一张图片，返回图像特征 |
| `POST /v1/extract/batch` | 上传 ZIP，返回逐图结果 |
| `POST /v1/compare` | 计算一份待查水印与多份候选的分数 |
| `GET /health` | 检查服务运行状态 |
| `GET /docs` | 在线接口调试页面 |
| `GET /openapi.json` | OpenAPI 定义 |

静态接口定义见 [openapi.json](openapi.json)。

## 提取请求

请求头为 `Content-Type: application/json`。

```json
{"image_base64":"图片文件字节的标准Base64字符串"}
```

`image_base64` 是唯一必填参数，无可选参数。不包含 Data URL 前缀，不接受额外业务字段。单图与批量使用相同解码规则。支持 8 位灰度或 RGB 的 PNG、JPEG、BMP、WebP、TIF/TIFF。无符号 16 位灰度或 RGB TIFF 会按全图所有通道的最小值和最大值线性映射到 0–255 再提取，常量图映射为 0。文件摘要仍按原文件计算。

TIFF 只读取 OpenCV 可解码的首幅图像，GeoTIFF 的地理元数据不参与计算。带透明通道、多光谱、浮点或有符号数据需事先转换为支持的灰度或 RGB 图片。容器默认限制每图 16,777,216 像素，可通过环境变量 `OPENCV_IO_MAX_IMAGE_PIXELS` 调整。大幅影像需要预留足够内存。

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

`image_sha256` 用于文件一致性记录。即使图片视觉内容相同，重新编码或修改元数据也可能改变该值。比对接口不使用文件摘要打分。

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

## ZIP 批量提取

`POST /v1/extract/batch` 接收 `multipart/form-data`，唯一必填字段 `file` 为一个未加密的 ZIP 文件。服务按扩展名和文件头识别图片，支持子目录，跳过 macOS 资源文件和普通非图片文件，不递归展开嵌套压缩包。

响应中的 `results` 按 ZIP 条目顺序排列。成功项返回 `filename`（含包内路径）和 `features`（与单图相同），失败项返回 `filename` 和 `error`。文件名可能重复，应按位置关联记录，避免直接用作本地写入路径。

- ZIP 和单张图片文件各限 64 MiB。最多 512 个条目、32 张图片，全部条目解压后合计最多 256 MiB。超限返回 HTTP 413。
- 无效 ZIP、危险路径或未发现图片条目返回 HTTP 422。单张图片解码失败记录在 HTTP 200 的对应项中。
- 建议网关限制请求体和并发量。上传解析可能使用临时文件，只读容器请为 `/tmp` 挂载可写 tmpfs。服务不持久化保存上传内容。

## 一对多比对

`POST /v1/compare` 接收 JSON。完整调用见 [README](../README.md)。

| 字段 | 必填 | 内容 |
| --- | --- | --- |
| `query_features` | 是 | 待查图完整的 `features` 对象 |
| `candidates` | 是 | 1 至 32 个候选的完整 `features` 对象组成的数组 |
| `method` | 否 | 默认 `both`，也可用 `dct` 或 `sift` 单独计算 |

任一记录结构不合法时整批返回 HTTP 422。候选超过 32 份时可分批提交同一份待查特征，按批次和批内下标关联业务 ID。响应按输入顺序保留所有候选，包括零分项。以下为示意响应。

```json
{
  "results": [
    {"index":0,"dct_score":0.5,"dct_global":1.0,"dct_local":0.0,"sift_score":0.0,"inliers":0},
    {"index":1,"dct_score":1.0,"dct_global":1.0,"dct_local":1.0,"sift_score":186.0,"inliers":186}
  ]
}
```

- `index` 为候选数组下标，从 0 开始。单算法模式省略另一种算法的字段。
- DCT 按对应位相同的比例计算相似度。`dct_global` 比较全图 63 位，`dct_local` 比较 25 个对应网格的全部位。`dct_score` 取两者的算术平均值，范围 0 到 1。任一方网格不完整时省略局部分，只使用全图分。相同指纹可能来自不同图片，尤其是纯色图。
- SIFT 使用 RootSIFT 双向匹配和 RANSAC 几何验证。`inliers` 为有效几何内点数。`sift_score` 以内点数为基础，按描述子距离和颜色误差降权，无有效证据时返回 0。纹理不足的同图也可能为 0。
- 两个分数独立返回，均仅用于同一算法下的候选比较。服务不输出归属结论或自动确认阈值。
