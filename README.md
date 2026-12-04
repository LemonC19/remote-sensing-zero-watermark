# 遥感影像零水印特征提取服务

当前交付入口为 [1.1.0 单图特征提取接口](CORE_API.md)，Git 分支为 `stateless-core`。默认采用 DCT 和增强多尺度 SIFT，SSCD 默认关闭。上传一张图片，获取内容指纹和局部特征；业务系统负责关联成果信息、持久化和检索，`feature_match.py` 与 `client_example.py` 提供业务侧匹配示例。

初版验收范围为未经后处理图片的特征提取与系统集成。裁剪、缩放、旋转、压缩等后处理暂不纳入本版鲁棒性验收。接口必填项只有图片，服务不提供数据库。匹配示例输出候选排序和证据，自动确认来源的阈值仍需在业务数据上验收。

| 文件 | 用途 |
| --- | --- |
| `core_api.py`、`stateless_core.py` | 单图 HTTP 接口与特征输出 |
| `content_keypoints.py`、`image_features.py` | 局部特征与 DCT 指纹 |
| `feature_match.py`、`client_example.py` | 业务侧特征比较与调用示例 |
| `Dockerfile`、`requirements-service.txt` | 默认 CPU 服务构建与依赖 |
| [CORE_API.md](CORE_API.md) | 输入、输出及系统对接说明 |
| [ACCEPTANCE.md](ACCEPTANCE.md) | 工程验证、精度、性能及实验记录 |

```bash
docker build -t zero-watermark-core:1.1.0 .
docker run --rm -p 8000:8000 zero-watermark-core:1.1.0
```

默认配置仅需 CPU，业务调用只必填 `image_base64`。完整字段、架构说明、客户端示例和可选模型配置见接口文档。

[1.1.0 验收记录](ACCEPTANCE.md)包含 45 个 HLS 地点、90 幅原图生成的 810 条查询及双架构容器实测。PNG 重编码场景为 90/90 首位命中，全 9 种处理合计为 717/810；这两项都属于候选排序指标。SSCD 联合实验将整体首位命中提高到 728/810，但同环境样例提取耗时从约 0.093 秒增至 2.99 秒，因此初版保留局部特征默认方案。 [联合实验留档](evaluation/research/sscd-fusion/summary.json)

## 历史 v1.0 原型

以下记录带 SQLite、可信派生及归档重演的实验原型与当时的验收。1.1.0 特征提取服务的计算入口为 `core_api:app`。


本工具追溯已登记的原始成果 ID 和版本。登记为原始文件计算 SHA-256，提取局部零水印和检索特征并写入 SQLite。原件保持字节级不变，受控加工件及其签发记录分别保存。

| 查询输入与证据 | 结果 |
| --- | --- |
| 文件 SHA-256 唯一对应一条登记 | `confirmed`，给出登记的原始 ID 和版本 |
| 受信任的单步或多步签发记录完整，末步摘要与查询文件一致 | `confirmed`，给出链条指向的原始 ID 和版本 |
| 已归档原件可精确重演生成查询影像，或冻结特征核验命中 | `candidate_review`，给出候选和证据类型 |
| 没有满足查询条件的证据 | `no_match` |

不同的原始 ID 或版本如果登记了同样字节，查询会列出需要区分的候选。仅附有效旁车时也会检查文件摘要，结论针对登记库当前认可的签发方。软件环境为 Python 3.11，当前验收在 macOS 上使用 OpenCV 5.1.0、PyTorch 2.15.0、NumPy 2.4.6、Pillow 13.0.0 和 cryptography 50.0.2。输入范围为 8 位灰度或 RGB。本版按可视产品登记，原始多波段或带地理参考的科学数据选择其对应的 8 位发布产品作为登记对象。

## 运行

从仓库目录执行。登记需要官方冻结 SSCD 权重 `sscd_disc_mixup.pt`，SHA-256 为 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`。下载后将权重路径赋给 `model`，将待登记的 8 位影像路径赋给 `image`。 [官方权重下载](https://github.com/facebookresearch/sscd-copy-detection#pretrained-models)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_derivation_receipts test_archive_replay

db=registry.sqlite
model=sscd_disc_mixup.pt
image=original.png
archive=original-archive

.venv/bin/python zero_watermark.py --db "$db" --model "$model" register "$image" \
  --asset-id RS-001 --version L30-20240601 --profile oversample_retry

.venv/bin/python zero_watermark.py --db "$db" archive-original "$image" "$archive" \
  --asset-id RS-001 --version L30-20240601
```

签发方生成 Ed25519 密钥。登记管理者登记公钥后，签发方可对受控加工签发。各阶段可以使用不同的已登记签发密钥。下例裁取横纵起点 `(40, 40)`、大小 `128 × 128` 的窗口，按实际影像尺寸可调整。每个 `derive` 指定一个新的输出目录。

```bash
openssl genpkey -algorithm ED25519 -out issuer.pem
openssl pkey -in issuer.pem -pubout -out issuer.pub.pem
.venv/bin/python zero_watermark.py --db "$db" trust-key issuer.pub.pem --issuer image-lab

.venv/bin/python zero_watermark.py --db "$db" derive "$image" cropped \
  --asset-id RS-001 --version L30-20240601 --signing-key issuer.pem --crop 40 40 128 128

.venv/bin/python zero_watermark.py --db "$db" derive cropped/derived.png delivery \
  --asset-id RS-001 --version L30-20240601 --signing-key issuer.pem \
  --parent-receipt cropped/receipt.json --scale .53 --rotate 11 --format jpeg --jpeg-quality 60

.venv/bin/python zero_watermark.py --db "$db" query delivery/derived.jpg \
  --receipt delivery/receipt.json

.venv/bin/python zero_watermark.py --db "$db" query unsigned.jpg --archive "$archive"
```

无签名查询提供归档目录时，以原件重演作为复核证据。归档重演从低分辨率灰度候选中读取原件，验证归档文件摘要后按可支持的加工路径重演。当前覆盖原尺度窗口及其 90° 倍数旋转、全图缩放、裁剪后 2 倍面积缩小、固定画布中围绕中心的部分整数角度旋转，以及经测试的 PNG 和标准 JPEG 编码。选用 `--archive` 且不传 `--model` 可运行归档重演。另传 `--model` 会加入 SSCD 候选，并在重演未命中时尝试原型的 DCT 核验，证据类型随结果返回。

用于过程确认的文件是登记库及其信任配置、派生影像和对应的 `receipt.json`。归档目录用于无签名复核，签发私钥由签发方保管。

## 验收方式和统计口径

库内正确率按查询唯一地指向正确的原始 ID 和版本统计。库外测试从库中移除真源，保留同地异期或同地跨传感器版本，报告错误候选或确认。签发链验收另用相同数据生成断链、换图和无授权等错误凭证。每个地点重复生成多个查询，独立样本数以地点或区域统计。

| 实测使用方式 | 独立样本 | 正确追溯 | 库外误接收或错误确认 |
| --- | ---: | ---: | ---: |
| 无签名归档复核，八种已覆盖处理 | 24 个 HLS 网格 | 382/384（99.48%） | 0/384 |
| 有签名，加工链完整性 | 22 个 HLS 网格 | 264/264 | 0/1,320 |
| 有签名，裁剪、缩放、旋转、JPEG 强组合 | 24 个 HLS 网格 | 48/48 | 0/48 |
| 无签名，同一批强组合 | 24 个 HLS 网格 | 0/48 | 0/48 |

强组合当前通过签发链确认。现场没有签发记录时，可查询归档候选并查看命中证据。全网格精度之外的空间尺度、其他插值实现、低分辨率截图以及未知混合加工须单独测定。用于统计的无签名查询没有启用 SSCD 与 DCT 回退。

## 验收脚本

`round8_archive.py` 验收无签名归档查询及强组合签发，`round6_provenance.py` 验收多步派生。HLS 清单每行登记一个资产版本，列为 `asset_id,version,path,other_asset_id,other_version,split,tile`。影像路径相对于清单所在目录，验收行的 `split` 为 `test`。 [NASA HLS 产品说明](https://hls.gsfc.nasa.gov/data-products/)

```bash
.venv/bin/python round8_archive.py --manifest data/hls/manifest.csv --output archive_results
.venv/bin/python round8_archive.py --manifest data/hls/manifest.csv --output archive_results --signed-severe
.venv/bin/python round6_provenance.py --manifest data/hls/manifest.csv --output provenance_results
```
