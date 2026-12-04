# 1.1.0 特征提取服务验收记录

2026 年 12 月 3 日完成单图特征接口、业务侧匹配示例与容器运行验证。服务只必填一张图片，返回内容特征，业务系统管理成果身份、存储与检索。独立检索结果显示，强混合加工和缩小裁块仍有明显漏检，算法鲁棒性验收继续进行。

2026 年 12 月 4 日明确初版验收范围为未经后处理图片的特征提取与系统集成，默认保留 DCT 与增强多尺度 SIFT，关闭 SSCD。以下后处理数据保留为诊断记录，暂不纳入本版鲁棒性承诺。PNG 重编码的 90/90 指候选首位命中，不表示所有图片的通用准确率或自动确认率为 100%。

## 独立数据

新增 45 个 HLS MGRS 网格，每个地点各取 L30 和 S30 的同地窗口，共 90 幅 8 位 RGB 原图。新网格与此前 127 个网格不重复，窗口地理范围也与此前样本无交叠。原件摘要逐一核对。每幅生成 9 种加工，得到 810 条查询。另移除每条查询的真源，保留同地另一传感器及其他地点，产生 810 条库外查询。

配置选择使用此前 12 个 HLS 校准地点。增强灰度、空间均衡 SIFT、多尺度、RootSIFT 互选匹配及几何/颜色证据的参数在最终 45 个地点验收前冻结。模型权重未训练。最终匹配只读单图提取输出的 JSON 特征。

- [产品与采集时间](evaluation/acceptance/products.json)
- [原图清单](evaluation/acceptance/manifest.csv)
- [冻结配置与源文件摘要](evaluation/acceptance/frozen_config.json)
- [逐条结果](evaluation/acceptance/holdout.csv)
- [机器可读汇总](evaluation/acceptance/summary.json)

## 候选检索

每种处理有 90 条查询。“首位正确”要求最高分候选唯一且为真实源，几何匹配分数大于 0。“前五召回”统计真源是否进入前五候选。该表衡量候选检索。

| 加工 | 首位正确 | 前五召回 |
| --- | ---: | ---: |
| PNG 重编码 | 90/90 | 90/90 |
| 原尺度裁剪、JPEG Q71 | 85/90 | 89/90 |
| 奇数边裁剪、缩到 50%、JPEG Q77 | 61/90 | 69/90 |
| 全图面积缩小到 63% | 90/90 | 90/90 |
| 全图双三次缩小到 74%、JPEG Q86 | 90/90 | 90/90 |
| 原尺度裁剪、旋转 90°、JPEG Q73 | 88/90 | 90/90 |
| 全图中心旋转 17° | 90/90 | 90/90 |
| 全图中心旋转 −23°、JPEG Q83 | 90/90 | 90/90 |
| 裁剪、缩到 53%、旋转 11°、JPEG Q60 | 33/90 | 41/90 |
| **合计** | **717/810，88.52%** | **739/810，91.23%** |

所有生成的加工件均检查跨源文件摘要碰撞，当前 810 条中无不同原件生成相同加工文件的情况。低纹理、低对比和重度加工的进一步辨识仍需改进。 [碰撞检查](evaluation/acceptance/processed_file_collisions.json)

校准集最大库外分数为 475.74614800910723。将这一固定阈值用于独立验收，库内仅 147/810 正确通过，库内错指 0/810，库外误接收 2/810。通过率与误接收率的组合仍不足以作为自动确认来源的通用工作点。 [阈值文件](evaluation/acceptance/threshold.json)

## 方法诊断

在此前的 24 个 HLS 地点、432 条查询上，原冻结 SSCD 全图查询对参考瓦片的首位命中为 312/432，前五为 388/432。增强、空间均衡局部特征的首位命中为 391/432。配置选择依照校准集进行，最终独立 45 地点结果见上表。

- [SSCD 对照](evaluation/baseline/sscd.json)
- [增强局部特征诊断](evaluation/baseline/sift_diagnostic.json)

## SSCD 联合实验与初版取舍

2026 年 12 月 4 日，在此前 12 个地点、24 张原图产生的 216 条查询上校准融合参数，再在上述 45 地点、90 原图、810 查询上验证。测试集与校准集分离，但该测试集此前已经用于诊断，本次没有新增盲测集。模型为冻结推理，没有训练。

对预先定义的加权与乘法融合候选进行校准，选择表现最好的非零融合：局部与 SSCD 分数经过校准归一化后，分别占 95% 与 5%。若把不加 SSCD 的基线也纳入选择，校准集优先选择局部基线。

| 指标 | 局部基线 | 5% SSCD 联合 |
| --- | ---: | ---: |
| 全部查询首位正确 | 717/810（88.52%） | 728/810（89.88%） |
| 排除 PNG 重编码后的首位正确 | 627/720（87.08%） | 638/720（88.61%） |
| PNG 重编码 | 90/90 | 90/90 |
| 裁剪、缩放、旋转和 JPEG 强组合 | 33/90（36.67%） | 39/90（43.33%） |
| 各自校准阈值下正确接受 | 147/810 | 90/810 |
| 移除真实原图后的误接收 | 2/810 | 3/810 |

联合方案额外找对 11 条，原先正确的样本没有变错。但它没有改善严格自动确认的工作点，且引入较大的 CPU 提取开销。

同一 macOS CPU 环境，OpenCV 2 线程、PyTorch 4 线程，对同两幅 HLS 原图各做 3 次预热后的重复测量，包含解码、特征提取和 JSON 序列化，排除模型启动和网络。局部版本中位耗时 0.0928 秒/张，联合版本 2.9912 秒/张，约慢 32.2 倍。该比例限定于上述样例与运行条件。SSCD 需要编码全图及 18 个瓦片，默认交付保留局部特征方案。

- [实验范围及模型摘要](evaluation/research/sscd-fusion/protocol.json)
- [校准配置与参数](evaluation/research/sscd-fusion/frozen_rules.json)
- [独立集汇总](evaluation/research/sscd-fusion/summary.json)
- [逐条联合结果](evaluation/research/sscd-fusion/weighted_0.05-holdout.csv)
- [同环境耗时明细](evaluation/research/sscd-fusion/latency-comparison.json)
- [初版选择记录](evaluation/research/sscd-fusion/decision.json)

上述文件为研究留档，未将联合评分接入默认服务或客户端。模型权重、图像、推理缓存和中途撤回的候选实现均不纳入本次提交。

## 工程验证

本机 Python 3.11 环境的 21 项测试通过，覆盖图片单字段输入、序列化、重启一致性、无数据库调用、错误输入、旧原型兼容，以及仅用两份特征进行几何匹配。

Linux ARM64 和 AMD64 镜像都已构建并通过 HTTP 调用。默认镜像使用 OpenCV，测试根文件系统只读，2 CPU、1 GiB 内存限制。实际原图及裁块提取约 0.20–0.84 秒，处理后容器内存约 188–209 MiB。AMD64 由 Apple Silicon 的 Docker 模拟运行，耗时用于说明运行条件下的实测。

- [默认核心容器实测](evaluation/runtime/core-v2-runtime.json)
- [前期含 SSCD 容器实测](evaluation/runtime/runtime.json)
- [前期含 SSCD 的 AMD64 路径验证](evaluation/runtime/amd64-runtime.json)

默认服务的特征输出和外部匹配示例已可用于系统集成测试。部署交付继续保留上述算法效果边界。

## 复跑

生产核心只需服务依赖。以下评测脚本在本机运行，处理公开影像并保存评测缓存。

```bash
python evaluate_core.py \
  --frozen-threshold evaluation/acceptance/threshold.json \
  --test /absolute/data-directory/manifest.csv \
  --output acceptance_repeat --workers 4
```

影像目录清单字段为 `asset_id,version,path,other_asset_id,other_version,split,tile`，影像路径相对清单目录，验收行的 `split` 为 `test`。示例脚本生成相同 9 种加工并使用 `feature_match.py`。

原件可依照产品清单中的 `rgb_url` 下载。下载后按清单中的 SHA-256 核对。上游服务内容或编码变化时，需使用已经归档并核对摘要的原件复跑，才能对应这份验收数据。
