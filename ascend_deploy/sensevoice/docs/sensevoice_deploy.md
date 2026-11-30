# SenseVoice Ascend 部署文档

本包提供 **SenseVoice-Small** 在昇腾 NPU 上的 TritonServer 部署（PyTorch 后端），
基于 `feature_extractor -> sensevoice(encoder+CTC) -> decode` 的 ensemble 流水线，
支持语音转写、**情感（emotion）识别**、语种识别与事件标签。
其中 `emotion` 由 **emotion2vec_plus_large**（独立 SER 模型）给出，SenseVoice 内置情感保留为
`sensevoice_emotion` 供对照。

## 1. 包内目录

```
sensevoice/
├── docs/
│   ├── sensevoice_deploy.md  # 本部署文档
│   └── sensevoice_api.md     # API 使用文档
├── prepare_weights.sh       # 下载权重并软链到 model_repo
├── create_container.sh       # 创建/进入 Ascend 容器（--privileged）
├── start_server.sh           # 启动 TritonServer
├── model_repo/               # Triton 模型仓库
│   ├── feature_extractor/    # CPU fbank 前端
│   ├── sensevoice/           # NPU 声学模型（encoder + CTC）
│   ├── decode/               # CPU CTC 解码 + 标签解析
│   ├── emotion2vec/          # NPU 情感识别（emotion2vec_plus_large）
│   └── sensevoice_pipeline/  # ensemble 流水线
└── test/
    ├── test_client.py        # 测试客户端
    ├── README.md
    ├── long.wav              # 8s 中文测试音频
    └── tts.wav               # ~58.6s 中文测试音频
```

权重不随包发布，`prepare_weights.sh` 会下载两个模型到 `sensevoice_models/iic/` 并在
`model_repo/<模型>/1/iic/` 建立相对软链接：
- `SenseVoiceSmall`（转写/语种/事件 + 内置情感）；
- `emotion2vec_plus_large`（专用情感识别，输出 `emotion`）。

## 2. 镜像与容器部署

### 2.1 检查本地镜像

```sh
docker images | grep tritonserver-ascend
```

有对应镜像（A2 用 `910b-v3`，A3 用 `910c-v3`）则直接跳到 **2.3 创建容器**；
没有输出时按 **2.2** 获取。

### 2.2 获取/导入镜像

#### 2.2.1 有网络环境

镜像来自 Ascend-SACT 官方仓库（<https://gitcode.com/Ascend-SACT/tritonserver-ascend>），
提供的是**分片 tar + 合并脚本**。`git clone` 整仓库较慢，推荐直接从网页下载所需文件。

> 下面的 gitcode 链接**不能直接用 wget/curl 下载**：请用浏览器打开链接，点击页面右上角的
> **“下载”** 按钮保存，并保持原文件名。所有下载文件放在同一目录后再执行合并。

**Atlas A2 / 910B** 需要下载以下 5 个文件：

- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910b-v3.tar.gz.part00>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910b-v3.tar.gz.part01>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910b-v3.tar.gz.part02>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910b-v3.tar.gz.part03>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/merge_910b_v3.sh>

**Atlas A3 / 910C** 需要下载以下 5 个文件：

- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910c-v3.tar.gz.part00>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910c-v3.tar.gz.part01>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910c-v3.tar.gz.part02>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/tritonserver-ascend-910c-v3.tar.gz.part03>
- <https://gitcode.com/Ascend-SACT/tritonserver-ascend/blob/main/merge_910c_v3.sh>

下载完成后，进入文件所在目录执行对应平台的合并与导入（只需选一个平台）：

```sh
# A2 / 910B
bash merge_910b_v3.sh
docker load -i tritonserver-ascend-910b-v3.tar.gz

# A3 / 910C
bash merge_910c_v3.sh
docker load -i tritonserver-ascend-910c-v3.tar.gz
```

说明：

- 只需导入与服务器平台匹配的一个镜像（A2 选 `910b-v3`，A3 选 `910c-v3`）；
- `merge_*.sh` 会校验合并文件的 sha256，校验失败会中止，**不要跳过校验**直接 load；
- 若已拿到合并后的完整 tar 包，直接 `docker load -i <tar.gz>` 即可。

#### 2.2.2 无网络环境

部署机器不能访问 gitcode / Docker Hub 时，先在另一台有网络的机器准备好镜像，
再通过 U 盘/移动介质导入现场：

方式一：中转已合并的完整 tar

```sh
# 有网机器：合并生成可 docker load 的镜像 tar
bash merge_910b_v3.sh
# 产物：tritonserver-ascend-910b-v3.tar.gz

# 把该 tar.gz 拷到现场后，直接导入：
docker load -i tritonserver-ascend-910b-v3.tar.gz
```

说明：`merge_*.sh` 合并出的 `tritonserver-ascend-910b-v3.tar.gz` 本身就是
`docker load` 可直接使用的镜像包，**不需要**先在源端 `docker load` 再 `docker save`。

方式二：直接拷贝合并前的分片与 `merge_*.sh` 到现场再合并、`docker load`。

导入完成后确认：

```sh
docker images | grep tritonserver-ascend
# tritonserver-ascend   910b-v3   ...
# 或 tritonserver-ascend   910c-v3   ...
```

### 2.3 创建容器

发布包提供 `create_container.sh`，容器创建命令已固化到脚本，无需手工复制粘贴。
推荐把发布包解压到宿主机挂载给容器的数据盘（如 `/data/sensevoice`）：

```sh
# 宿主机：准备发布包
mkdir -p /data/sensevoice
tar -xzf sensevoice.tar.gz -C /data/sensevoice --strip-components=1

# 创建并进入容器
cd /data/sensevoice
bash create_container.sh
```

脚本内部实际执行的核心命令（默认参数）：

```sh
docker run -itd --name sensevoice \
  --privileged \
  --network host --ipc=host \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /data:/data \
  -w /data/sensevoice \
  tritonserver-ascend:910b-v3 bash
```

容器使用 **`--privileged`**，可直接看到宿主机全部 NPU 卡，**无需逐个指定
`--device /dev/davinciN`**。服务实际使用哪张卡由
`model_repo/sensevoice/config.pbtxt` 的 `device_mapping` 决定（见 **第 4 节**），
修改卡号不需要重建容器。

`create_container.sh` 默认：

- 容器名 `sensevoice`；
- 镜像 `tritonserver-ascend:910b-v3`（A3 / 910C 用 `910c-v3`）；
- 挂载宿主机 `/data` 到容器 `/data`，工作目录按发布包位置自动推导为 `/data/sensevoice`；
- 创建容器并在交互终端下自动 `docker exec` 进入。

常用变体：

```sh
# 换容器名 / 重名时删除旧容器
bash create_container.sh --name sensevoice-test
bash create_container.sh --name sensevoice --force

# Atlas A3 / 910C
bash create_container.sh --image tritonserver-ascend:910c-v3

# 宿主机数据盘不是 /data
DATA_DIR=/your/data bash create_container.sh
```

说明：

- 镜像不存在时脚本会提示按 **2.2** 导入；
- 发布包目录需**可写**（`prepare_weights.sh` 会创建 `sensevoice_models/` 与
  `model_repo/*/1/iic/` 软链）；只读时先把发布包拷到可写盘；
- 容器内可用 `npu-smi info` 确认所有卡可见，用 `which tritonserver` 确认
  `/opt/tritonserver/bin/tritonserver` 存在。

## 3. 下载权重

发布包**不包含模型权重**。`prepare_weights.sh` 从 ModelScope 下载
`iic/SenseVoiceSmall`（约 0.9GB）与 `iic/emotion2vec_plus_large`（约 1.95GB）到
`--dest/iic/<模型名>`（默认 `<包根>/sensevoice_models/iic/`），并软链到：
- `model_repo/{feature_extractor,sensevoice,decode}/1/iic/SenseVoiceSmall`
- `model_repo/emotion2vec/1/iic/emotion2vec_plus_large`

> 脚本在模型目录已存在时会**跳过下载**，只补建软链；因此有网、无网两种方式
> 最终都执行同一个脚本即可。

### 3.1 有网络环境时

部署机器可以访问 ModelScope 时，直接执行：

```bash
cd /data/sensevoice
bash prepare_weights.sh --dest /data/sensevoice_models
```

默认下载 `iic/SenseVoiceSmall` 与 `iic/emotion2vec_plus_large`，脚本自动创建 `model_repo/.../iic/...`
相对软链。需要重新下载时加 `--force`：

```bash
bash prepare_weights.sh --dest /data/sensevoice_models --force
```

### 3.2 无网络环境时

部署机器不能访问 ModelScope 时，先在另一台有网络的机器下载，再通过 U 盘/移动介质导入：

1. **有网机器下载到 U 盘/中转目录**

   ```bash
   bash prepare_weights.sh --dest /media/usb/sensevoice_models
   ```

2. **拷贝到现场数据盘**

   把整个 `sensevoice_models/` 目录拷到现场，保持目录结构：

   ```
   /data/sensevoice_models/
   └── iic/
       ├── SenseVoiceSmall/
       │   ├── model.pt
       │   ├── config.yaml
       │   ├── am.mvn
       │   ├── chn_jpn_yue_eng_ko_spectok.bpe.model
       │   ├── tokens.json
       │   └── ...
       └── emotion2vec_plus_large/
           ├── model.pt
           ├── config.yaml
           ├── tokens.txt
           └── ...
   ```

   建议用 `cp -a` 或 `rsync -a` 保留目录结构与权限。

3. **生成软链**

   进入发布包目录，对现场权重目录执行脚本。模型目录已存在时脚本会跳过下载，
   只补建软链：

   ```bash
   cd /data/sensevoice
   bash prepare_weights.sh --dest /data/sensevoice_models
   ls -l model_repo/sensevoice/1/iic/SenseVoiceSmall
   ls -l model_repo/emotion2vec/1/iic/emotion2vec_plus_large
   ```

   预期软链指向 `--dest`（例如 `-> ../../../../../../data/sensevoice_models/iic/SenseVoiceSmall`）。
   脚本会校验 SenseVoice 的 `model.pt / config.yaml / am.mvn / *.bpe.model / tokens.json`
   以及 emotion2vec 的 `model.pt / config.yaml / tokens.txt` 是否齐全，缺失会直接报错。

两种方式下软链都指向实际 `--dest`，相对路径随 `--dest` 位置变化；更多参数见：

```bash
bash prepare_weights.sh --help
```

## 4. 配置 NPU 卡

默认使用 **`npu:0`**。SenseVoice 卡号在 `model_repo/sensevoice/config.pbtxt` 的
`parameters.device_mapping` 中配置（与 Paraformer 一致）；emotion2vec 卡号在
`model_repo/emotion2vec/config.pbtxt` 的同名参数中配置（默认也是 `0`，可改到其它卡）：

```
parameters [
  {
    key: "device_mapping"
    value: { string_value: "0" }
  }
]
```

### 4.1 如何修改卡号

1. 编辑 `model_repo/sensevoice/config.pbtxt`，把 `string_value` 改成目标卡号。
   例如改用 3 号卡：

   ```
   parameters [
     {
       key: "device_mapping"
       value: { string_value: "3" }
     }
   ]
   ```

2. 保存后重启服务：

   ```bash
   # 停止旧进程后重新启动
   ./start_server.sh
   ```

3. 启动日志确认实际使用的卡号：

   ```bash
   grep "device=npu" tritonserver.log
   # [sensevoice] loading ... device=npu:3 ... device_mapping=3
   ```

### 4.2 说明

- `device_mapping` 按模型实例号依次映射；默认单实例取第一个值：
  - `"0"` → `npu:0`；
  - `"3"` → `npu:3`。
- 多实例：把 `model_repo/sensevoice/config.pbtxt` 中 `instance_group` 的 `count`
  调大，并用逗号分隔按实例顺序指定卡号，例如 `count: 2` + `"0,1"`。
- **容器部署**使用 `create_container.sh` 的 `--privileged`，容器内可见全部 NPU 卡，
  无需改 `docker run` 的 `--device`；只需把 `config.pbtxt` 的 `device_mapping`
  改成目标卡号并重启服务。
- 卡号可用 `npu-smi info` 查看，选择空闲、显存充足的卡，避免与其它进程冲突。
- 修改 `config.pbtxt` 后必须重启服务才会生效。

### 4.3 参数调优（model_repo 未经调优）

本发布包中 `model_repo/` 下各模型的 `config.pbtxt` 为功能验证用的**默认配置，未经参数调优**。
如果客户对吞吐/延迟有要求，需要自行修改各模型的 `config.pbtxt`：

- **batch 数量**：调整 `max_batch_size`，以及 `dynamic_batching` 的
  `preferred_batch_size`、`max_queue_delay_microseconds` 等；
- **实例数**：调整 `instance_group` 的 `count`，增加模型实例；多实例时配合
  `parameters.device_mapping` 为各实例分配 NPU 卡（见第 4 节）；
- **其它参数**：如 `device_mapping`、队列/线程等，按各模型后端支持情况调整。

涉及文件：

```
model_repo/feature_extractor/config.pbtxt   # CPU 前端（实例数）
model_repo/sensevoice/config.pbtxt          # NPU 声学模型（batch/实例/卡号）
model_repo/decode/config.pbtxt              # CPU 解码（实例数）
model_repo/emotion2vec/config.pbtxt         # NPU 情感识别（实例/卡号）
```

调整后需重启 `start_server.sh` 生效，并建议用测试 client 或压测工具对比吞吐与延迟，
注意 batch 调大对显存和首包延迟的影响。

> 注意：当前 PT 实现按**单条音频**处理（pipeline `max_batch_size=1`）。若要通过
> `max_batch_size`/`dynamic_batching` 启用批处理，需同时改造 `feature_extractor`、`decode`
> 的批处理逻辑，仅修改 config 不生效。

## 5. 启动服务

```bash
cd /data/sensevoice
./start_server.sh
```

默认端口：HTTP `8700`、gRPC `8701`、Metrics `8702`，可通过启动参数覆盖（容器内同样适用，
注意宿主机端口占用）：

```bash
./start_server.sh --http-port 8830 --grpc-port 8831 --metrics-port 8832
```

`start_server.sh` 以前台 `exec` 运行，生产环境建议配合 nohup/supervisor：

```bash
nohup ./start_server.sh > tritonserver.log 2>&1 &
```

健康检查：

```bash
curl -fsS http://127.0.0.1:8700/v2/health/ready
curl -fsS http://127.0.0.1:8700/v2/models/sensevoice_pipeline/ready
```

启动日志出现以下模型均为 READY 即可：

```
| decode              | 1 | READY |
| feature_extractor   | 1 | READY |
| sensevoice          | 1 | READY |
| sensevoice_pipeline | 1 | READY |
```

## 6. 测试

```bash
cd /data/sensevoice/test
python3 test_client.py long.wav
python3 test_client.py tts.wav
```

预期输出（示例）：

```json
{"text": "富士康在印度工厂出现大规模感染，目前工厂产量已下降超50%。", "emotion": "NEUTRAL", "emotion_scores": "{\"NEUTRAL\": 1.0, \"ANGRY\": 2.2e-13, ...}", "sensevoice_emotion": "NEUTRAL", "language": "zh", "events": "speech"}
```

字段说明：

- `text`：转写文本（UTF-8）；
- `emotion`：emotion2vec_plus_large 情感标签（ANGRY/DISGUSTED/FEARFUL/HAPPY/NEUTRAL/OTHER/SAD/SURPRISED/UNKNOWN）；
- `emotion_scores`：emotion2vec 各类别置信度 JSON；
- `sensevoice_emotion`：SenseVoice 内置情感标签（对照用）；
- `language`：语种（zh/en/yue/ja/ko/...）；
- `events`：事件标签（speech/laughter/applause/bgm/cry/...）。

接口细节见 `docs/sensevoice_api.md`。

## 7. 停止服务

```bash
# 前台运行时直接 Ctrl+C；后台运行时按 pid 停止
kill <tritonserver_pid>

# 停止并删除容器
docker rm -f sensevoice
```

## 8. 常见问题

- **镜像不存在**：按 **2.2** 合并分片并 `docker load`（区分 910b/910c）。
- **容器内看不到发布包**：确认 `-v <宿主数据盘>:/data` 且发布包解压到 `/data/sensevoice`。
- **端口被占用**：使用 `--http-port/--grpc-port/--metrics-port` 指定其它端口；容器用 `--network host` 时
  端口直接占用宿主机端口。
- **模型未就绪 / 找不到权重**：确认已执行 `prepare_weights.sh`，且
  `model_repo/*/1/iic/SenseVoiceSmall` 与 `model_repo/emotion2vec/1/iic/emotion2vec_plus_large`
  软链接均指向 `sensevoice_models/iic/` 下对应模型。
- **NPU 显存不足或卡号错误**：修改 `model_repo/sensevoice/config.pbtxt` 的
  `device_mapping` 后重启；容器已用 `--privileged` 暴露全部卡，无需改 `docker run`。
- **首次加载较慢**：NPU 模型初始化需要一定时间，请等待 health ready 再请求。
