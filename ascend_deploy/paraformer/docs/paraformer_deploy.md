# Paraformer Ascend 部署文档

本包提供 **Paraformer 中文 ASR** 在昇腾 NPU 上的 TritonServer 部署（PyTorch 后端），
基于 `vad -> asr(SeACo-Paraformer) -> punc` 的 ensemble 流水线，
并可选启用 **说话人分离（speaker）**，对应两条流水线：

- `pipeline_asr`：`vad -> asr -> punc`（无说话人，默认）；
- `pipeline_asr_spk`：`vad -> asr -> punc -> spk`（带说话人，`--with-spk` 启动时提供）。

> 说明：文中示例命令默认在发布包根目录（如 `/data/paraformer`）执行。

## 1. 包内目录

```
paraformer/
├── docs/
│   ├── paraformer_deploy.md  # 本部署文档
│   └── paraformer_api.md     # API 使用文档
├── prepare_weights.sh        # 下载权重 + 生成 ONNX + 软链到 model_repo
├── create_container.sh       # 创建/进入 Ascend 容器（--privileged）
├── start_server.sh           # 启动 TritonServer（--with-spk 启用说话人）
├── model_repo/               # Triton 模型仓库
│   ├── vad/                  # FSMN VAD（ONNX Runtime）
│   ├── asr/                  # SeACo-Paraformer（PyTorch/NPU）
│   ├── punc/                 # CT-Transformer 标点（ONNX Runtime）
│   ├── spk/                  # CAM++ 说话人（PyTorch/NPU，可选）
│   ├── pipeline_asr/         # ensemble：vad -> asr -> punc
│   └── pipeline_asr_spk/     # ensemble：vad -> asr -> punc -> spk
├── tools/
│   ├── check_env.sh          # 环境巡检（版本/NPU/providers/模型清单）
│   ├── export_onnx.py        # 导出 VAD/Punc 的 ONNX（prepare_weights.sh 调用）
│   └── warmup.py             # 启动预热（由 start_server.sh 调用）
└── test/
    ├── test_client.py        # 测试客户端
    ├── benchmark.py        # 并发压测
    ├── README.md
    └── samples/
        ├── asr_example.wav   # 中文短音频
        ├── cross.wav         # 中文典型音频（压测默认）
        └── test_multi.wav    # 多人对话音频（验证说话人）
```

权重与 ONNX 不随包发布，`prepare_weights.sh` 会：

- 下载 PyTorch 权重到 `paraformer_weights/models-pytorch/iic/<model_id>`；
- 生成 vad/punc 的 ONNX 到 `paraformer_weights/models-onnx/iic/<model_id>/model.onnx`；
- 在 `model_repo/<模型>/1/iic/<model_id>` 建立相对软链接（vad/punc 指 `models-onnx`，
  asr/spk 指 `models-pytorch`）。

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
推荐把发布包解压到宿主机挂载给容器的数据盘（如 `/data/paraformer`）：

```sh
# 宿主机：准备发布包
mkdir -p /data/paraformer
tar -xzf paraformer.tar.gz -C /data/paraformer --strip-components=1

# 创建并进入容器
cd /data/paraformer
bash create_container.sh
```

脚本内部实际执行的核心命令（默认参数）：

```sh
docker run -itd --name paraformer \
  --privileged \
  --network host --ipc=host --shm-size=16g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /data:/data \
  -w /data/paraformer \
  tritonserver-ascend:910c-v3 bash
```

容器使用 **`--privileged`**，可直接看到宿主机全部 NPU 卡，**无需逐个指定
`--device /dev/davinciN`**。服务实际使用哪张卡由各模型 `config.pbtxt` 的
`parameters.device_ids` 决定（见 **第 4 节**），修改卡号不需要重建容器。

`create_container.sh` 默认：

- 容器名 `paraformer`；
- 镜像 `tritonserver-ascend:910c-v3`（910B 用 `910b-v3`）；
- 挂载宿主机 `/data` 到容器 `/data`，工作目录按发布包位置自动推导为 `/data/paraformer`；
- `--ipc=host --shm-size=16g`，避免大张量共享内存不足；
- 创建容器并在交互终端下自动 `docker exec` 进入。

常用变体：

```sh
# 换容器名 / 重名时删除旧容器
bash create_container.sh --name paraformer-test
bash create_container.sh --name paraformer --force

# Atlas A2 / 910B
bash create_container.sh --image tritonserver-ascend:910b-v3

# 宿主机数据盘不是 /data
DATA_DIR=/your/data bash create_container.sh
```

说明：

- 镜像不存在时脚本会提示按 **2.2** 导入；
- 发布包目录需**可写**（`prepare_weights.sh` 会创建 `paraformer_weights/` 与
  `model_repo/*/1/iic/` 软链）；只读时先把发布包拷到可写盘；
- 容器内可用 `npu-smi info` 确认所有卡可见，用 `which tritonserver` 确认
  `/opt/tritonserver/bin/tritonserver` 存在。

## 3. 准备模型（下载权重 + 生成 ONNX + 软链）

发布包**不包含模型权重与 ONNX**。`prepare_weights.sh` 负责完整准备：

1. 从 ModelScope 下载 4 个 PyTorch 权重到 `paraformer_weights/models-pytorch/iic/<model_id>`；
2. 生成 vad/punc 的 ONNX 到 `paraformer_weights/models-onnx/iic/<model_id>/model.onnx`
   （调用 `tools/export_onnx.py`，并复制 config/tokens/jieba 等元数据）；
3. 在 `model_repo/<模型>/1/iic/<model_id>` 建立相对软链。

> 生成 ONNX 需要 funasr/torch/onnxruntime 环境，建议**在容器内**执行；
> 模型目录已存在时会**跳过下载/导出**，只补建软链，因此有网、无网两种方式
> 最终都执行同一个脚本即可。宿主机无该环境时可加 `--no-export`，进容器后重跑。

4 个模型（ModelScope ID）：

| 组件 | ModelScope ID |
|---|---|
| vad  | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |
| asr  | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` |
| punc | `iic/punc_ct-transformer_cn-en-common-vocab471067-large` |
| spk  | `iic/speech_campplus_sv_zh-cn_16k-common` |

### 3.1 有网络环境时

部署机器可以访问 ModelScope 时，在容器内直接执行：

```bash
cd /data/paraformer
bash prepare_weights.sh
```

需要重新下载并强制重导 ONNX 时加 `--force`：

```bash
bash prepare_weights.sh --force
```

### 3.2 无网络环境时

部署机器不能访问 ModelScope 时，先在另一台有网络的机器下载，再通过 U 盘/移动介质导入：

1. **有网机器下载到 U 盘/中转目录**（会一并生成 ONNX）

   ```bash
   bash prepare_weights.sh --dest /media/usb/paraformer_weights
   ```

2. **拷贝到现场数据盘**

   把整个 `paraformer_weights/` 目录拷到现场，保持目录结构：

   ```
   /data/paraformer_weights/
   ├── models-pytorch/iic/<model_id>/      # PyTorch 权重
   └── models-onnx/iic/<model_id>/model.onnx  # 生成的 ONNX（含少量元数据）
   ```

   建议用 `cp -a` 或 `rsync -a` 保留目录结构与权限。

3. **生成软链**

   进入发布包目录，对现场权重目录执行脚本。模型目录已存在时脚本会跳过下载/导出，
   只补建软链：

   ```bash
   cd /data/paraformer
   bash prepare_weights.sh --dest /data/paraformer_weights
   ls -l model_repo/asr/1/iic
   ```

   预期软链指向 `--dest` 下的实际目录（vad/punc -> `models-onnx`，asr/spk -> `models-pytorch`）。
   脚本会校验各组件关键文件是否齐全，缺失会直接报错。

两种方式下软链都指向实际 `--dest`，相对路径随 `--dest` 位置变化；更多参数见：

```bash
bash prepare_weights.sh --help
```

### 3.3 环境检查（可选）

```bash
bash tools/check_env.sh
```

打印 python/torch/torch_npu/onnxruntime/funasr 版本、NPU 数量、ONNX providers，
以及 `models-pytorch/iic` 与 `models-onnx/iic` 的清单，便于排查环境问题。

## 4. 配置 NPU 卡与参数

默认使用逻辑 **`0` 卡**。卡号在各模型 `model_repo/<模型>/config.pbtxt` 的
`parameters.device_ids` 中配置（物理卡号列表，逗号分隔，实例按顺序轮询分卡）：

```
parameters [
  {
    key: "device_ids"
    value: { string_value: "0" }
  }
]
```

当前默认：

| 模型 | 默认 device_ids | 实例数 |
|---|---|---|
| `asr` | `"0"` | 4 |
| `vad` / `punc` / `spk` | `"0"` | 各 2 |

### 4.1 如何修改卡号

1. 编辑目标模型 `config.pbtxt`，把 `device_ids` 改成目标卡号。例如 asr 改用 0、1 卡：

   ```bash
   vi model_repo/asr/config.pbtxt
   # { key: "device_ids" value: { string_value: "0,1" } }
   ```

2. 保存后重启服务：

   ```bash
   ./start_server.sh --with-spk
   ```

3. 启动日志确认实际使用的卡号：

   ```bash
   # 前台运行直接看终端，或后台运行时：
   grep "ASR ready on" tritonserver.log
   # [asr] ASR ready on npu:0 ...
   ```

### 4.2 说明

- `device_ids` 是逻辑卡号；`"0"` → 逻辑 0 卡，`"0,1"` → 多实例按顺序轮询到 0、1 卡；
- 多实例：把 `config.pbtxt` 中 `instance_group` 的 `count` 调大，并配合 `device_ids`
  指定多张卡；
- **容器部署**使用 `create_container.sh` 的 `--privileged`，容器内可见全部 NPU 卡，
  无需改 `docker run` 的 `--device`；
- 若物理 0 卡被其它服务占满，可用 `ASCEND_RT_VISIBLE_DEVICES=<物理卡号>` 把空闲卡
  映射为逻辑 0 后再启动：

  ```bash
  # 仅让本进程看到物理 2 卡，则 config 里的 device_ids "0" 实际落在物理 2 卡
  ASCEND_RT_VISIBLE_DEVICES=2 ./start_server.sh --with-spk
  ```

- 卡号可用 `npu-smi info` 查看，选择空闲、显存充足的卡，避免与其它进程冲突；
- 修改 `config.pbtxt` 后必须重启服务才会生效。

### 4.3 参数调优（model_repo 未经调优）

本发布包中 `model_repo/` 下各模型的 `config.pbtxt` 为功能验证用的**默认配置，未经参数调优**。
如果客户对吞吐/延迟有要求，需要自行修改各模型的 `config.pbtxt`：

- **batch / 分段批处理**：`asr` 内部按 VAD 分段做批处理，可用 `parameters.batch_size`
  （默认 8）调整单次 forward 的段数；其它模型可按后端支持调整 `max_batch_size` 与
  `dynamic_batching`（`preferred_batch_size`、`max_queue_delay_microseconds` 等）；
- **实例数**：调整 `instance_group` 的 `count`（当前 asr=4，vad/punc/spk=2），
  增加模型实例；多实例时配合 `parameters.device_ids` 为各实例分配 NPU 卡（见第 4 节）；
- **其它参数**：`device_ids`、`device_id`（vad/punc 必须有 CANN）、
  `max_end_silence_time`、`max_num_spks`、`start_server.sh` 的 `OMP_NUM_THREADS`
  （默认 1）等，按各模型后端支持情况调整。

涉及文件：

```
model_repo/asr/config.pbtxt    # batch_size / 实例 / 卡号
model_repo/vad/config.pbtxt    # max_end_silence_time / 实例 / 卡号
model_repo/punc/config.pbtxt   # 实例 / 卡号
model_repo/spk/config.pbtxt    # max_num_spks / 实例 / 卡号
```

调整后需重启 `start_server.sh` 生效，并建议用测试 client 或压测工具对比吞吐与延迟，
注意 batch/实例调大对显存和首包延迟的影响。

> 注意：当前实现按**单条音频**处理（两条 pipeline 的 `max_batch_size=1`）。`asr` 内部会对
> VAD 分段按 `parameters.batch_size` 做批处理，但若要通过 Triton 的
> `max_batch_size`/`dynamic_batching` 做请求级批处理，还需改造各模型的批处理逻辑，仅改
> config 不生效。

## 5. 启动服务

```bash
cd /data/paraformer

# 无说话人（默认）：vad/asr/punc + pipeline_asr
./start_server.sh

# 带说话人：vad/asr/punc/spk + pipeline_asr_spk（不加载 pipeline_asr）
./start_server.sh --with-spk
```

默认端口：HTTP `8600`、gRPC `8601`、Metrics `8602`，可通过启动参数覆盖（容器内同样适用，
注意宿主机端口占用）：

```bash
./start_server.sh --with-spk --http-port 8600 --grpc-port 8601 --metrics-port 8602
```

`start_server.sh` 以前台 `exec` 运行，日志输出到终端；就绪后会自动预热当前流水线。
生产环境建议配合 nohup/supervisor：

```bash
nohup ./start_server.sh > tritonserver.log 2>&1 &
```

健康检查：

```bash
curl -fsS http://127.0.0.1:8600/v2/health/ready
curl -fsS http://127.0.0.1:8600/v2/models/pipeline_asr/ready
```

启动日志出现以下模型均为 READY 即可：

```
# 默认（无说话人）
| vad          | 1 | READY |
| asr          | 1 | READY |
| punc         | 1 | READY |
| pipeline_asr | 1 | READY |

# --with-spk（带说话人）
| vad              | 1 | READY |
| asr              | 1 | READY |
| punc             | 1 | READY |
| spk              | 1 | READY |
| pipeline_asr_spk | 1 | READY |
```

## 6. 测试

```bash
cd /data/paraformer/test

# 无说话人（默认服务）
python3 test_client.py samples/asr_example.wav --model pipeline_asr
python3 test_client.py samples/test_multi.wav  --model pipeline_asr

# 带说话人（服务以 --with-spk 启动）
python3 test_client.py samples/test_multi.wav  --model pipeline_asr_spk
```

预期输出（示例，无说话人）：

```
model=pipeline_asr batch=1 elapsed=0.35s
key=audio
text: 欢迎大家来体验达摩院推出的语音识别模型。
timestamps=19
sentences=1 speakers=[-1]
```

带说话人时 `speakers` 会列出编号（从 0 开始），并逐句打印 `spk`。

字段说明：

- `text`：转写文本（UTF-8）；
- `timestamp`：全局时间戳 `[[start_ms, end_ms], ...]`；
- `sentences`（`pipeline_asr`）：分句 `start/end/text`；
- `sentence_info`（`pipeline_asr_spk`）：分句 `start/end/text/spk`。

压测：

```bash
python3 benchmark.py --model pipeline_asr --audio samples/cross.wav \
  --concurrency 40 --duration 60
```

接口细节见 `paraformer_api.md`。

## 7. 停止服务

```bash
# 前台运行时直接 Ctrl+C；后台运行时按 pid 停止
kill <tritonserver_pid>

# 停止并删除容器
docker rm -f paraformer
```

## 8. 常见问题

- **镜像不存在**：按 **2.2** 合并分片并 `docker load`（区分 910b/910c）。
- **容器内看不到发布包**：确认 `-v <宿主数据盘>:/data` 且发布包解压到 `/data/paraformer`。
- **端口被占用**：使用 `--http-port/--grpc-port/--metrics-port` 指定其它端口；容器用
  `--network host` 时端口直接占用宿主机端口。
- **模型未就绪 / 找不到权重或 ONNX**：确认已执行 `prepare_weights.sh`，且
  `model_repo/<模型>/1/iic/<model_id>` 软链指向 `paraformer_weights/` 下对应目录
  （vad/punc 指 `models-onnx`，asr/spk 指 `models-pytorch`）。
- **NPU 显存不足或卡号错误**：修改对应 `model_repo/<模型>/config.pbtxt` 的
  `device_ids` 后重启；或用 `ASCEND_RT_VISIBLE_DEVICES` 映射空闲卡；容器已用
  `--privileged` 暴露全部卡，无需改 `docker run`。
- **首次请求很慢**：Ascend 首次执行某形状会编译算子，启动已自动预热一条短音频；
  长音频首跑仍可能有编译开销，可预热后重试或用 `tools/warmup.py --all` 预跑全部样例。
