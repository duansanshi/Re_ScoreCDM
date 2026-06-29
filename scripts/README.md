# TurboDTI reproduction scripts guide

本文档说明 `scripts/` 目录下各脚本的实现逻辑、调用链，以及它们会调用原仓库中的哪些接口。当前脚本服务于 `NeurIPS_2026_Submission_v3.pdf` 中 TurboDTI 的三类复现实验：

- DDPM baseline：原始扩散模型多步、多样本采样。
- TurboDTI Stage 1：固定 sampling path 的 consistency/CM 加速采样。
- TurboDTI Stage 2：student one-pass 蒸馏模型训练或 checkpoint 测试。
- NFE/命令生成：不跑模型，只生成论文复现实验的辅助表格或命令。

这些脚本的设计目标是“包装旧代码、尽量少改旧代码”：runner 负责解析 CLI 参数、加载 YAML、动态导入旧模块、设置 checkpoint/path/sample pattern，然后调用原来的模型、dataset、LightningModule、`utils.train/evaluate` 等接口。

## 1. 共享工具层：`_turbo_runner_common.py`

这个文件不是直接运行的实验脚本，而是所有 runner 共用的配置和工具。

### 主要内容

- `DATASETS`：集中记录 `aqi`、`pems04`、`pems08` 三个数据集的默认配置。
  - YAML 配置：`base.yaml`、`traffic.yaml`、`traffic1.yaml`
  - 模型类：`main_model_aqi36.Score_aqi36`、`main_model_pems04.Score_Pems04`、`main_model_pems08.Score_Pems08`
  - DDPM dataset 模块：`dataset_aqi36`、`dataset_pems04`、`dataset_pems08`
  - Stage 1 datamaker：`aqi_datamaker`、`pems04_datamaker`、`pems08_datamaker`
  - Stage 2 student：`aqi_student`、`pems04_student`、`pems08_student`
  - 默认 checkpoint、Stage 1 path、默认 sample 数、Stage 2 sample pattern。
- `BACKBONE_ROOTS`：
  - `csdi` 指向当前仓库根目录。
  - `score_cdm` 指向 `ScoreCDM-TurboDTI/` 子目录。
- `repo_context(repo)`：临时切换工作目录和 `sys.path`，使同一套 runner 可以动态导入 CSDI 根目录代码或 `ScoreCDM-TurboDTI/` 里的同名代码。
- `build_config(args, meta)`：读取 YAML，并用显式 CLI 参数覆盖少量配置，例如 `batch_size/lr/num_steps/beta_start/beta_end`。
- `patch_sample_patterns(...)`：只修改 Stage 2 datamodule 里 `train_dataset.paths`，用于切换 DDPM/CM/hybrid teacher sample 文件路径；它不生成新的 `.pt` 样本。
- `load_state(...)`：把 checkpoint 加载到 LightningModule 的指定子模块，例如 `generator`、`teacher`、`student`。
- `result_payload(...)`：从模型对象上读取 `MAE/MSE/MRE`，连同参数和 config 写入 `result.json`。

### 关键默认值

默认 path 和 checkpoint 都来自 `DATASETS`。如果需要严格复现实验表中的某一组设置，应优先通过 CLI 显式传入：

```bash
--checkpoint / --teacher_ckpt / --init_ckpt
--path
--uniform_path_length
--nsample
--ddpm_pattern / --cm_pattern
--num_steps / --beta_start / --beta_end
```

## 2. DDPM baseline runner

### `run_csdi_ddpm.py`

用途：运行 CSDI 风格的 DDPM baseline，支持 `train` 或 `test`。

调用链：

1. 解析参数：`--dataset`、`--mode`、`--config`、`--device`、`--checkpoint`、`--nsample` 等。
2. 从 `_turbo_runner_common.DATASETS` 取当前数据集元信息。
3. `resolve_repo("csdi")` 选择当前仓库根目录。
4. `repo_context(repo)` 后动态导入原仓库接口：
   - `utils.train`
   - `utils.evaluate`
   - `dataset_*.get_dataloader`
   - `main_model_*.Score_*`
5. 调用 `get_dataloader(...)` 构造 train/valid/test dataloader。
6. 构造 `Score_*` 模型。
7. 若 `--mode train`，调用 `utils.train(model, config["train"], train_loader, valid_loader, foldername=...)`。
8. 若存在 checkpoint，调用 `model.load_state_dict(torch.load(...))`。
9. 调用 `utils.evaluate(model, test_loader, nsample=..., scaler=..., mean_scaler=..., foldername=...)`。
10. 写出：
    - `config.json`
    - `test_model.log`
    - `result.json`

注意：

- 默认 `--mode test`，不会训练。
- `--mode train` 会真正启动训练并写 checkpoint/日志。
- `--checkpoint` 不传时使用 `_turbo_runner_common.DATASETS[dataset]["checkpoint"]`。

### `run_score_cdm_ddpm.py`

用途：运行 `ScoreCDM-TurboDTI/` 子目录中的 Score-CDM DDPM baseline。

实现逻辑与 `run_csdi_ddpm.py` 基本相同，区别是：

- `resolve_repo("score_cdm")` 切到 `ScoreCDM-TurboDTI/`。
- 动态导入 `ScoreCDM-TurboDTI/` 下的 `main_model_*`、`dataset_*`、`utils` 等同名模块。
- 输出目录前缀为 `runs/reproduce/score_cdm_ddpm_*`。

注意：

- 这个脚本假设 `ScoreCDM-TurboDTI/` 内或其 import path 可见范围内存在兼容的 `utils.train/evaluate`、dataset 和 model 接口。
- `--mode train` 同样会启动真实训练。

## 3. Stage 1 fixed-path runner

### `run_csdi_s1.py`

用途：运行 TurboDTI Stage 1 fixed-path / uniform-path 采样评估。对应论文中用少量 diffusion steps 和少量 samples 降低 NFE 的实验。

调用链：

1. 解析参数：`--dataset`、`--teacher_ckpt`、`--path`、`--uniform_path_length`、`--nsample`、`--noise_mode` 等。
2. 选择 sampling path：
   - 优先使用 `--path 99,85,...`。
   - 如果传 `--uniform_path_length`，用 `uniform_descending_list(length, steps - 1)` 生成均匀递减 path。
   - 否则使用 `_turbo_runner_common.DATASETS[dataset]["path"]`。
3. `resolve_repo("csdi")` 后动态导入：
   - `aqi_datamaker.aqi_lightningmodule.AQI36LightningModule`
   - `pems04_datamaker.pems04_lightningmodule.PEMS04LightningModule`
   - `pems08_datamaker.pems08_lightningmodule.PEMS08LightningModule`
   - 对应 datamodule：`AQI36DataModule`、`PeMS04DataModule`、`PeMS08DataModule`
4. 构造 datamaker LightningModule。该模块内部使用原模型作为 `self.generator`。
5. 若传入或默认有 teacher checkpoint，调用 `load_state(model, "generator", checkpoint)`，覆盖 datamaker 内的 generator 权重。
6. 直接设置旧模块属性：
   - `model.list1 = path`
   - `model.n_samples = nsample`
7. 如 `--noise_mode uniform`，用 `patch_noise_mode()` 包装 `model.CMimpute(...)`，强制把原调用中的 `phased_flag` 改为 `False`，用于 SNR-NI -> Uniform 消融。
8. 调用 PyTorch Lightning：

```python
trainer.test(model=model, dataloaders=dm.test_dataloader())
```

9. 写出 `runs/reproduce/csdi_s1_<dataset>_<timestamp>/result.json`。

调用到的原代码接口：

- datamaker LightningModule 的 `test_step/test_epoch_end` 负责实际 MAE/MSE/MRE 统计。
- datamaker LightningModule 的 `CMimpute(...)` 负责 Stage 1 LEAP-and-RETREAT/CM sampling。
- datamaker 内部的 `generator.diffmodel` 是实际被反复调用的 denoising network。

注意：

- 这个脚本不训练模型，只调用 `trainer.test(...)`。
- `--noise_mode snr` 是默认行为，不改变旧 SNR-NI 逻辑。
- `--noise_mode uniform` 只在运行时 monkey-patch `CMimpute` 参数，不改源文件。

### `run_score_cdm_s1.py`

用途：运行 `ScoreCDM-TurboDTI/` 子目录中的 Stage 1 runner。

实现非常薄：

```python
from run_csdi_s1 import run
run("score_cdm")
```

也就是说，所有逻辑都复用 `run_csdi_s1.py`，仅通过 `resolve_repo("score_cdm")` 切换到 `ScoreCDM-TurboDTI/` 下导入同名 datamaker/student/model 文件。

## 4. Stage 2 student runner

### `run_csdi_s2.py`

用途：运行 TurboDTI Stage 2 one-pass student。默认只做 checkpoint test；只有显式传 `--fit` 才训练 student。

调用链：

1. 解析参数：
   - 训练开关：`--fit`
   - checkpoint：`--checkpoint`、`--teacher_ckpt`、`--init_ckpt`
   - loss 权重：`--alpha_kd`、`--alpha_gt`
   - warm-up：`--is_initialized` / `--no-is_initialized`
   - Huber quantile：`--huber_q`
   - sample mix：`--data_type DDPM|CM|hybrid`、`--ddpm_ratio`
   - sample 路径：`--ddpm_pattern`、`--cm_pattern`
2. 从 `_turbo_runner_common.DATASETS` 填充默认 `num_samples/huber_q/max_steps`。
3. 动态导入原 student 代码：
   - `aqi_student.aqi_student_lightningmodule.AQI36StudentLightningModule`
   - `pems04_student.pems04_student_lightningmodule.Pems04StudentLightningModule`
   - `pems08_student.pems08_student_lightningmodule.Pems08StudentLightningModule`
   - 对应 student datamodule。
4. 构造 student：
   - 如果传 `--checkpoint`，调用 `student_class.load_from_checkpoint(...)`。
   - 否则直接构造新的 student LightningModule。
5. 可选加载权重：
   - `--teacher_ckpt` -> `load_state(student, "teacher", teacher_ckpt)`
   - `--init_ckpt` -> `load_state(student, "student", init_ckpt)`
6. 构造 student datamodule。旧 datamodule 负责读取已有 `.pt` teacher samples。
7. 调用 `patch_sample_patterns(...)` 修改 `dm.train_dataset.paths`：
   - `DDPM`：全部用 DDPM sample pattern。
   - `CM`：全部用 CM sample pattern。
   - `hybrid`：按 `--ddpm_ratio` 随机混合 DDPM/CM pattern。
8. 构造 PyTorch Lightning `Trainer`。
9. 如果传 `--fit`：

```python
trainer.fit(model=student, train_dataloaders=dm.train_dataloader())
```

10. 始终执行：

```python
trainer.test(model=student, dataloaders=dm.test_dataloader())
```

11. 写出：
    - `checkpoints/last.ckpt` 或其他 Lightning checkpoint（仅 `--fit` 时）
    - `result.json`

调用到的原代码接口：

- student LightningModule 内部的 `self.teacher` 和 `self.student`。
- student LightningModule 的 `training_step` 计算 KD/GT loss。
- student LightningModule 的 `test_step/test_epoch_end` 统计 `MAE/MSE/MRE`。
- student datamodule 的 `train_dataset.paths` 决定读取哪些 `.pt` teacher samples。

注意：

- 默认不训练，必须传 `--fit` 才会启动训练。
- 这个脚本不生成 teacher samples，只读取已有 `.pt`。
- `--huber_q` 在 AQI student 中以 `quantile` 参数传入；如果某个 student 类不接受该参数，runner 会捕获 `TypeError` 后去掉该参数重试，保持兼容。

### `run_score_cdm_s2.py`

用途：运行 `ScoreCDM-TurboDTI/` 子目录中的 Stage 2 student runner。

实现非常薄：

```python
from run_csdi_s2 import run
run("score_cdm")
```

实际逻辑完全复用 `run_csdi_s2.py`，区别是导入路径切到 `ScoreCDM-TurboDTI/`。

## 5. 辅助脚本

### `make_nfe_table.py`

用途：生成论文 NFE 表，不加载 torch，不运行模型。

实现逻辑：

- 内置 `NFE_CONFIG`，记录每个 backbone/dataset 的：
  - `steps`
  - `ddpm_samples`
  - `s1_length`
  - `s1_samples`
- 计算公式：
  - DDPM NFE = `steps * ddpm_samples`
  - Stage 1 NFE = `s1_length * s1_samples`
  - Stage 2 NFE = `1`
- 支持输出 Markdown 或 CSV：

```bash
python scripts/make_nfe_table.py --backbone csdi
python scripts/make_nfe_table.py --backbone score_cdm --format csv --output runs/reproduce/nfe.csv
```

注意：

- 这是纯表格脚本，不检查 checkpoint，不读取数据，不调用模型。

### `print_csdi_commands.py`

用途：打印 CSDI 复现实验命令，不执行实验。

支持的 `--experiment`：

- `main`：DDPM/S1/S2 主链路命令。
- `s2_ablation`：Stage 2 warm-up、KD-only、GT-only、Equal、GT-dominant 等消融。
- `huber_q`：Huber quantile sweep。
- `mixup`：DDPM/CM sample mix ratio sweep。
- `s1_ablation`：`noise_mode snr`、`noise_mode uniform`、uniform path。
- `s1_nsample`：Stage 1 sample count sweep。

示例：

```bash
python scripts/print_csdi_commands.py --experiment main --dataset aqi
python scripts/print_csdi_commands.py --experiment s2_ablation --dataset all
```

注意：

- 这个脚本只是 `print(...)`，不会启动训练或测试。
- 打印出的命令仍需要人工确认 checkpoint/sample 是否存在。

### `print_score_cdm_commands.py`

用途：打印 Score-CDM 复现实验命令，不执行实验。

实现逻辑：

1. 复用 `print_csdi_commands.EXPERIMENTS` 中的命令生成函数。
2. 用 `translate(line)` 把命令中的：
   - `run_csdi_` 替换成 `run_score_cdm_`
   - `csdi_` 替换成 `score_cdm_`

因此它不会重新维护一套实验组合，只是把 CSDI 命令映射成 Score-CDM 命令。

## 6. 输出、读写资源和副作用

### 会读取的资源

- YAML 配置：
  - `config/base.yaml`
  - `config/traffic.yaml`
  - `config/traffic1.yaml`
  - 或 `ScoreCDM-TurboDTI/config/*`
- 数据加载接口：
  - `dataset_aqi36.get_dataloader`
  - `dataset_pems04.get_dataloader`
  - `dataset_pems08.get_dataloader`
  - datamaker/student datamodule 的 `test_dataloader/train_dataloader`
- checkpoint：
  - `--checkpoint`
  - `--teacher_ckpt`
  - `--init_ckpt`
  - 或 `_turbo_runner_common.DATASETS` 中的默认路径。
- Stage 2 `.pt` samples：
  - `sample_AQI_DDPM/sample_{}.pt`
  - `sample_AQI_CM/sample_{}.pt`
  - `sample_pems04_DDPM/sample_{}.pt`
  - `sample_pems04_CM/sample_{}.pt`
  - `sample_pems08_DDPM/sample_{}.pt`
  - `sample_pems08_CM/sample_{}.pt`
  - 或 CLI 指定的 `--ddpm_pattern/--cm_pattern`。

### 会写出的资源

- DDPM runner：
  - `runs/reproduce/<backbone>_ddpm_<dataset>_<timestamp>/config.json`
  - `test_model.log`
  - `result.json`
  - 如果 `--mode train`，还会写训练 checkpoint/日志。
- Stage 1 runner：
  - `runs/reproduce/<backbone>_s1_<dataset>_<timestamp>/result.json`
- Stage 2 runner：
  - `runs/reproduce/<backbone>_s2_<dataset>_<timestamp>/result.json`
  - 如果 `--fit`，还会写 `checkpoints/`。
- NFE 脚本：
  - 默认写 stdout。
  - 传 `--output` 时写指定文件。
- print 命令脚本：
  - 只写 stdout。

## 7. 哪些脚本会真正跑实验

会跑模型测试或训练：

- `run_csdi_ddpm.py`
- `run_score_cdm_ddpm.py`
- `run_csdi_s1.py`
- `run_score_cdm_s1.py`
- `run_csdi_s2.py`
- `run_score_cdm_s2.py`

不会跑模型：

- `_turbo_runner_common.py`
- `make_nfe_table.py`
- `print_csdi_commands.py`
- `print_score_cdm_commands.py`

默认不训练、但可能测试：

- `run_csdi_ddpm.py --mode test`
- `run_score_cdm_ddpm.py --mode test`
- `run_csdi_s1.py`
- `run_score_cdm_s1.py`
- `run_csdi_s2.py`（不传 `--fit`）
- `run_score_cdm_s2.py`（不传 `--fit`）

会训练的显式开关：

- `run_csdi_ddpm.py --mode train`
- `run_score_cdm_ddpm.py --mode train`
- `run_csdi_s2.py --fit`
- `run_score_cdm_s2.py --fit`

## 8. 推荐阅读顺序

如果想理解实现逻辑，建议按这个顺序读：

1. `_turbo_runner_common.py`：先理解 dataset 元信息和动态导入机制。
2. `run_csdi_ddpm.py`：最直接的 train/evaluate 包装。
3. `run_csdi_s1.py`：理解 Stage 1 如何设置 `list1/n_samples` 和 `noise_mode`。
4. `run_csdi_s2.py`：理解 Stage 2 如何构造 student、加载 teacher/init checkpoint、切换 sample pattern。
5. `run_score_cdm_*.py`：确认它们只是切换 backbone root。
6. `make_nfe_table.py` 和 `print_*_commands.py`：理解无 GPU 辅助脚本。

## 9. 当前实现边界

- 脚本只负责统一入口，不保证默认 checkpoint 和 sample 文件一定存在；正式复现前应先检查路径。
- Stage 1 不运行 ESPO 搜索，只使用固定 path 或 CLI 生成的 uniform path。
- Stage 2 不生成 teacher samples，只读取已有 `.pt` 样本。
- Score-CDM wrapper 依赖 `ScoreCDM-TurboDTI/` 下同名接口兼容；如果后续 Score-CDM 代码结构变化，需要同步更新 `_turbo_runner_common.DATASETS` 或 wrapper。
- `make_nfe_table.py` 的数值来自脚本内置配置，用于复现论文 NFE 口径，不代表实际运行时自动统计。
