# TurboDTI/PriSTI 代码整理与实验复现计划

本文档基于 `CLAUDE.md`、`NeurIPS_2026_Submission_v3.pdf` 和当前仓库代码整理，目标是把论文中各类实验拆成可执行的复现流程。按你的要求，以下计划不复现：

- ESPO 路径搜索过程：不运行 `evolutionary_search*.py` 去重新搜索采样路径，只使用论文/现有脚本中的固定采样路径。
- Stage 2 训练样本生成过程：不重新生成 DDPM/CM teacher samples，只使用仓库已有的 `sample_*/*.pt` 样本目录。

## 0. 当前代码状态判断

仓库主体是 PriSTI backbone 的 TurboDTI 实现，包含：

- PriSTI/DDPM backbone：`exe_aqi36.py`、`exe_pems04.py`、`exe_pems08.py`、`main_model.py`、`diff_models.py`、`layers.py`
- Stage 1 CM/CMS 评估：`UfoPri_test.py`、`UfoPri_test_Pems04.py`、`UfoPri_test_Pems08.py` 及对应 `UfoPri_LightningModule_*`
- Stage 2 student KD：`aqi_student_trainer.py`、`aqi_student_lightningmodule.py`、`aqi_student_datamodule.py`
- 更干净的说明目录：`TurboDTI_PriSTI/`，但根目录脚本和数据/ckpt 更完整

需要优先整理的问题：

- 多个脚本硬编码了 GPU、checkpoint 绝对路径、采样路径、训练/测试开关、输出目录。
- `exe_aqi36.py` 当前默认直接加载一个绝对路径 checkpoint，并注释掉训练/`--modelfolder` 逻辑，需要恢复成可配置。
- Stage 2 目前只看到 AQI student 主链路；PeMS04/PeMS08 的 student 复现实验可能需要参考 `pems04_student_*` 和对应样本目录补齐统一入口。
- 当前仓库没有完整 CSDI/Score-CDM 训练代码。论文 Table 1 中 CSDI、Score-CDM 的结果只能作为外部复现/接入项；当前仓库可优先复现 PriSTI 相关结果。

## 1. 前置整理流程

### 1.1 环境与目录

1. 使用论文环境：

   ```bash
   conda env create -f environment.yml
   conda activate mypogevon
   ```

2. 确认数据目录：

   ```text
   data/pm25/
   data/PEMS04/
   data/PEMS08/
   ```

3. 确认 teacher checkpoint：

   ```text
   save/aqi36/model.pth
   save/pems04/model.pth
   save/pems08/model.pth
   ```

   如果实际 checkpoint 名称不同，统一通过命令行参数传入，不再写死绝对路径。

4. 确认 Stage 2 已有样本目录：

   ```text
   sample_easyKD/ or sample_AQI_DDPM/
   sample_saved/
   sample_pems04/
   sample_pems04_consistency_pristi/
   samples_DDPM/Pems08/
   ```

### 1.2 代码整理目标

先做一层“复现入口整理”，不改核心模型逻辑：

- 为 DDPM baseline 脚本补齐 `--mode train|test`、`--checkpoint`、`--output_dir`、`--device`、`--nsample`。
- 为 Stage 1 评估脚本补齐 `--checkpoint`、`--teacher_ckpt`、`--path`、`--num_samples`、`--seed`、`--result_file`。
- 为 Stage 2 训练/测试脚本补齐 `--train`、`--checkpoint`、`--teacher_ckpt`、`--sample_dir_ddpm`、`--sample_dir_cm`、`--data_type`、`--ddpm_ratio`、`--alpha_kd`、`--alpha_gt`、`--huber_q`、`--max_steps`。
- 把论文固定超参数写入一个实验配置文件，例如 `configs/reproduce_pristi.yaml`，减少在脚本里反复改常量。
- 输出统一落到 `runs/reproduce/<experiment_name>/`，同时保存 `config.json`、stdout 日志和最终 MAE/latency/FLOPs/NFE。

## 2. 论文实验到复现任务映射

### 2.1 Table 1 主结果：RQ1/RQ2 效果与效率

论文内容：

- 数据集：AQI、PeMS04、PeMS08
- 方法：DDPM 原始模型、TurboDTI-S1、TurboDTI-S2
- backbone：CSDI、PriSTI、Score-CDM
- 指标：MAE、latency、FLOPs

当前仓库优先复现 PriSTI 三个数据集：

| 项目 | AQI | PeMS04 | PeMS08 |
|---|---:|---:|---:|
| PriSTI-DDPM MAE | 8.90 | 14.60 | 9.91 |
| PriSTI-S1 MAE | 8.92 | 14.58 | 9.99 |
| PriSTI-S2 MAE | 9.01 | 14.64 | 10.10 |
| S1 path length `T'` | 7 | 4 | 4 |
| S1 samples `n'` | 10 | 10 | 10 |
| DDPM samples | 100 | 100 | 100 |

复现流程：

1. DDPM baseline：
   - AQI：`exe_aqi36.py --mode test --checkpoint save/aqi36/model.pth --nsample 100`
   - PeMS04：`exe_pems04.py --mode test --checkpoint save/pems04/model.pth --nsample 100`
   - PeMS08：`exe_pems08.py --mode test --checkpoint save/pems08/model.pth --nsample 100`
2. Stage 1：
   - AQI：`UfoPri_test.py`，固定 path 使用现有脚本中的 `[99, 85, 81, 41, 40, 25, 10]`
   - PeMS04：`UfoPri_test_Pems04.py`，固定 path 长度为 4
   - PeMS08：`UfoPri_test_Pems08.py`，固定 path 长度为 4
3. Stage 2：
   - AQI：`aqi_student_trainer.py --train false --checkpoint <s2_ckpt>`
   - PeMS04/PeMS08：整理 `pems04_student_trainer.py`、对应 PeMS08 脚本或新增统一入口；使用已有 student checkpoint 或按 Table A4 训练步数重新训练。
4. 记录 latency：
   - 在 `evaluate()`、Lightning `test_step` 外层加入 CUDA event 或 `time.perf_counter()`。
   - 每个配置 warm-up 若干 batch，统计平均每个 imputation 的 ms。
5. 记录 FLOPs：
   - 优先用论文中的网络单次 FLOPs × NFE 复算。
   - 若需要代码测量，再接入 `fvcore`/`ptflops`，但这属于整理增强项。

CSDI/Score-CDM：

- 当前仓库没有完整 backbone 训练与评估入口。计划中只保留论文结果表格占位。
- 若后续提供对应代码，按同样接口接入 `run_ddpm`、`run_s1`、`run_s2`。

### 2.2 Table 2a：PriSTI Stage 1 消融

论文对比：

| 方法 | AQI | PeMS04 | PeMS08 |
|---|---:|---:|---:|
| TurboDTI-S1 | 8.92 | 14.58 | 9.99 |
| SNR-NI -> Uniform | 9.00 | 14.79 | 10.08 |
| ESPO -> Random Path | 9.07 | 14.80 | 10.11 |
| ESPO -> Uniform Path | 8.97 | 14.78 | 10.07 |
| DDIM | 9.71 | 15.38 | 10.47 |
| FastSTI | 13.05 | 15.26 | 11.36 |
| DPM-Solver++ | 10.32 | 15.29 | 10.58 |

复现流程：

1. 不跑 ESPO 搜索，只准备三类固定 path：
   - ESPO path：从脚本/论文固定值读取。
   - Random path：固定 5 个随机种子，生成后保存到 `configs/paths/pristi_<dataset>_random.json`。
   - Uniform path：用脚本里的 `uniform_descending_list(T')` 生成，保存到配置文件。
2. SNR-NI 消融：
   - 给 `UfoPri_LightningModule_x0_skip_test.py` 增加 `noise_mode=snr|uniform` 参数。
   - `snr`：目标 step SNR >= 10 时不注入噪声。
   - `uniform`：每次 RETREAT 都按 Eq. 4 注入噪声。
3. DDIM/DPM-Solver++：
   - DDIM 使用与 S1 相同 step 数/采样路径。
   - DPM-Solver++ 使用二阶 multistep 和 `time_uniform` skip schedule。
   - 当前仓库有 `dpm_solver_pytorch.py`，需要整理一个 `eval_solver_baseline.py`。
4. FastSTI：
   - 当前仓库有 `faststi_reference_sampler.py`，先以论文附录 A8/A9 为目标复现 PriSTI accuracy/latency。

### 2.3 Table 2b：PriSTI Stage 2 消融

论文对比：

| 方法 | αKD | αGT | AQI | PeMS04 | PeMS08 |
|---|---:|---:|---:|---:|---:|
| TurboDTI-S2 | 1.0 | 0.05 | 9.01 | 14.64 | 10.10 |
| w/o Warm-up | 1.0 | 0.05 | 9.16 | 15.88 | 11.15 |
| KD-only | 1.0 | 0.0 | 9.09 | 14.65 | 10.16 |
| GT-only | 0.0 | 1.0 | 10.74 | 15.28 | 10.91 |
| Equal | 1.0 | 1.0 | 9.49 | 14.80 | 10.52 |
| GT-dominant | 0.05 | 1.0 | 10.71 | 15.17 | 11.86 |

复现流程：

1. 使用已有 Stage 2 样本，不生成新样本。
2. 为 `aqi_student_trainer.py` 参数化：
   - `is_initialized=true|false`
   - `alpha_kd`
   - `alpha_gt`
   - `huber_q`
   - `max_steps`
   - `sample_dir`
3. 每个配置保存一个 ckpt 和测试结果。
4. AQI 先跑通完整 6 组；PeMS04/PeMS08 在对应 student datamodule 整理后复现。

### 2.4 Table A4/A5/A6：超参数核对

PriSTI-Turbo 复现采用 Table A4：

| 参数 | AQI | PeMS04 | PeMS08 |
|---|---:|---:|---:|
| DDPM batch size | 16 | 16 | 16 |
| beta range | 0.0001-0.2 | 0.0001-0.2 | 0.0001-0.2 |
| DDPM steps | 100 | 50 | 50 |
| DDPM sampling | 100 | 100 | 100 |
| optimizer | AdamW | AdamW | AdamW |
| lr | 1e-3 | 1e-3 | 1e-3 |
| epochs | 200 | 200 | 200 |
| S1 `n'` | 10 | 10 | 10 |
| S1 `T'` | 7 | 4 | 4 |
| ESPO population | 50 | 50 | 50 |
| ESPO generations | 10 | 10 | 10 |
| ESPO mutation prob | 0.3 | 0.3 | 0.3 |
| S2 training samples | 4277 | 742 | 780 |
| S2 lr | 5e-4 | 1e-4 | 1e-4 |
| S2 training steps | 276360 | 148400 | 156000 |
| mix-up rate η | 100% | 100% | 100% |
| αKD | 1.0 | 1.0 | 1.0 |
| αGT | 0.05 | 0.05 | 0.05 |
| Huber quantile q | 0.60 | 0.60 | 0.90 |

说明：

- ESPO population/generation/mutation 只作为论文设置记录，不在本计划中运行搜索。
- `mix-up rate η=100%` 按论文表格理解为使用 DDPM teacher targets；若当前代码 `data_type=ddpm` 对应 `sample_easyKD/`，复现时保持一致。

### 2.5 Figure A2：PriSTI 超参敏感性

复现实验：

1. S1 path length `T'`：
   - AQI 上测试 `T' = 1, 4, 7, 10, 15, 20`。
   - 不搜索路径；为每个长度使用固定 uniform path 或已有最佳 path 子集/扩展版本，并在结果中明确标注。
   - 指标：MAE、FLOPs。
2. S1 sampling number `n'`：
   - AQI 上测试 `n' = 1, 10, 20, ..., 100`。
   - 对 CM 和 DDPM 分别跑 MAE/FLOPs 曲线。
3. S2 mix-up rate η：
   - AQI 上测试 `η = 100%, 70%, 50%, 30%, 0%`。
   - 不生成新样本，只在已有 DDPM/CM sample pool 中按比例取样。

### 2.6 Figure A4：PriSTI Dynamic Huber quantile 敏感性

复现实验：

- 数据集：AQI、PeMS04、PeMS08
- `q` 值：`0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9`
- 其他参数固定为 Table A4 的 S2 设置。
- 输出：每个数据集的 MAE 曲线。

优先级：

- AQI 最先跑，因为当前 AQI student 入口最完整。
- PeMS04/PeMS08 在 student 入口整理完成后再跑。

### 2.7 Table A8/A9/A10：FastSTI、latency、NFE 补充效率实验

Table A8 复现目标：

| 方法 | AQI | PeMS04 | PeMS08 |
|---|---:|---:|---:|
| CSDI-S1 | 9.62 | 15.45 | 10.45 |
| CSDI-FastSTI-2NA | 9.50 | 15.52 | 10.46 |
| PriSTI-S1 | 8.92 | 14.58 | 9.99 |
| PriSTI-FastSTI-2NA | 9.46 | 15.14 | 10.38 |

当前仓库优先做 PriSTI-FastSTI。

Table A9 latency：

- 统一写一个 latency runner，支持 `method=s1|s2|ddim|dpm_solver|faststi`。
- 每个方法按论文相同 sample/step 数运行。
- 输出平均 ms，目标对齐 Table A9。

Table A10 NFE：

- 这个不需要大量运行，可以由配置直接计算：
  - DDPM：`steps * samples`
  - S1：`T' * n'`
  - S2：`1`
- 复现脚本只需读取配置生成表格。

### 2.8 Table A11：PeMS08 KD/GT 比例扩展消融

论文设置：

| KD/GT ratio | αKD | αGT | MAE |
|---:|---:|---:|---:|
| 20.00 | 1.0 | 0.05 | 10.10 |
| 5.00 | 1.0 | 0.20 | 10.12 |
| 2.86 | 1.0 | 0.35 | 10.26 |
| 2.00 | 1.0 | 0.50 | 10.36 |
| 0.50 | 0.5 | 1.0 | 10.70 |
| 0.35 | 0.35 | 1.0 | 10.79 |
| 0.20 | 0.2 | 1.0 | 10.73 |
| 0.05 | 0.05 | 1.0 | 11.14 |

复现流程：

- 只在 PeMS08 student 入口整理完成后执行。
- 使用已有 PeMS08 Stage 2 样本。
- 固定 warm-up=true、q=0.90、训练步数 156000。

### 2.9 Table A12：缺失率鲁棒性

论文内容：

- 数据集：PeMS04、PeMS08
- 缺失率：10%、30%、50%、70%、90%
- backbone：PriSTI、CSDI、Score-CDM
- 方法：DDPM、S1、S2

当前仓库优先复现 PriSTI：

1. 参数化 dataset loader 的 mask rate。
2. 对每个缺失率分别运行：
   - DDPM baseline
   - S1 固定 path
   - S2 已训练 student 或对应缺失率重新训练 student
3. 注意论文 Table A12 可能需要按缺失率重新构造测试 mask；如果当前 dataset loader 只支持固定 mask，需要先补 `--missing_rate`。

## 3. 推荐执行顺序

1. 代码整理：
   - 参数化 `exe_aqi36.py`、`UfoPri_test.py`、`aqi_student_trainer.py`
   - 把 AQI 跑通，形成统一日志与结果 CSV
2. PriSTI/AQI 主链路：
   - DDPM baseline
   - S1 fixed path
   - S2 checkpoint test
   - S2 六组消融
3. 扩展到 PeMS04/PeMS08：
   - 整理 `UfoPri_test_Pems04.py`、`UfoPri_test_Pems08.py`
   - 整理/补齐 student trainer/datamodule
4. 效率实验：
   - latency runner
   - NFE table generator
   - FLOPs 复算/测量
5. 补充实验：
   - S1 path length / sample number
   - S2 mix-up rate
   - Dynamic Huber q
   - FastSTI / DDIM / DPM-Solver++
   - missing rate robustness
6. 外部 backbone：
   - 若提供 CSDI/Score-CDM 代码，再接入同一 runner 复现 Table 1、A7、A12 的非 PriSTI 部分。

## 4. 建议输出文件

整理后建议生成以下文件，便于复现实验审计：

```text
configs/reproduce_pristi.yaml
configs/paths/pristi_aqi.json
configs/paths/pristi_pems04.json
configs/paths/pristi_pems08.json
scripts/run_pristi_ddpm.py
scripts/run_pristi_s1.py
scripts/run_pristi_s2.py
scripts/run_latency.py
scripts/make_nfe_table.py
runs/reproduce/results_main_table.csv
runs/reproduce/results_ablation_s1.csv
runs/reproduce/results_ablation_s2.csv
runs/reproduce/results_hyperparams.csv
```

## 5. 验收标准

最小可交付：

- `PriSTI-DDPM / PriSTI-S1 / PriSTI-S2` 在 AQI 上可一键测试。
- 输出 MAE、latency、NFE，并保存配置和日志。
- S2 的 `αKD/αGT/warm-up/q/sample_dir` 不再需要手改代码。

完整 PriSTI 复现：

- Table 1 中 PriSTI 三个数据集的主结果。
- Table 2a/2b 中 PriSTI 消融。
- Figure A2、Figure A4、Table A8/A9/A10/A11/A12 中 PriSTI 可覆盖部分。

超出当前仓库范围：

- CSDI 和 Score-CDM 的完整复现，需要补齐对应 backbone 代码、checkpoint 和 student 入口。
- ESPO 搜索过程与 S2 teacher sample 生成过程按本计划跳过，不作为验收项。

## 6. 已整理的统一脚本

新增脚本位于 `scripts/`，默认尽量保持原脚本实验设定；只有显式传入参数时才覆盖 YAML 或旧脚本默认值。

### 6.1 DDPM/PriSTI baseline

```bash
python scripts/run_pristi_ddpm.py --dataset aqi --device cuda:0 --nsample 100
python scripts/run_pristi_ddpm.py --dataset pems04 --device cuda:0 --nsample 100
python scripts/run_pristi_ddpm.py --dataset pems08 --device cuda:0 --nsample 100
```

常用可覆盖参数：

```text
--checkpoint
--output_dir
--targetstrategy
--missing_pattern
--batch_size
--lr
--epochs
--num_steps
--beta_start
--beta_end
```

### 6.2 TurboDTI Stage 1 固定路径评估

默认使用现有脚本中选中的采样路径，不运行 ESPO 搜索：

```bash
python scripts/run_pristi_s1.py --dataset aqi --device cuda:0 --nsample 10
python scripts/run_pristi_s1.py --dataset pems04 --device cuda:0 --nsample 10
python scripts/run_pristi_s1.py --dataset pems08 --device cuda:0 --nsample 10
```

指定采样路径或 uniform path：

```bash
python scripts/run_pristi_s1.py --dataset aqi --path 99,85,81,41,40,25,10
python scripts/run_pristi_s1.py --dataset aqi --uniform_path_length 7
```

### 6.3 TurboDTI Stage 2 student 训练/测试

测试已有 student checkpoint：

```bash
python scripts/run_pristi_s2.py --dataset aqi --checkpoint <student.ckpt> --device cuda:0
```

训练 student，仍使用已有 teacher samples，不生成新样本：

```bash
python scripts/run_pristi_s2.py --dataset aqi --fit --device cuda:0 \
  --alpha_kd 1.0 --alpha_gt 0.05 --huber_q 0.6 \
  --data_type ddpm --num_samples 4277 --max_steps 276360
```

常用消融参数：

```text
--alpha_kd / --alpha_gt
--huber_q
--is_initialized / --no-is_initialized
--teacher_ckpt / --init_ckpt / --checkpoint
--data_type ddpm|ddim|hybrid
--ddpm_ratio
--ddpm_pattern / --cm_pattern
--num_samples
--lr
--max_steps / --epochs
```

脚本输出：

- 默认写入 `runs/reproduce/<stage>_<dataset>_<timestamp>/`
- Stage 1/Stage 2 会保存 `result.json`，包含 MAE/MSE、关键参数和实际 config
- Stage 2 会保存 Lightning checkpoint 到输出目录下的 `checkpoints/`

### 6.4 实现上下文与默认值策略

本轮脚本整理遵循“默认不改变原实验设定，只增加显式覆盖入口”的原则：

- 原始脚本仍保留，不要求删除或替换；新增 runner 只是提供统一入口。
- YAML 中已有的 `batch_size/lr/num_steps/beta_start/beta_end` 默认不改；只有传入同名 CLI 参数时才覆盖。
- Stage 1 不运行 ESPO 搜索。默认采样路径使用原测试脚本中选中的 path：
  - AQI：`[99, 85, 81, 41, 40, 25, 10]`
  - PeMS04：`[49, 42, 41, 10]`
  - PeMS08：`[49, 42, 41, 10]`
- Stage 2 不生成新的 teacher samples。`run_pristi_s2.py` 只从已有 `.pt` 样本读取 `teacher_sample`。
- 新增脚本默认 checkpoint 指向当前仓库中已存在的 teacher 权重：
  - AQI：`save/aqi36/model.pth`
  - PeMS04：`save/PEMS04_point_20241108_205556/model.pth`
  - PeMS08：`save/PEMS08_point_20241108_205725/model.pth`
- 若默认 checkpoint 不适合某个实验，应显式传 `--checkpoint`、`--teacher_ckpt` 或 `--init_ckpt`，不要手改脚本。

为支持统一 runner，对少量原模块做了兼容性参数化，默认值保持原脚本行为：

| 文件 | 新增可选参数 | 默认行为 |
|---|---|---|
| `UfoPri_LightningModule_x0_skip_test.py` | `teacher_ckpt` | 默认仍加载 `save/aqi36/model.pth` |
| `UfoPri_LightningModule_Pems04.py` | `teacher_ckpt` | 默认仍加载原 PeMS04 teacher 路径 |
| `UfoPri_LightningModule_Pems08.py` | `teacher_ckpt` | 默认仍加载原 PeMS08 teacher 路径 |
| `aqi_student_lightningmodule.py` | `teacher_ckpt/init_ckpt/huber_q` | 默认 `huber_q=0.6`，初始化仍继承 teacher |
| `pems04_student_lightningmodule.py` | `teacher_ckpt/init_ckpt/huber_q/lr` | 默认 `huber_q=0.75`、`lr=1e-4` |
| `pems08_student_lightningmodule.py` | `teacher_ckpt/init_ckpt/huber_q/lr` | 默认 `huber_q=0.75`、`lr=1e-4` |

注意：论文 Table A4 中 PeMS04/PeMS08 的 `huber_q` 与部分旧脚本默认值不完全一致。本轮没有擅自改旧默认；复现论文表格时请显式传入论文设定，例如 `--huber_q 0.6` 或 `--huber_q 0.9`。

### 6.5 运行环境与验证状态

新增脚本做了依赖懒加载，因此 `--help` 不需要当前 shell 预先安装 `torch/pytorch_lightning`；真正运行实验仍需先激活项目环境：

```bash
conda activate mypogevon
```

已完成的轻量验证：

```bash
python -m py_compile scripts/run_pristi_ddpm.py scripts/run_pristi_s1.py scripts/run_pristi_s2.py
python scripts/run_pristi_ddpm.py --help
python scripts/run_pristi_s1.py --help
python scripts/run_pristi_s2.py --help
```

未执行完整训练/测试，以避免占用 GPU 或产生额外实验输出。首次正式复现建议先用较小设置做 smoke test，例如：

```bash
python scripts/run_pristi_s1.py --dataset aqi --device cuda:0 --nsample 1 --output_dir runs/smoke/s1_aqi
```

### 6.6 新增补充脚本与扩展覆盖

本轮继续完善后，新增两个轻量脚本：

```text
scripts/make_nfe_table.py
scripts/print_pristi_commands.py
```

`make_nfe_table.py` 用论文设置直接生成 NFE 表，不需要加载 torch，也不运行模型：

```bash
python scripts/make_nfe_table.py --backbone pristi
python scripts/make_nfe_table.py --backbone pristi --format csv --output runs/reproduce/pristi_nfe.csv
python scripts/make_nfe_table.py --format markdown
```

默认内置 Table A10 对应的 NFE 配置：

| Backbone | Dataset | DDPM NFE | S1 NFE | S2 NFE |
|---|---|---:|---:|---:|
| CSDI | AQI/PeMS04/PeMS08 | 5000 | 70 | 1 |
| PriSTI | AQI | 10000 | 70 | 1 |
| PriSTI | PeMS04/PeMS08 | 5000 | 40 | 1 |
| Score-CDM | AQI | 2000 | 35 | 1 |
| Score-CDM | PeMS04/PeMS08 | 1000 | 20 | 1 |

`print_pristi_commands.py` 只打印批量实验命令，不执行实验。适合先审查参数，再复制到 shell 或调度系统中运行：

```bash
python scripts/print_pristi_commands.py --experiment s2_ablation --dataset aqi
python scripts/print_pristi_commands.py --experiment huber_q --dataset pems08
python scripts/print_pristi_commands.py --experiment mixup --dataset aqi
python scripts/print_pristi_commands.py --experiment s1_path_length --dataset aqi
python scripts/print_pristi_commands.py --experiment s1_nsample --dataset aqi
python scripts/print_pristi_commands.py --experiment s1_ablation --dataset pems04
```

当前支持的命令集合：

| `--experiment` | 覆盖的论文实验 | 说明 |
|---|---|---|
| `s2_ablation` | Table 2b | warm-up、KD-only、GT-only、Equal、GT-dominant |
| `huber_q` | Figure A4 | `q=0.3...0.9` |
| `mixup` | Figure A2(c) | `ddpm_ratio=1.0/0.7/0.5/0.3/0.0` |
| `s1_path_length` | Figure A2(a) | uniform path length sweep |
| `s1_nsample` | Figure A2(b) | S1 sample count sweep |
| `s1_ablation` | Table 2a 部分 | `noise_mode=snr` vs `noise_mode=uniform` |

Stage 1 现在额外支持：

```bash
python scripts/run_pristi_s1.py --dataset aqi --noise_mode snr
python scripts/run_pristi_s1.py --dataset aqi --noise_mode uniform
```

实现方式：原模块中的 SNR-NI 默认逻辑保持为 `noise_mode=snr`；`noise_mode=uniform` 会在低噪声阶段也继续使用 RETREAT 噪声注入，用于复现 Table 2a 的 `SNR-NI -> Uniform` 消融。默认值仍是 `snr`，因此旧行为不变。

完成这些补充后，当前“一键或命令生成可覆盖”的 PriSTI 实验包括：

- Table 1：PriSTI-DDPM、PriSTI-S1、PriSTI-S2 主结果。
- Table 2a：PriSTI-S1、SNR-NI -> Uniform、Random/Uniform path 可通过 `--path` 或 `--uniform_path_length` 指定；DDIM/FastSTI/DPM-Solver++ 仍待单独 runner。
- Table 2b：PriSTI-S2 全部 loss/warm-up 消融。
- Figure A2：S1 path length、S1 sample count、S2 mix-up rate。
- Figure A4：Dynamic Huber `q` sweep。
- Table A10：NFE 表格直接生成。

## 8. CSDI/Score-CDM 复现入口整理

本节对应 `codex_prompt.md` 的当前任务：在当前 CSDI 工作树中沿用 PriSTI 的整理方式，优先新增统一 runner，尽量不改原始训练/测试脚本。

### 8.1 当前仓库结构判断

当前工作树可直接识别的 CSDI 相关入口：

```text
exe_aqi36.py / exe_pems04.py / exe_pems08.py          # CSDI DDPM baseline 旧入口
AQI_datamaker/ PeMS04_datamaker/ PeMS08_datamaker/    # Stage 1 fixed-path/采样评估相关代码
AQI_student/ PeMS04_student/ PeMS08_student/          # Stage 2 student KD 相关代码
config/base.yaml config/traffic.yaml                  # CSDI 默认配置
samples_aqi36_*_csdi/ sample_pems04_*_csdi/ sample_pems08_*_csdi/  # 已有 teacher samples
```

当前工作树没有发现独立 Score-CDM backbone 的训练、Stage 1、Stage 2 代码入口；因此 Score-CDM 目前只整理 NFE/命令占位，不能伪造可运行实验。

### 8.2 已新增脚本

```text
scripts/run_csdi_ddpm.py       # CSDI DDPM baseline train/test runner
scripts/run_csdi_s1.py         # CSDI TurboDTI Stage 1 fixed-path runner
scripts/run_csdi_s2.py         # CSDI TurboDTI Stage 2 student train/test runner
scripts/make_nfe_table.py      # PriSTI/CSDI/Score-CDM NFE 表生成，无 GPU
scripts/print_csdi_commands.py # CSDI 批量命令打印，无 GPU
```

这些脚本默认不启动长训练；`run_csdi_s2.py` 只有传 `--fit` 才训练。`print_csdi_commands.py` 只打印命令，不执行实验。

### 8.3 已做的最小参数化

未修改 `exe_*.py` 和旧 trainer 的默认执行流。为了让新增 runner 能控制实验，只对以下模块新增可选参数；不传参数时保持旧硬编码默认值：

```text
AQI_datamaker/aqi_lightningmodule.py       -> teacher_ckpt, noise_mode
PeMS04_datamaker/pems04_lightningmodule.py -> teacher_ckpt, noise_mode
PeMS08_datamaker/pems08_lightningmodule.py -> teacher_ckpt, noise_mode
AQI_student/aqi_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
PeMS04_student/pems04_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
PeMS08_student/pems08_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
AQI/PeMS04/PeMS08 student datamodule       -> ddpm_pattern, cm_pattern
```

`noise_mode=snr` 是默认行为：低噪声阶段沿用原代码直接使用 `X0_t`。`noise_mode=uniform` 显式启用后，低噪声阶段也使用含噪声的 `x_tminus1`，用于 SNR-NI 消融。

### 8.4 当前可覆盖实验

CSDI 当前可覆盖：

- DDPM baseline：AQI、PeMS04、PeMS08 的 train/test runner。
- Stage 1：AQI、PeMS04、PeMS08 的 fixed path、uniform path length、`noise_mode snr|uniform`。
- Stage 2：AQI、PeMS04、PeMS08 的 student checkpoint test，以及显式 `--fit` 的 KD/GT/warm-up/Huber q/sample mix 参数化训练。
- NFE：CSDI 与 Score-CDM 的论文 NFE 表可生成。

Score-CDM 当前可覆盖：

- `scripts/make_nfe_table.py --backbone score_cdm` 只生成论文 NFE 表。
- 缺少 Score-CDM backbone、dataset wrapper、checkpoint、Stage 1/Stage 2 student 入口，暂不能运行 DDPM/S1/S2。

### 8.5 常用命令

```bash
python scripts/run_csdi_ddpm.py --dataset aqi --mode test --device cuda:0
python scripts/run_csdi_s1.py --dataset aqi --device cuda:0 --nsample 10
python scripts/run_csdi_s1.py --dataset aqi --noise_mode uniform
python scripts/run_csdi_s2.py --dataset aqi --checkpoint <student.ckpt> --device cuda:0
python scripts/run_csdi_s2.py --dataset aqi --fit --alpha_kd 1.0 --alpha_gt 0.05 --huber_q 0.9
python scripts/make_nfe_table.py --backbone csdi
python scripts/make_nfe_table.py --backbone score_cdm
python scripts/print_csdi_commands.py --experiment s2_ablation --dataset aqi
```

### 8.6 缺失资源与 blocker

- Score-CDM：本轮已为 `ScoreCDM-TurboDTI/` 同构代码新增 DDPM/S1/S2 wrapper；正式运行前仍需确认 checkpoint、sample 和外层 `utils.train/evaluate` 兼容。
- CSDI full reproduction：是否能直接运行取决于硬编码默认 checkpoint 和 sample 文件是否存在；runner 已提供 `--checkpoint`、`--teacher_ckpt`、`--init_ckpt`、`--ddpm_pattern`、`--cm_pattern` 覆盖入口。
- 不重新运行 ESPO，不重新生成 Stage 2 teacher samples。

### 8.7 恢复上下文摘要补充

当前 CSDI 整理已新增统一 runner，并最小参数化 datamaker/student 模块。后续重新进入时，先跑轻量验证：

```bash
python -m py_compile scripts/run_csdi_ddpm.py scripts/run_csdi_s1.py scripts/run_csdi_s2.py scripts/make_nfe_table.py scripts/print_csdi_commands.py
python scripts/run_csdi_ddpm.py --help
python scripts/run_csdi_s1.py --help
python scripts/run_csdi_s2.py --help
python scripts/make_nfe_table.py --backbone csdi
python scripts/print_csdi_commands.py --experiment main --dataset aqi
```

不要默认启动完整训练或长 GPU 测试；需要 smoke test 时优先使用 `--nsample 1` 和已确认存在的 checkpoint/sample。

### 8.8 本轮 CSDI/Score-CDM runner 落地状态

本轮按 `codex_prompt.md` 的最高优先级约束，实际新增了 `scripts/` 目录和统一 runner。没有修改原始模型、loss、采样公式、dataset 划分、旧 trainer 或旧默认 checkpoint；所有新能力都通过显式 CLI 参数启用。旧脚本仍可按原方式运行。

新增文件：

```text
scripts/_turbo_runner_common.py
scripts/run_csdi_ddpm.py
scripts/run_csdi_s1.py
scripts/run_csdi_s2.py
scripts/run_score_cdm_ddpm.py
scripts/run_score_cdm_s1.py
scripts/run_score_cdm_s2.py
scripts/make_nfe_table.py
scripts/print_csdi_commands.py
scripts/print_score_cdm_commands.py
```

默认值保持策略：

- Runner 默认读取旧代码中使用的 `config/base.yaml`、`config/traffic.yaml`、`config/traffic1.yaml`。
- 默认 target strategy、checkpoint、Stage 1 path、Stage 2 样本 pattern 记录在 `_turbo_runner_common.py`；显式传 `--config`、`--checkpoint`、`--teacher_ckpt`、`--init_ckpt`、`--path`、`--ddpm_pattern`、`--cm_pattern` 才覆盖。
- Stage 1 默认 `--noise_mode snr`，保持旧 SNR-NI 行为；`--noise_mode uniform` 仅通过 wrapper 临时改变 `CMimpute(..., phased_flag=False)` 调用，用于消融，不改原文件。
- Stage 2 默认不训练，只做 checkpoint test；只有显式传 `--fit` 才启动训练。训练仍只读取已有 `.pt` teacher samples，不生成新样本。
- `--batch_size`、`--num_workers`、`--num_steps`、`--beta_start`、`--beta_end`、`--lr`、`--max_steps`、`--alpha_kd`、`--alpha_gt`、`--huber_q`、`--ddpm_ratio` 等都作为 runner 覆盖入口。

当前可覆盖：

- CSDI：AQI/PeMS04/PeMS08 的 DDPM baseline、Stage 1 fixed/uniform path、SNR-NI vs uniform noise 消融、Stage 2 checkpoint test、显式 `--fit` 的 KD/GT/warm-up/Huber q/mix-up 消融。
- Score-CDM：`ScoreCDM-TurboDTI/` 下同构代码已接入 DDPM/S1/S2 wrapper，可打印命令并通过 `--help` 静态验证。正式复现实验仍需要先确认对应 checkpoint 和 sample 文件存在。
- NFE：`make_nfe_table.py` 可直接生成 PriSTI/CSDI/Score-CDM 的 NFE 表，不加载 torch。

常用命令：

```bash
python scripts/run_csdi_ddpm.py --dataset aqi --mode test --device cuda:0
python scripts/run_csdi_s1.py --dataset aqi --device cuda:0 --nsample 5
python scripts/run_csdi_s1.py --dataset aqi --noise_mode uniform
python scripts/run_csdi_s2.py --dataset aqi --checkpoint <student.ckpt> --device cuda:0
python scripts/run_csdi_s2.py --dataset aqi --fit --alpha_kd 1.0 --alpha_gt 0.05 --huber_q 0.9
python scripts/run_score_cdm_ddpm.py --dataset aqi --mode test --device cuda:0
python scripts/run_score_cdm_s1.py --dataset aqi --device cuda:0 --nsample 5
python scripts/run_score_cdm_s2.py --dataset aqi --checkpoint <student.ckpt> --device cuda:0
python scripts/make_nfe_table.py --backbone csdi
python scripts/make_nfe_table.py --backbone score_cdm
python scripts/print_csdi_commands.py --experiment main --dataset aqi
python scripts/print_score_cdm_commands.py --experiment main --dataset aqi
```

当前 blocker/注意事项：

- 没有运行完整训练或长 GPU 测试，符合本轮约束；runner 的真实实验结果需要后续 smoke test 确认。
- Score-CDM 子目录没有单独 `utils.py`，DDPM wrapper 会沿用外层仓库可见的 `utils.train/evaluate`；如果后续提供 Score-CDM 专属 evaluate，应在 wrapper 里显式切换。
- S2 的样本路径默认来自旧 datamodule 的 `sample_*_DDPM` 和 `sample_*_CM` 命名；如果实际样本目录不同，必须显式传 `--ddpm_pattern`、`--cm_pattern`。
- 旧 student module 中部分 dataset 的 `huber_q/quantile` 参数签名不一致；runner 对支持 `quantile` 的 AQI 传入 `--huber_q`，对不支持该参数的 PeMS module 保持旧行为，不强行改原文件。

本轮轻量验证：

```bash
python -m py_compile scripts/_turbo_runner_common.py scripts/run_csdi_ddpm.py scripts/run_csdi_s1.py scripts/run_csdi_s2.py scripts/run_score_cdm_ddpm.py scripts/run_score_cdm_s1.py scripts/run_score_cdm_s2.py scripts/make_nfe_table.py scripts/print_csdi_commands.py scripts/print_score_cdm_commands.py
python scripts/run_csdi_ddpm.py --help
python scripts/run_csdi_s1.py --help
python scripts/run_csdi_s2.py --help
python scripts/run_score_cdm_ddpm.py --help
python scripts/run_score_cdm_s1.py --help
python scripts/run_score_cdm_s2.py --help
python scripts/make_nfe_table.py --backbone score_cdm
python scripts/print_csdi_commands.py --experiment main --dataset aqi
python scripts/print_score_cdm_commands.py --experiment main --dataset aqi
```

其中 `run_score_cdm_* --help` 和 `print_score_cdm_commands.py` 在当前沙箱中触发过 `bwrap: loopback: Failed RTM_NEWADDR` 环境错误，已在批准的沙箱外无 GPU 重跑通过。


## 7. 恢复上下文摘要

如果重新打开 Codex 对话，先阅读本节即可快速恢复当前状态。

### 7.1 当前目标

整理 TurboDTI/PriSTI、CSDI 与 Score-CDM 相关仓库入口，支持论文实验复现。当前 PriSTI/CSDI/Score-CDM 都已有统一 runner；完整结果仍取决于 checkpoint、sample 和环境可用性。

明确不做：

- 不复现 ESPO 路径搜索过程。
- 不生成 Stage 2 teacher samples。
- 默认不改变原实验参数设定；只增加可选 CLI 覆盖入口。

### 7.2 已新增脚本

```text
scripts/run_pristi_ddpm.py        # PriSTI-DDPM baseline train/test runner
scripts/run_pristi_s1.py          # TurboDTI Stage 1 fixed-path runner
scripts/run_pristi_s2.py          # TurboDTI Stage 2 student train/test runner
scripts/make_nfe_table.py         # NFE table generator, no torch/GPU required
scripts/print_pristi_commands.py  # batch command printer, does not execute experiments
```

### 7.3 已做的最小模块参数化

为保持旧脚本兼容，以下参数都有默认值；不传参时尽量保持原行为：

```text
UfoPri_LightningModule_x0_skip_test.py   -> teacher_ckpt, noise_mode
UfoPri_LightningModule_Pems04.py         -> teacher_ckpt, noise_mode
UfoPri_LightningModule_Pems08.py         -> teacher_ckpt, noise_mode
AQI/P04/P08 student lightningmodule      -> teacher_ckpt, init_ckpt, huber_q；PeMS 还加 lr
```

`noise_mode` 说明：

- `snr`：默认，保持 SNR-NI 行为。
- `uniform`：低噪声阶段也继续 RETREAT 噪声注入，用于 Table 2a 的 `SNR-NI -> Uniform` 消融。

### 7.4 当前可覆盖的实验

可直接运行或生成命令的 PriSTI 实验：

- Table 1：PriSTI-DDPM / PriSTI-S1 / PriSTI-S2 主结果。
- Table 2a：PriSTI-S1、`SNR-NI -> Uniform`、fixed/uniform/random path 对照；DDIM/FastSTI/DPM-Solver++ 仍待单独整理。
- Table 2b：Stage 2 warm-up/KD/GT loss 消融。
- Figure A2：S1 path length、S1 sample number、S2 mix-up rate。
- Figure A4：Dynamic Huber `q` sweep。
- Table A10：NFE 表格生成。

### 7.5 关键默认设置

Stage 1 默认 path：

```text
AQI    [99, 85, 81, 41, 40, 25, 10]
PeMS04 [49, 42, 41, 10]
PeMS08 [49, 42, 41, 10]
```

默认 teacher checkpoint：

```text
AQI    save/aqi36/model.pth
PeMS04 save/PEMS04_point_20241108_205556/model.pth
PeMS08 save/PEMS08_point_20241108_205725/model.pth
```

Stage 2 默认样本 pattern：

```text
AQI DDPM     sample_easyKD/sample_{}.pt
AQI CM       sample_saved/sample_{}.pt
PeMS04 DDPM  sample_pems04_ddpm_pristi/0/sample_{}.pt
PeMS04 CM    sample_pems04_consistency_pristi/sample_{}.pt
PeMS08 DDPM  sample_pems08_ddpm_pristi/0/sample_{}.pt
PeMS08 CM    sample_pems08_consistency_pristi/sample_{}.pt
```

注意：旧脚本中 PeMS04/PeMS08 student 的 `huber_q` 默认是 `0.75`；论文 Table A4 中的目标值不完全一致。复现论文设定时显式传 `--huber_q`。

### 7.6 常用命令

DDPM baseline：

```bash
python scripts/run_pristi_ddpm.py --dataset aqi --device cuda:0 --nsample 100
```

Stage 1：

```bash
python scripts/run_pristi_s1.py --dataset aqi --device cuda:0 --nsample 10
python scripts/run_pristi_s1.py --dataset aqi --noise_mode uniform
python scripts/run_pristi_s1.py --dataset aqi --path 99,85,81,41,40,25,10
```

Stage 2 test/train：

```bash
python scripts/run_pristi_s2.py --dataset aqi --checkpoint <student.ckpt> --device cuda:0
python scripts/run_pristi_s2.py --dataset aqi --fit --alpha_kd 1.0 --alpha_gt 0.05 --huber_q 0.6
```

NFE：

```bash
python scripts/make_nfe_table.py --backbone pristi
```

打印批量命令：

```bash
python scripts/print_pristi_commands.py --experiment s2_ablation --dataset aqi
python scripts/print_pristi_commands.py --experiment huber_q --dataset pems08
python scripts/print_pristi_commands.py --experiment s1_ablation --dataset pems04
```

### 7.7 验证状态

已通过静态检查：

```bash
python -m py_compile scripts/run_pristi_ddpm.py scripts/run_pristi_s1.py scripts/run_pristi_s2.py scripts/make_nfe_table.py scripts/print_pristi_commands.py aqi_student_lightningmodule.py pems04_student_lightningmodule.py pems08_student_lightningmodule.py UfoPri_LightningModule_x0_skip_test.py UfoPri_LightningModule_Pems04.py UfoPri_LightningModule_Pems08.py
```

已检查 `--help` 和无 GPU 脚本输出。未执行完整训练/测试，避免占用 GPU 和生成额外结果。

### 7.8 下一步建议

优先级从高到低：

1. 激活环境后做 smoke test：`run_pristi_s1.py --dataset aqi --nsample 1`。
2. 跑 AQI 的 Table 1 三条主链路：DDPM/S1/S2。
3. 跑 AQI Table 2b 的 Stage 2 消融命令。
4. 跑 PeMS04/PeMS08 的 S1 和 S2 checkpoint test。
5. 继续整理 DDIM、DPM-Solver++、FastSTI 为独立 runner。
6. 若需要 Table A12，参数化 missing ratio 测试流程。
7. 若提供 CSDI/Score-CDM 代码，再接入同一 runner 风格。

