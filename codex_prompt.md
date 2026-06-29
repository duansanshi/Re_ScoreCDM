
 请先阅读当前仓库的 codex.md，尤其是第 7 节“恢复上下文摘要”，理解我们已经为 TurboDTI/PriSTI 做过的复现实验脚本整理方式。

  现在我要在 CSDI 和 Score-CDM 的代码库中做同样的事情：整理代码、保留原有默认实验参数、只增加可选 CLI 参数入口，并为论文中的 TurboDTI 复现实验提供统一 runner。

  最高优先级约束：
  1. 尽量不要修改原有文件的核心逻辑。
  2. 优先新增脚本、包装脚本、配置文件，而不是重写原始训练/测试代码。
  3. 如果必须修改原有文件，只允许做最小兼容性参数化，例如新增可选参数；默认值必须保持原行为完全一致。
  4. 不要改模型结构、loss 公式、采样公式、数据划分、默认 checkpoint、默认 path、默认 seed、默认 batch size、默认训练步数等实验条件。
  5. 不要删除旧脚本，不要重命名旧文件，不要清理看似无关的历史实验代码。
  6. 所有新功能都应通过显式 CLI 参数启用；不传参数时应尽量等价于原脚本行为。
  7. 修改前先说明你要改哪些文件、为什么必须改；能通过新增 runner 解决的，不要动原文件。

  实验范围约束：
  1. 不复现 ESPO 路径搜索过程，只使用论文或现有脚本中已有的固定 sampling path。
  2. 不重新生成 Stage 2 teacher samples，只读取已有 `.pt` 样本。
  3. 先覆盖当前仓库能直接支持的实验；缺 checkpoint、缺 sample、缺 backbone 入口时要明确标注为 blocker，不要伪造命令。
  4. 不要直接启动完整训练或长时间 GPU 测试，除非我明确要求。

  需要完成：
  1. 阅读 CSDI/Score-CDM 仓库结构，找出 DDPM baseline、Stage 1、Stage 2、dataset、checkpoint、sample 相关入口。
  2. 参考 PriSTI 的整理方式，优先新增统一 runner：
     - `scripts/run_<backbone>_ddpm.py`
     - `scripts/run_<backbone>_s1.py`
     - `scripts/run_<backbone>_s2.py`
     - `scripts/make_nfe_table.py` 或扩展已有 NFE 脚本
     - `scripts/print_<backbone>_commands.py`
  3. 重要超参数必须可以通过 CLI 指定，例如：
     - `--device`
     - `--seed`
     - `--config`
     - `--checkpoint`
     - `--teacher_ckpt`
     - `--init_ckpt`
     - `--output_dir`
     - `--batch_size`
     - `--num_workers`
     - `--num_steps`
     - `--beta_start`
     - `--beta_end`
     - `--path`
     - `--uniform_path_length`
     - `--nsample`
     - `--noise_mode snr|uniform`
     - `--alpha_kd`
     - `--alpha_gt`
     - `--huber_q`
     - `--lr`
     - `--max_steps`
     - `--data_type ddpm|ddim|hybrid`
     - `--ddpm_ratio`
     - `--ddpm_pattern`
     - `--cm_pattern`
  4. Stage 1：
     - 固定 path 评估必须支持。
     - SNR-NI 默认行为必须保持。
     - Uniform noise 消融只能通过 `--noise_mode uniform` 显式启用。
  5. Stage 2：
     - 默认读取已有 teacher samples。
     - warm-up、KD/GT 权重、Huber q、sample mix ratio 都通过 CLI 控制。
     - 不生成新的 teacher samples。
  6. 更新 `codex.md`：
     - CSDI/Score-CDM 的复现计划
     - 已新增脚本
     - 默认值保持策略
     - 哪些原文件被最小参数化以及原因
     - 当前可覆盖实验
     - 缺失资源/blocker
     - 恢复上下文摘要
  7. 做轻量验证：
     - `python -m py_compile ...`
     - runner 的 `--help`
     - NFE/command 生成脚本的无 GPU输出
     不要跑完整训练/长测试。

  最终请汇报：
  1. 新增了哪些文件。
  2. 是否修改了原文件；如果修改了，逐项说明为什么必须改、默认行为是否保持不变。
  3. CSDI/Score-CDM 目前分别能复现哪些实验。
  4. 哪些实验还缺 checkpoint、sample 或代码入口。
  5. 下一步建议先跑哪些 smoke test。

---

## 当前实现进度补充

本轮已按上述要求完成 CSDI 侧的第一版整理，后续继续工作时不要重复从零实现。

### 已新增脚本

```text
scripts/run_csdi_ddpm.py       # CSDI DDPM baseline train/test runner
scripts/run_csdi_s1.py         # CSDI TurboDTI Stage 1 fixed-path runner
scripts/run_csdi_s2.py         # CSDI TurboDTI Stage 2 student train/test runner
scripts/make_nfe_table.py      # PriSTI/CSDI/Score-CDM NFE 表生成，无 GPU
scripts/print_csdi_commands.py # CSDI 批量命令打印，无 GPU
```

### 已做最小参数化

为让新增 runner 能控制实验，只对 datamaker/student 模块加入可选参数；不传参数时保持原硬编码默认值：

```text
AQI_datamaker/aqi_lightningmodule.py       -> teacher_ckpt, noise_mode
PeMS04_datamaker/pems04_lightningmodule.py -> teacher_ckpt, noise_mode
PeMS08_datamaker/pems08_lightningmodule.py -> teacher_ckpt, noise_mode
AQI_student/aqi_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
PeMS04_student/pems04_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
PeMS08_student/pems08_student_lightningmodule.py -> teacher_ckpt, init_ckpt, huber_q
AQI/PeMS04/PeMS08 student datamodule       -> ddpm_pattern, cm_pattern
```

`noise_mode=snr` 是默认行为；`noise_mode=uniform` 只能通过 CLI 显式启用。

### 当前覆盖范围

CSDI 当前可以通过 runner 覆盖：

1. DDPM baseline：AQI、PeMS04、PeMS08 的 train/test 入口。
2. Stage 1：固定 path、uniform path length、`noise_mode snr|uniform`。
3. Stage 2：student checkpoint test；显式 `--fit` 后可训练 KD/GT/warm-up/Huber q/sample mix 消融。
4. NFE/命令生成：不需要 GPU。

Score-CDM 当前只支持 NFE 表生成；仓库中仍缺独立 Score-CDM backbone、checkpoint、Stage 1/Stage 2 runner 所需代码入口，不能伪造可运行命令。

### 后续轻量验证要求

继续工作时优先运行以下无长任务验证，不要直接启动完整训练或长 GPU 测试：

```bash
python -m py_compile scripts/run_csdi_ddpm.py scripts/run_csdi_s1.py scripts/run_csdi_s2.py scripts/make_nfe_table.py scripts/print_csdi_commands.py AQI_datamaker/aqi_lightningmodule.py PeMS04_datamaker/pems04_lightningmodule.py PeMS08_datamaker/pems08_lightningmodule.py AQI_student/aqi_student_lightningmodule.py PeMS04_student/pems04_student_lightningmodule.py PeMS08_student/pems08_student_lightningmodule.py AQI_student/aqi_student_datamodule.py PeMS04_student/pems04_student_datamodule.py PeMS08_student/pems08_student_datamodule.py
python scripts/run_csdi_ddpm.py --help
python scripts/run_csdi_s1.py --help
python scripts/run_csdi_s2.py --help
python scripts/make_nfe_table.py --backbone csdi
python scripts/make_nfe_table.py --backbone score_cdm
python scripts/print_csdi_commands.py --experiment main --dataset aqi
```
