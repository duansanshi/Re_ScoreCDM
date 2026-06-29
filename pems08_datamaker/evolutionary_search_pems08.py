import random
from deap import base, creator, tools, algorithms
import numpy

###############################
from pems08_lightningmodule import PEMS08LightningModule
from pems08_datamodule import Pems08DataModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch.nn.functional as F
import torch

# =========================
# 基本配置
# =========================
device_num = 2
parser = argparse.ArgumentParser(description="Score-CDM Evolutionary Search for PEMS08")

parser.add_argument("--config", type=str, default="traffic1.yaml")
parser.add_argument("--device", default=f"cuda:{device_num}", help="Device for Attack")
parser.add_argument(
    "--targetstrategy",
    type=str,
    default="hybrid",
    choices=["hybrid", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=5)

# 新增：目标采样路径长度 T'（包含起点T和终点0）
parser.add_argument(
    "--target_path_length",
    type=int,
    default=5,
    help="Target sampling path length T' including start T and end 0"
)

# 新增：遗传算法参数
parser.add_argument("--population", type=int, default=50, help="Population size")
parser.add_argument("--ngen", type=int, default=10, help="Number of generations")
parser.add_argument("--cxpb", type=float, default=0.5, help="Crossover probability")
parser.add_argument("--mutpb", type=float, default=0.2, help="Mutation probability")

args = parser.parse_args()
print(args)

# =========================
# 读取配置
# =========================
path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = "pems-08"
config["seed"] = 42

# =========================
# 模型与数据
# =========================
ufopri = PEMS08LightningModule(
    config=config,
    device=args.device,
    target_dim=307,
    seq_len=24
)

ufopri.generator.load_state_dict(torch.load("./save/pems08_point_20251226_044202/model.pth")) 

dm = Pems08DataModule()

trainer = pl.Trainer(
    devices=[device_num],
)

# =========================
# 路径搜索问题参数
# =========================
T = 49


# 基因长度仍与原代码一致：
# individual 的索引范围 0~97，对应实际采样时刻 48~1
NUM_POINTS = 47
pivot_interval = 1


def allocate_stage_steps(T_prime):
    """
    根据描述自动分配三阶段中间步数：
      - 固定起点 T 和终点 0
      - 当 T' = 2 时，无中间节点：τ1=τ2=τ3=0
      - 实践中通常 τ1=1（T'=2 时 τ1=0）
      - τ3 通常取较小值，默认 1
      - 其余全部分给 τ2
    """
    if T_prime < 2:
        raise ValueError("target_path_length (T') must be >= 2")

    # T' = 2 时路径只有 [T, 0]
    if T_prime == 2:
        return 0, 0, 0

    # 中间节点总数
    inner_steps = T_prime - 2

    # 通常将 τ1 固定为 1
    tau1 = 1

    # τ3 设置为一个较小值，通常为 1
    tau3 = 1 if inner_steps >= 2 else 0

    # 剩余全部给内容阶段
    tau2 = inner_steps - tau1 - tau3

    # 防御性处理：极短路径时避免负数
    if tau2 < 0:
        tau2 = 0
        tau3 = max(inner_steps - tau1, 0)

    return tau1, tau2, tau3


TARGET_PATH_LENGTH = args.target_path_length
tau1, tau2, tau3 = allocate_stage_steps(TARGET_PATH_LENGTH)

print("=" * 60)
print(f"Target path length T' = {TARGET_PATH_LENGTH}")
print(f"Stage allocation: tau1={tau1}, tau2={tau2}, tau3={tau3}")
print(f"Total inner nodes = {tau1 + tau2 + tau3}")
print("=" * 60)

# =========================
# 三阶段候选点定义
# =========================
"""
说明：
你的原代码中候选点大致落在：
- 中间段：range(6, 21, 3)
- 末尾段：range(21, 48, 3)

为了贴合“三阶段策略”，这里拆成：

1. 粗略阶段（coarse stage）
   - 放置在靠近 SNR(t)=1e-2 边界的位置附近
   - 如果你后面有 SNR(t) 的精确映射，可以替换这里的手工区间
   - 当前用一个很小的邻域近似

2. 内容阶段（content stage）
   - 分配绝大多数中间步

3. 清理阶段（cleanup stage）
   - 靠近末端，数量较少，通常 τ3=1
"""

# 粗略阶段候选点：默认用靠近中前部的少量点近似“边界附近”
candidate_indices_coarse = [6]

# 内容阶段候选点：承载大多数步数
candidate_indices_content = list(range(7, 35, pivot_interval))

# 清理阶段候选点：末端收尾区
candidate_indices_cleanup = list(range(35, NUM_POINTS + 1, pivot_interval))

# 防御性检查
if tau1 > len(candidate_indices_coarse):
    raise ValueError(
        f"tau1={tau1} exceeds number of coarse candidates={len(candidate_indices_coarse)}"
    )

if tau2 > len(candidate_indices_content):
    raise ValueError(
        f"tau2={tau2} exceeds number of content candidates={len(candidate_indices_content)}"
    )

if tau3 > len(candidate_indices_cleanup):
    raise ValueError(
        f"tau3={tau3} exceeds number of cleanup candidates={len(candidate_indices_cleanup)}"
    )

# 全部合法候选点
ALL_VALID_CANDIDATES = (
    candidate_indices_coarse +
    candidate_indices_content +
    candidate_indices_cleanup
)

# =========================
# DEAP 类定义
# =========================
# 避免重复运行脚本时重复创建报错
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)


def gene_index_to_timestep(gene_idx):
    """
    个体基因索引 -> 实际采样时刻
    原代码映射为 48 - i
    """
    return 48 - gene_idx


def individual2list(individual):
    """
    将二进制个体转成采样路径节点列表
    固定包含起点 T=99 和终点 0
    输出按从大到小排序，形成 T -> ... -> 0 的路径
    """
    final_list = [T]

    for i in range(len(individual)):
        if individual[i] == 1:
            final_list.append(gene_index_to_timestep(i))

    # 去重并排序
    final_list = sorted(list(set(final_list)), reverse=True)
    return final_list


def validate_individual(individual):
    """
    检查个体是否合法：
    - 仅允许在三阶段候选点中取1
    - coarse/content/cleanup 分别满足 tau1/tau2/tau3
    """
    # 检查非法位置是否被置1
    for idx, val in enumerate(individual):
        if val == 1 and idx not in ALL_VALID_CANDIDATES:
            return False

    selected_coarse = [idx for idx in candidate_indices_coarse if individual[idx] == 1]
    selected_content = [idx for idx in candidate_indices_content if individual[idx] == 1]
    selected_cleanup = [idx for idx in candidate_indices_cleanup if individual[idx] == 1]

    if len(selected_coarse) != tau1:
        return False
    if len(selected_content) != tau2:
        return False
    if len(selected_cleanup) != tau3:
        return False

    return True


def create_individual():
    """
    创建个体：
    - coarse 阶段选 tau1 个
    - content 阶段选 tau2 个
    - cleanup 阶段选 tau3 个
    """
    individual = [0] * (NUM_POINTS + 1)

    chosen_coarse = random.sample(candidate_indices_coarse, tau1) if tau1 > 0 else []
    chosen_content = random.sample(candidate_indices_content, tau2) if tau2 > 0 else []
    chosen_cleanup = random.sample(candidate_indices_cleanup, tau3) if tau3 > 0 else []

    for idx in chosen_coarse:
        individual[idx] = 1
    for idx in chosen_content:
        individual[idx] = 1
    for idx in chosen_cleanup:
        individual[idx] = 1

    return creator.Individual(individual)


def fix_individual(individual):
    """
    修复个体合法性：
    1. 清除非法候选区之外的所有1
    2. 分别修复 coarse/content/cleanup 选中数量
    """
    # 先清除所有非法位置
    for idx in range(len(individual)):
        if idx not in ALL_VALID_CANDIDATES:
            individual[idx] = 0

    selected_coarse = [idx for idx in candidate_indices_coarse if individual[idx] == 1]
    selected_content = [idx for idx in candidate_indices_content if individual[idx] == 1]
    selected_cleanup = [idx for idx in candidate_indices_cleanup if individual[idx] == 1]

    # 修复 coarse
    while len(selected_coarse) > tau1:
        to_remove = random.choice(selected_coarse)
        individual[to_remove] = 0
        selected_coarse.remove(to_remove)

    while len(selected_coarse) < tau1:
        available = [idx for idx in candidate_indices_coarse if individual[idx] == 0]
        if not available:
            break
        to_add = random.choice(available)
        individual[to_add] = 1
        selected_coarse.append(to_add)

    # 修复 content
    while len(selected_content) > tau2:
        to_remove = random.choice(selected_content)
        individual[to_remove] = 0
        selected_content.remove(to_remove)

    while len(selected_content) < tau2:
        available = [idx for idx in candidate_indices_content if individual[idx] == 0]
        if not available:
            break
        to_add = random.choice(available)
        individual[to_add] = 1
        selected_content.append(to_add)

    # 修复 cleanup
    while len(selected_cleanup) > tau3:
        to_remove = random.choice(selected_cleanup)
        individual[to_remove] = 0
        selected_cleanup.remove(to_remove)

    while len(selected_cleanup) < tau3:
        available = [idx for idx in candidate_indices_cleanup if individual[idx] == 0]
        if not available:
            break
        to_add = random.choice(available)
        individual[to_add] = 1
        selected_cleanup.append(to_add)


def evaluate(individual):
    """
    评估函数：
    - 将路径写入模型
    - 在训练集 dataloader 上执行 test
    - 取模型记录的 MAE 作为适应度（越小越好）
    """
    seed_everything(35)

    # 确保个体合法
    fix_individual(individual)

    path_list = individual2list(individual)
    ufopri.list1 = path_list

    print(f"Evaluating path: {path_list}")

    trainer.test(model=ufopri, dataloaders=dm.val_dataloader())

    MAE = ufopri.MAE
    return (MAE,)


def crossover(ind1, ind2):
    """
    交叉后修复合法性
    """
    tools.cxUniform(ind1, ind2, 0.5)
    fix_individual(ind1)
    fix_individual(ind2)
    return ind1, ind2


def mutate(individual):
    """
    变异策略：
    - 随机选择一个阶段
    - 在该阶段内翻转一个位置
    - 然后修复到合法状态
    """
    valid_stages = []
    if len(candidate_indices_coarse) > 0 and tau1 >= 0:
        valid_stages.append("coarse")
    if len(candidate_indices_content) > 0 and tau2 >= 0:
        valid_stages.append("content")
    if len(candidate_indices_cleanup) > 0 and tau3 >= 0:
        valid_stages.append("cleanup")

    chosen_stage = random.choice(valid_stages)

    if chosen_stage == "coarse":
        idx = random.choice(candidate_indices_coarse)
    elif chosen_stage == "content":
        idx = random.choice(candidate_indices_content)
    else:
        idx = random.choice(candidate_indices_cleanup)

    individual[idx] = 1 - individual[idx]
    fix_individual(individual)

    return (individual,)


# =========================
# 工具箱设置
# =========================
toolbox = base.Toolbox()
toolbox.register("individual", create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", crossover)
toolbox.register("mutate", mutate)
toolbox.register("select", tools.selTournament, tournsize=3)


def main():
    # 初始化种群
    pop = toolbox.population(n=args.population)

    # 修复并检查初始种群
    for ind in pop:
        fix_individual(ind)
        assert validate_individual(ind), f"Invalid initial individual: {ind}"

    # 保存前5个最优个体
    hof = tools.HallOfFame(5)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", numpy.mean)
    stats.register("min", numpy.min)
    stats.register("max", numpy.max)

    # 初始化日志
    with open("logbook.txt", "w", encoding="utf-8") as log_file:
        log_file.write("Generation\tEvaluations\tAvg Fitness\tMin Fitness\tMax Fitness\n")

    # 执行遗传算法
    pop, log = algorithms.eaSimple(
        pop,
        toolbox,
        cxpb=args.cxpb,
        mutpb=args.mutpb,
        ngen=args.ngen,
        stats=stats,
        halloffame=hof,
        verbose=True
    )

    # 保存日志
    with open("logbook.txt", "a", encoding="utf-8") as log_file:
        for entry in log:
            log_file.write(
                f"{entry['gen']}\t{entry['nevals']}\t"
                f"{entry['avg']:.6f}\t{entry['min']:.6f}\t{entry['max']:.6f}\n"
            )

    return pop, log, hof


if __name__ == "__main__":
    pop, log, hof = main()

    print("\nBest individuals are:")
    with open("best_overall_5_individuals.txt", "w", encoding="utf-8") as f:
        f.write(f"Target path length T' = {TARGET_PATH_LENGTH}\n")
        f.write(f"tau1 = {tau1}, tau2 = {tau2}, tau3 = {tau3}\n")
        f.write("=" * 60 + "\n")

        for individual in hof:
            path_list = individual2list(individual)
            fitness = individual.fitness.values[0]

            print(f"  Individual path: {path_list} with fitness: {fitness:.6f}")
            f.write(f"Individual path: {path_list} with fitness: {fitness:.6f}\n")