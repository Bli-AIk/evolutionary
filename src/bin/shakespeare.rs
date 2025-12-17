//! # 遗传算法示例：莎士比亚猴子 (Infinite Monkey / Shakespeare)
//!
//! 本程序基于《代码本色》(The Nature of Code) 中的经典示例，演示了如何使用遗传算法让计算机（即“猴子”)
//! 通过进化过程，“打”出莎士比亚的名句："to be or not to be"。
//!
//! ## 核心算法步骤
//!
//! 本算法的实现完全遵循您整理的笔记逻辑：
//!
//! ### 1. 初始化 (Initialization)
//! *   **建立种群 (Create a Population)**：我们在 `main` 函数开始时创建一个包含 `POP_MAX` 个元素的种群。
//! *   **随机生成 DNA**：每个个体（`DNA` 结构体）初始化时，其基因（`genes`）都是随机生成的字符，最初只是一堆乱码。
//!
//! ### 2. 选择 (Selection)
//! *   **计算适应度 (Calculate Fitness)**：
//!     对种群中每个短语进行评分。评分标准是它与目标短语（"to be or not to be"）的字符匹配程度。
//!     匹配越多，适应度越高（0.0 到 1.0）。
//! *   **建立交配池 (Build a Mating Pool)**：
//!     根据适应度分数构建一个“交配池”。适应度越高的个体，在池中出现的次数越多（概率越高）。
//!     例如，适应度 0.1 的个体可能放入 10 次，而适应度 0.01 的只放入 1 次。这直观地体现了“优胜劣汰”。
//!
//! ### 3. 繁殖 (Reproduction)
//! *   **双亲选择**：从交配池中随机选取两个“父母”。
//! *   **交叉 (Crossover)**：将父母的基因结合（例如取父本的前半段和母本的后半段）生成一个“孩子”。
//!     这使得优秀的基因片段得以保留并组合。
//! *   **变异 (Mutation)**：根据极小的概率（突变率），随机改变孩子基因中的某个字符。
//!     这引入了新的遗传物质，防止算法陷入局部最优，并保持种群的多样性。
//! *   **迭代**：用新生成的子代完全替换旧的种群，然后回到第二步，循环往复。

use rand::Rng;
use rand::seq::IndexedRandom; // 用于从交配池中随机选择

// --- 配置参数 ---
const TARGET_PHRASE: &str = "to be or not to be"; // 目标短语
const MUTATION_RATE: f64 = 0.01; // 变异率：每个字符有 1% 的概率发生变异
const POP_MAX: usize = 200; // 种群大小：即 “猴子” 的数量

/// DNA 结构体代表种群中的一个成员（一个潜在的短语）。
/// 它包含“基因”（字符向量）和“适应度”（分数）。
#[derive(Clone, Debug)]
struct DNA {
    genes: Vec<char>, // 基因序列
    fitness: f64,     // 适应度分数 (0.0 - 1.0)
}

impl DNA {
    /// 构造函数：创建一个指定长度的随机 DNA。
    /// 对应步骤：【初始化】->【随机生成 DNA】
    fn new(len: usize) -> Self {
        let mut rng = rand::rng();
        // 生成随机的 ASCII 字符 (32-128 范围包含常用符号和字母)
        let genes: Vec<char> = (0..len)
            .map(|_| rng.random_range(32..128) as u8 as char)
            .collect();

        DNA {
            genes,
            fitness: 0.0,
        }
    }

    /// 辅助函数：将基因向量转换回字符串以便显示
    fn get_phrase(&self) -> String {
        self.genes.iter().collect()
    }

    /// 计算该 DNA 的适应度。
    /// 对应步骤：【选择】->【计算适应度】
    ///
    /// 概念解释：引导性随机 (Guided Randomness)
    /// 纯随机是扔骰子直到扔出 6。而遗传算法（引导性随机）是扔 100 个骰子，
    /// 保留那些是 6 或者接近 6 的，然后重扔剩下的。
    /// 适应度就是那个“通过标准”，它告诉算法哪些随机结果比其他的更好。
    fn calculate_fitness(&mut self) {
        let target_chars: Vec<char> = TARGET_PHRASE.chars().collect();
        let mut score = 0;

        // 逐个字符比对
        for (i, &gene) in self.genes.iter().enumerate() {
            if i < target_chars.len() && gene == target_chars[i] {
                score += 1;
            }
        }

        // 归一化分数 (0.0 到 1.0)
        // 匹配 50% 的字符 = 0.5 适应度
        self.fitness = (score as f64) / (target_chars.len() as f64);

        // 技巧：可以使用指数适应度 (score^2) 来进一步拉大“优秀”与“平庸”的差距，加速收敛。
        // self.fitness = self.fitness.powi(2);
    }

    /// 交叉：混合两个父母的基因产生子代。
    /// 对应步骤：【繁殖】->【交叉】
    ///
    /// 概念解释：遗传 (Heredity)
    /// 如果父本A有正确的前半句 ("to be or ")，父本B有正确的后半句 ("not to be")，
    /// 交叉操作允许我们将这些优秀的特征组合成一个完美的后代。
    /// 相比纯随机每次生成全新字符串，交叉保留了前几代努力进化的成果。
    fn crossover(&self, partner: &DNA) -> DNA {
        let mut child_genes = Vec::with_capacity(self.genes.len());
        let mut rng = rand::rng();

        // 随机选择一个分割点
        let midpoint = rng.random_range(0..self.genes.len());

        for i in 0..self.genes.len() {
            if i > midpoint {
                // 分割点之前，取自己的基因
                child_genes.push(self.genes[i]);
            } else {
                // 分割点之后，取伴侣的基因
                child_genes.push(partner.genes[i]);
            }
        }

        DNA {
            genes: child_genes,
            fitness: 0.0, // 新生儿的适应度需稍后重新计算
        }
    }

    /// 变异：基于变异率随机修改基因。
    /// 对应步骤：【繁殖】->【变异】
    ///
    /// 概念解释：多样性 (Diversity)
    /// 如果种群陷入局部最优（例如大家都变成了 "to be or not to bX"），
    /// 单靠交叉永远也生不出 'e'。
    /// 变异重新引入了微量的“纯随机”，用于探索父母基因中不存在的新可能性。
    fn mutate(&mut self, mutation_rate: f64) {
        let mut rng = rand::rng();
        for gene in self.genes.iter_mut() {
            if rng.random_bool(mutation_rate) {
                *gene = rng.random_range(32..128) as u8 as char;
            }
        }
    }
}

fn main() {
    let mut rng = rand::rng();

    // --- 步骤 1: 初始化种群 ---
    // 创建 N 个完全随机的个体
    let mut population: Vec<DNA> = (0..POP_MAX)
        .map(|_| DNA::new(TARGET_PHRASE.len()))
        .collect();

    let mut generation = 0; // 代数计数器

    loop {
        generation += 1;

        // --- 步骤 2: 选择 (计算适应度) ---
        // 评估种群中每个成员的表现
        for dna in &mut population {
            dna.calculate_fitness();
        }

        // 寻找当前代中最优秀的个体（仅用于展示和检查结束条件）
        // 注意：这步不是算法核心逻辑必须的，但方便观察进化过程
        let best_dna = population
            .iter()
            .max_by(|a, b| a.fitness.partial_cmp(&b.fitness).unwrap())
            .unwrap()
            .clone();

        println!(
            "第 {:<3} 代 | 最佳适应度: {:.2} | 当前短语: {}",
            generation,
            best_dna.fitness,
            best_dna.get_phrase()
        );

        // 如果找到了目标短语，程序结束
        if best_dna.get_phrase() == TARGET_PHRASE {
            println!("\n在第 {} 代达成目标！进化完成。", generation);
            break;
        }

        // --- 步骤 2 (继续): 建立交配池 ---
        // 根据适应度构建交配池，适应度越高，在池子里的份数越多。
        // 这是“轮盘赌选择法”的一种直观实现。
        let mut mating_pool: Vec<&DNA> = Vec::new();

        for dna in &population {
            // 将适应度 0.0-1.0 映射为 0-100 的整数份数
            let n = (dna.fitness * 100.0).floor() as usize;
            for _ in 0..n {
                mating_pool.push(dna);
            }
        }

        // 安全检查：如果交配池为空（比如所有个体适应度都是0），
        // 为了防止程序崩溃，我们暂时允许所有个体都有同等机会繁殖，或者依靠变异打破僵局。
        if mating_pool.is_empty() {
            mating_pool = population.iter().collect();
        }

        // --- 步骤 3: 繁殖 (生成下一代) ---
        let mut next_generation: Vec<DNA> = Vec::with_capacity(POP_MAX);

        for _ in 0..POP_MAX {
            // A. 双亲选择：从交配池中随机选两个父母
            // 由于优秀个体在池中份数多，被选中的概率就大
            let parent_a = mating_pool.choose(&mut rng).unwrap();
            let parent_b = mating_pool.choose(&mut rng).unwrap();

            // B. 交叉：生孩子
            let mut child = parent_a.crossover(parent_b);

            // C. 变异：小概率基因突变
            child.mutate(MUTATION_RATE);

            // 加入新一代种群
            next_generation.push(child);
        }

        // --- 迭代：新老交替 ---
        population = next_generation;
    }
}
