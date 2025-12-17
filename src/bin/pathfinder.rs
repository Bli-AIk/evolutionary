//! # Level 2: 盲眼寻路者 (The Blind Pathfinder)
//!
//! 这是一个进阶的遗传算法示例。不同于“猴子打字”的模式匹配，本项目旨在通过进化算法
//! 训练出一个能够绕过障碍物、到达终点的“智能体”。
//!
//! ## 1. 环境设定 (The World)
//! * **地图尺寸**: 20 (宽) x 10 (高) 的网格世界。
//! * **起点 (S)**: (2, 5)。
//! * **终点 (T)**: (17, 5)。
//! * **障碍物 (Wall)**: 一道竖墙位于 x=10，阻挡 y=2 到 y=7 的区域。
//!     这意味着直线路径是被堵死的，智能体必须进化出“先绕行，后直行”的策略。
//!
//! ## 2. 基因型与表现型 (Genotype & Phenotype)
//! * **基因 (DNA)**: 一个固定长度的指令序列 `Vec<Direction>`。
//!     * 长度: 50 步 (即生命周期)。
//!     * 指令: 上 (Up), 下 (Down), 左 (Left), 右 (Right)。
//! * **表现型**: 智能体在地图上的最终轨迹。
//!     * 智能体是“盲”的，它看不到墙，只能机械地执行 DNA 中的指令。
//!
//! ## 3. 核心逻辑循环 (The Loop)
//! 每一代 (Generation) 包含以下步骤：
//! 1.  **模拟 (Simulation)**: 让所有个体跑完 50 步（或直到撞墙/到达）。
//! 2.  **评估 (Evaluation)**:
//!     * **基础分**: 距离终点越近，分数越高 (使用 $1/d^2$ 放大差异)。
//!     * **惩罚**: 撞墙或撞边界 -> 分数打 1 折。
//!     * **奖励**: 到达终点 -> 分数翻 10 倍。
//! 3.  **可视化 (Visualization)**: 清空屏幕，绘制地图，并**仅绘制**本代最强个体的路径。
//! 4.  **繁殖 (Selection & Reproduction)**: 优胜劣汰，生成下一代 DNA。

use owo_colors::OwoColorize;
use rand::Rng;
use rand::prelude::IndexedRandom;
use std::io::Write;
use std::time::Duration;
use std::{io, thread};

const WALL: [Position; 6] = [
    Position { x: 10, y: 2 },
    Position { x: 10, y: 3 },
    Position { x: 10, y: 4 },
    Position { x: 10, y: 5 },
    Position { x: 10, y: 6 },
    Position { x: 10, y: 7 },
];

const START: Position = Position { x: 2, y: 5 };
const TARGET: Position = Position { x: 17, y: 5 };

const STEP_LIMIT: usize = 50;

const POP_MAX: usize = 200;

const MUTATION_RATE: f64 = 0.01; // 变异率：每个字符有 1% 的概率发生变异
fn main() {
    let mut rng = rand::rng();
    // --- 步骤 1: 初始化种群 ---
    // 创建 N 个完全随机的个体

    let mut population: Vec<DNA> = (0..POP_MAX)
        .map(|_| {
            let mut genes = Vec::new();
            for _ in 0..50 {
                let dir = match rand::random::<u8>() % 4 {
                    0 => Direction::Up,
                    1 => Direction::Down,
                    2 => Direction::Left,
                    _ => Direction::Right,
                };
                genes.push(dir);
            }
            DNA {
                genes,
                fitness: 0.0,
            }
        })
        .collect();

    let mut generation = 0;

    loop {
        generation += 1;

        // --- 步骤 2: 选择 (计算适应度) ---
        // 评估种群中每个成员的表现
        for dna in &mut population {
            dna.calculate_fitness();
        }

        // 寻找当前代中最优秀的个体（仅用于展示和检查结束条件）
        let best_dna = population
            .iter()
            .max_by(|a, b| a.fitness.partial_cmp(&b.fitness).unwrap())
            .unwrap()
            .clone();

        println!(
            "第 {:<3} 代 | 最佳适应度: {:.2}",
            generation, best_dna.fitness
        );

        // 暂时不考虑程序结束的情况

        // --- 步骤 2 (继续): 建立交配池 ---
        let mut mating_pool: Vec<&DNA> = Vec::new();

        for dna in &population {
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
        let (best_dna_positions, _) = get_steps(&best_dna.genes);

        world_render(best_dna_positions);
        population = next_generation;
    }
}

fn clear_screen() {
    print!("\x1B[2J\x1B[1;1H");
    io::stdout().flush().unwrap();
}

fn world_render(positions: Vec<Position>) {
    // 清屏
    clear_screen();
    // 绘制地图

    for y in 0..10 {
        'render: for x in 0..20 {
            for wall in WALL {
                if wall.x == x && wall.y == y {
                    print!("{}", 'W'.black());
                    continue 'render;
                }
            }

            for position in &positions {
                if position.x == x && position.y == y {
                    print!("{}", '*'.blue());
                    continue 'render;
                }
            }

            if START.x == x && START.y == y {
                print!("{}", 'S'.green());
                continue;
            }

            if TARGET.x == x && TARGET.y == y {
                print!("{}", 'T'.red());
                continue;
            }

            print!("{}", '#')
        }
        println!()
    }

    io::stdout().flush().unwrap();
    thread::sleep(Duration::from_millis(100));
}
#[derive(Clone, Debug)]
enum Direction {
    Up,
    Down,
    Left,
    Right,
}
#[derive(Clone, Debug)]
struct DNA {
    genes: Vec<Direction>,
    fitness: f64,
}

impl DNA {
    fn calculate_fitness(&mut self) {
        // 模拟步进并获取撞墙次数
        let (positions, hits) = get_steps(&self.genes);
        let last_pos = positions.last().unwrap_or(&START);
        let reached = last_pos.x == TARGET.x && last_pos.y == TARGET.y;

        if reached {
            // Tier 2: 已到达终点 (Reached)
            // 目标：步数越少分越高。
            // 最差情况：用了 50 步到达。分数 = 2.0 + (50 - 50) = 2.0
            // 最好情况：用了 15 步到达。分数 = 2.0 + (50 - 15) = 37.0
            // 关键点：2.0 必须大于 Tier 1 的最大可能分数 (1.0)
            let steps = positions.len() - 1;
            self.fitness = 2.0 + (STEP_LIMIT as f64 - steps as f64);
        } else {
            // Tier 1: 未到达 (Not Reached)
            // 目标：距离越近分越高。
            let dist = get_distance(last_pos, &TARGET);
            // 距离至少为 1 (因为没到达)，所以 1/(d^2) 最大为 1.0
            let mut score = 1.0 / (dist * dist);

            // 惩罚：撞墙或撞边界 -> 分数打 1 折
            if hits > 0 {
                score *= 0.1;
            }
            self.fitness = score;
        }
    }

    fn crossover(&self, partner: &DNA) -> DNA {
        let mut rng = rand::rng();
        let len = self.genes.len();
        let mut child_genes = Vec::with_capacity(len);

        // 随机选择一个交叉点
        let crossover_point = rng.random_range(0..len);

        for i in 0..len {
            if i < crossover_point {
                child_genes.push(self.genes[i].clone());
            } else {
                child_genes.push(partner.genes[i].clone());
            }
        }

        DNA {
            genes: child_genes,
            fitness: 0.0,
        }
    }

    fn mutate(&mut self, mutation_rate: f64) {
        let mut rng = rand::rng();

        for gene in &mut self.genes {
            if rng.random_bool(mutation_rate) {
                // 随机变异为另一个方向
                *gene = match rand::random::<u8>() % 4 {
                    0 => Direction::Up,
                    1 => Direction::Down,
                    2 => Direction::Left,
                    _ => Direction::Right,
                };
            }
        }
    }
}

struct Position {
    x: usize,
    y: usize,
}

fn get_steps(dirs: &Vec<Direction>) -> (Vec<Position>, usize) {
    let mut pos = Position {
        x: START.x,
        y: START.y,
    };
    let mut path = vec![Position { x: pos.x, y: pos.y }];
    let mut hit_wall_count = 0;

    for dir in dirs {
        match dir {
            Direction::Up => {
                if pos.y > 0 {
                    pos.y -= 1;
                } else {
                    hit_wall_count += 1;
                }
            }
            Direction::Down => {
                if pos.y < 9 {
                    pos.y += 1;
                } else {
                    hit_wall_count += 1;
                }
            }
            Direction::Left => {
                if pos.x > 0 {
                    pos.x -= 1;
                } else {
                    hit_wall_count += 1;
                }
            }
            Direction::Right => {
                if pos.x < 19 {
                    pos.x += 1;
                } else {
                    hit_wall_count += 1;
                }
            }
        }

        // 检查是否撞墙
        for wall in WALL {
            if wall.x == pos.x && wall.y == pos.y {
                hit_wall_count += 1;
                // 撞墙后位置不变
                match dir {
                    Direction::Up => pos.y += 1,
                    Direction::Down => pos.y -= 1,
                    Direction::Left => pos.x += 1,
                    Direction::Right => pos.x -= 1,
                }
                break;
            }
        }

        path.push(Position { x: pos.x, y: pos.y });

        // 到达终点立即停止
        if pos.x == TARGET.x && pos.y == TARGET.y {
            break;
        }
    }

    (path, hit_wall_count)
}

fn get_distance(a: &Position, b: &Position) -> f64 {
    let dx = a.x as f64 - b.x as f64;
    let dy = a.y as f64 - b.y as f64;
    (dx * dx + dy * dy).sqrt()
}
