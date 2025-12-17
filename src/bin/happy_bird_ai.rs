use owo_colors::OwoColorize;
use rand::Rng;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

// --- 游戏配置常量 ---
const SCREEN_WIDTH: usize = 60;
const SCREEN_HEIGHT: usize = 20;
const GRAVITY: f32 = 0.5; // 增加重力使下落更快，考验AI
const JUMP_STRENGTH: f32 = -1.5; // 增加跳跃力度
const PIPE_SPEED: f32 = 1.0; // 加快速度
const PIPE_SPAWN_INTERVAL: f32 = 20.0;
const PIPE_GAP_SIZE: usize = 6;
const FRAME_DURATION: u64 = 30; // 30ms ~ 33 FPS
const POPULATION_SIZE: usize = 200; // 种群数量
const MUTATION_RATE: f64 = 0.1; // 变异率
const PIPE_WIDTH: usize = 1;

// --- ANSI 转义序列 ---
const CLEAR_SCREEN: &str = "\x1b[2J";
const MOVE_CURSOR_HOME: &str = "\x1b[H";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h"; // 虽然这里没用到，但保留好习惯
const RESET_COLOR: &str = "\x1b[0m"; // 同上

// --- 神经网络模块 (Neural Network) ---

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Debug)]
pub struct NeuralNetwork {
    input_nodes: usize,
    hidden_nodes: usize,
    output_nodes: usize,
    weights_ih: Vec<f32>,
    weights_ho: Vec<f32>,
    bias_h: Vec<f32>,
    bias_o: Vec<f32>,
}

impl NeuralNetwork {
    pub fn new(input_nodes: usize, hidden_nodes: usize, output_nodes: usize) -> Self {
        let mut rng = rand::rng();
        let mut random_vec =
            |size: usize| -> Vec<f32> { (0..size).map(|_| rng.random_range(-1.0..1.0)).collect() };

        NeuralNetwork {
            input_nodes,
            hidden_nodes,
            output_nodes,
            weights_ih: random_vec(input_nodes * hidden_nodes),
            weights_ho: random_vec(hidden_nodes * output_nodes),
            bias_h: random_vec(hidden_nodes),
            bias_o: random_vec(output_nodes),
        }
    }

    pub fn feed_forward(&self, input_array: &[f32]) -> Vec<f32> {
        // Hidden Layer
        let mut hidden_outputs = vec![0.0; self.hidden_nodes];
        for i in 0..self.hidden_nodes {
            let mut sum = self.bias_h[i];
            for j in 0..self.input_nodes {
                sum += input_array[j] * self.weights_ih[j * self.hidden_nodes + i];
            }
            hidden_outputs[i] = sigmoid(sum);
        }

        // Output Layer
        let mut final_outputs = vec![0.0; self.output_nodes];
        for i in 0..self.output_nodes {
            let mut sum = self.bias_o[i];
            for j in 0..self.hidden_nodes {
                sum += hidden_outputs[j] * self.weights_ho[j * self.output_nodes + i];
            }
            final_outputs[i] = sigmoid(sum);
        }

        final_outputs
    }

    // 交叉 (Crossover)
    pub fn crossover(&self, partner: &NeuralNetwork) -> NeuralNetwork {
        let mut child = self.clone();
        let mut rng = rand::rng();

        // 随机选择继承父本或母本的基因 (Uniform Crossover)
        let mut crossover_vec = |target: &mut Vec<f32>, source: &Vec<f32>| {
            for (t, s) in target.iter_mut().zip(source.iter()) {
                if rng.random_bool(0.5) {
                    *t = *s;
                }
            }
        };

        crossover_vec(&mut child.weights_ih, &partner.weights_ih);
        crossover_vec(&mut child.weights_ho, &partner.weights_ho);
        crossover_vec(&mut child.bias_h, &partner.bias_h);
        crossover_vec(&mut child.bias_o, &partner.bias_o);

        child
    }

    // 变异 (Mutation)
    pub fn mutate(&mut self, rate: f64) {
        let mut rng = rand::rng();
        let mut mutate_vec = |vec: &mut Vec<f32>| {
            for val in vec.iter_mut() {
                if rng.random_bool(rate) {
                    // 加上一个小的高斯扰动，或者完全重置
                    *val += rng.random_range(-0.5..0.5);
                    // 限制权重范围防止溢出
                    *val = val.clamp(-5.0, 5.0);
                }
            }
        };

        mutate_vec(&mut self.weights_ih);
        mutate_vec(&mut self.weights_ho);
        mutate_vec(&mut self.bias_h);
        mutate_vec(&mut self.bias_o);
    }
}

// --- 游戏实体 ---

#[derive(Clone)]
struct Bird {
    y: f32,
    velocity: f32,
    brain: NeuralNetwork,
    alive: bool,
    fitness: f32, // 存活时间/距离
    score: u32,   // 通过的管子数
}

impl Bird {
    fn new(brain: Option<NeuralNetwork>) -> Self {
        Bird {
            y: SCREEN_HEIGHT as f32 / 2.0,
            velocity: 0.0,
            // 输入: 5 (Y, Vel, TopPipeY, BotPipeY, DistX)
            // 隐藏: 6 (任意)
            // 输出: 2 (Flap, Don't Flap)
            brain: brain.unwrap_or_else(|| NeuralNetwork::new(5, 6, 2)),
            alive: true,
            fitness: 0.0,
            score: 0,
        }
    }

    fn update(&mut self, target_pipe: Option<(f32, usize)>) {
        if !self.alive {
            return;
        }

        // 1. 物理更新
        self.velocity += GRAVITY;
        self.y += self.velocity;
        self.fitness += 1.0; // 每存活一帧加分

        // 2. AI 决策
        let inputs = if let Some((pipe_x, pipe_gap_y)) = target_pipe {
            // 归一化输入
            vec![
                self.y / SCREEN_HEIGHT as f32,
                (self.velocity + 10.0) / 20.0, // 假设速度范围 -10 到 10
                (pipe_gap_y as f32 - PIPE_GAP_SIZE as f32 / 2.0) / SCREEN_HEIGHT as f32, // Top Pipe Opening
                (pipe_gap_y as f32 + PIPE_GAP_SIZE as f32 / 2.0) / SCREEN_HEIGHT as f32, // Bottom Pipe Opening
                (pipe_x - (SCREEN_WIDTH / 4) as f32) / SCREEN_WIDTH as f32,              // Dist X
            ]
        } else {
            // 没有水管时，输入默认值 (比如距离设为最大)
            vec![
                self.y / SCREEN_HEIGHT as f32,
                (self.velocity + 10.0) / 20.0,
                0.5, // 默认中间
                0.5,
                1.0, // 很远
            ]
        };

        let outputs = self.brain.feed_forward(&inputs);
        // Output 0: Flap, Output 1: Don't Flap
        if outputs[0] > outputs[1] {
            self.velocity = JUMP_STRENGTH;
        }
    }
}

struct Pipe {
    x: f32,
    gap_y: usize,
    passed: bool,
}

// --- 游戏主流程 ---

fn main() {
    // 初始化终端
    print!("{}", HIDE_CURSOR);
    print!("{}", CLEAR_SCREEN);
    io::stdout().flush().unwrap();

    let mut generation = 1;
    let mut high_score = 0;

    // 初始化种群
    let mut birds: Vec<Bird> = (0..POPULATION_SIZE).map(|_| Bird::new(None)).collect();

    loop {
        // 重置游戏环境
        let mut pipes = VecDeque::new();
        let mut _frame_count = 0;
        let mut last_pipe_spawn_x = SCREEN_WIDTH as f32;
        let mut alive_count = POPULATION_SIZE;
        let mut current_score = 0;

        // 生成第一个水管
        pipes.push_back(Pipe {
            x: SCREEN_WIDTH as f32,
            gap_y: SCREEN_HEIGHT / 2,
            passed: false,
        });

        // --- 游戏循环 (一代) ---
        while alive_count > 0 {
            _frame_count += 1;

            // 1. 水管逻辑
            for pipe in &mut pipes {
                pipe.x -= PIPE_SPEED;
            }

            // 移除超出屏幕的水管
            if let Some(pipe) = pipes.front() {
                if pipe.x < -1.0 {
                    pipes.pop_front();
                }
            }

            // 生成新水管
            let right_most_x = pipes.back().map(|p| p.x).unwrap_or(last_pipe_spawn_x);
            if SCREEN_WIDTH as f32 - right_most_x >= PIPE_SPAWN_INTERVAL {
                let mut rng = rand::rng();
                let min_gap_y = 2 + PIPE_GAP_SIZE / 2;
                let max_gap_y = SCREEN_HEIGHT - 2 - PIPE_GAP_SIZE / 2;
                let gap_y = rng.random_range(min_gap_y..=max_gap_y);

                pipes.push_back(Pipe {
                    x: SCREEN_WIDTH as f32,
                    gap_y,
                    passed: false,
                });
                last_pipe_spawn_x = SCREEN_WIDTH as f32;
            }

            // 更新分数 (以通过最近水管为准)
            let bird_x = (SCREEN_WIDTH / 4) as f32;
            if let Some(pipe) = pipes.iter_mut().find(|p| p.x < bird_x && !p.passed) {
                pipe.passed = true;
                current_score += 1;
                if current_score > high_score {
                    high_score = current_score;
                }
            }

            // 寻找最近的水管 (用于 AI 输入) - 只读查找，提取数据
            // 找鸟前方最近的一个
            let target_pipe_data = pipes
                .iter()
                .find(|p| p.x + (PIPE_WIDTH as f32) > bird_x - 5.0) // 这里的筛选条件稍微宽松些，确保一直有目标
                .map(|p| (p.x, p.gap_y));

            // 如果没找到前方的，可能都在身后了（但实际上总会有新的生成），或者刚开始
            // fallback: find the first pipe
            let final_target = target_pipe_data.or_else(|| pipes.front().map(|p| (p.x, p.gap_y)));

            // 2. 鸟的逻辑 (并行/批量处理)
            alive_count = 0;
            for bird in &mut birds {
                if !bird.alive {
                    continue;
                }

                bird.update(final_target);

                // 碰撞检测
                let hit_ceiling = bird.y < 0.0;
                let hit_floor = bird.y >= SCREEN_HEIGHT as f32;
                let mut hit_pipe = false;

                // 全局检测更安全
                for pipe in &pipes {
                    // 简单的 AABB
                    if pipe.x <= bird_x + 0.5 && pipe.x >= bird_x - 0.5 {
                        let bird_y_int = bird.y as usize;
                        let gap_top = pipe.gap_y - PIPE_GAP_SIZE / 2;
                        let gap_bottom = pipe.gap_y + PIPE_GAP_SIZE / 2;
                        if bird_y_int < gap_top || bird_y_int > gap_bottom {
                            hit_pipe = true;
                            break;
                        }
                    }
                }

                if hit_ceiling || hit_floor || hit_pipe {
                    bird.alive = false;
                    // 稍微惩罚撞天花板/地板，奖励通过水管 (score 已经计入 fitness 的一部分逻辑可以通过 update 里的 duration 实现)
                } else {
                    alive_count += 1;
                    bird.score = current_score;
                }
            }

            // 3. 渲染
            // 为了性能，不一定每帧都渲染，但这里为了观赏性每帧渲染
            draw_frame(
                &birds,
                &pipes,
                generation,
                alive_count,
                current_score,
                high_score,
            );

            // 帧率控制
            thread::sleep(Duration::from_millis(FRAME_DURATION));
        }

        // --- 进化 (Evolution) ---
        next_generation(&mut birds);
        generation += 1;
    }
}

// 生成下一代
fn next_generation(birds: &mut Vec<Bird>) {
    let mut rng = rand::rng();

    // 1. 计算总适应度 (用于轮盘赌选择)
    // 我们可以使用 fitness (存活时间) 或者 score ^ 2
    let mut max_fitness = 0.0;
    for bird in birds.iter() {
        if bird.fitness > max_fitness {
            max_fitness = bird.fitness;
        }
    }

    // 归一化适应度并加强优胜者 (指数加权)
    // 实际上直接存索引可能更高效，但这里存引用简单
    // 为了防止 pool 过大，我们使用一种更简单的“锦标赛选择”或者直接保留前 N 名
    // 这里使用：保留前 10% 最佳精英，剩下的通过交配产生

    birds.sort_by(|a, b| b.fitness.partial_cmp(&a.fitness).unwrap());

    let elite_count = POPULATION_SIZE / 10;
    let mut new_birds = Vec::with_capacity(POPULATION_SIZE);

    // A. 精英保留 (Elitism) - 直接复制前 10%
    for i in 0..elite_count {
        let mut elite = birds[i].clone();
        elite.alive = true;
        elite.fitness = 0.0;
        elite.score = 0;
        elite.y = SCREEN_HEIGHT as f32 / 2.0;
        elite.velocity = 0.0;
        new_birds.push(elite);
    }

    // B. 繁殖填满剩余
    while new_birds.len() < POPULATION_SIZE {
        // 随机选择前 50% 的鸟作为父母 (Selection)
        let parent_limit = POPULATION_SIZE / 2;
        let parent_a = &birds[rng.random_range(0..parent_limit)];
        let parent_b = &birds[rng.random_range(0..parent_limit)];

        // 交叉
        let child_brain = parent_a.brain.crossover(&parent_b.brain);
        let mut child = Bird::new(Some(child_brain));

        // 变异
        child.brain.mutate(MUTATION_RATE);

        new_birds.push(child);
    }

    *birds = new_birds;
}

fn draw_frame(
    birds: &[Bird],
    pipes: &VecDeque<Pipe>,
    generation: usize,
    alive: usize,
    score: u32,
    high_score: u32,
) {
    let mut buffer = vec![vec![' '; SCREEN_WIDTH]; SCREEN_HEIGHT];

    // 绘制水管
    for pipe in pipes {
        let pipe_x = pipe.x as i32;
        if pipe_x >= 0 && pipe_x < SCREEN_WIDTH as i32 {
            let gap_top = pipe.gap_y.saturating_sub(PIPE_GAP_SIZE / 2);
            let gap_bottom = pipe.gap_y + PIPE_GAP_SIZE / 2;
            for y in 0..SCREEN_HEIGHT {
                if y < gap_top || y > gap_bottom {
                    buffer[y][pipe_x as usize] = '#';
                }
            }
        }
    }

    // 绘制鸟 (只画活着的)
    let bird_x = SCREEN_WIDTH / 4;
    for bird in birds {
        if bird.alive {
            let bird_y = bird.y as i32;
            if bird_y >= 0 && bird_y < SCREEN_HEIGHT as i32 {
                buffer[bird_y as usize][bird_x] = '@';
            }
        }
    }

    // 构建输出
    let mut output = String::with_capacity(SCREEN_WIDTH * SCREEN_HEIGHT * 2 + 500);
    output.push_str(MOVE_CURSOR_HOME);

    // Header
    output.push_str(&format!(
        "Gen: {} | Alive: {}/{} | Score: {} | High Score: {}\n",
        generation.to_string().cyan(),
        alive.to_string().green(),
        POPULATION_SIZE,
        score.to_string().yellow(),
        high_score.to_string().red()
    ));

    output.push_str(&format!("{}", "+".blue()));
    for _ in 0..SCREEN_WIDTH {
        output.push_str(&format!("{}", "-".blue()));
    }
    output.push_str(&format!("{}\n", "+".blue()));

    for row in buffer {
        output.push_str(&format!("{}", "|".blue()));
        for ch in row {
            match ch {
                '@' => output.push_str(&format!("{}", "@".yellow())),
                '#' => output.push_str(&format!("{}", "#".green())),
                _ => output.push(ch),
            }
        }
        output.push_str(&format!("{}\n", "|".blue()));
    }

    output.push_str(&format!("{}", "+".blue()));
    for _ in 0..SCREEN_WIDTH {
        output.push_str(&format!("{}", "-".blue()));
    }
    output.push_str(&format!("{}\n", "+".blue()));

    // Debug info about input
    // output.push_str("Inputs: Y, Vel, PipeTop, PipeBot, Dist\n");

    print!("{}", output);
    // io::stdout().flush().unwrap(); // print! buffer usually handles it, but flush is safer
}
