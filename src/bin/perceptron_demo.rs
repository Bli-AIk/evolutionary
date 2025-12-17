//! 感知机原理演示
//!
//! 这是一个单文件 Rust 程序，模拟并可视化感知机的训练过程。
//! 来源于《Nature of Code》第10章的概念。
//!
//! 核心概念：
//! 1. 感知机接收输入信号，对每个输入进行加权求和。
//! 2. 结果通过一个激活函数（这里是 Sign 符号函数）产生输出。
//! 3. 训练过程通过比较输出与目标值，计算误差，并反向调整权重。

use rand::Rng;

// --- 配置常量 ---
const LEARNING_RATE: f64 = 0.05; // 学习率：决定了每次权重调整的幅度
const BIAS_VALUE: f64 = 1.0;     // 偏置值：模拟神经元的阈值输入
const DATA_COUNT: usize = 100;   // 训练数据点的数量
const EPOCHS: usize = 100;        // 训练轮数

// 绘图相关常量
const CANVAS_WIDTH: usize = 60;
const CANVAS_HEIGHT: usize = 20;

/// 目标直线函数：我们希望感知机“学会”的分类线。
/// 例如：y = 0.3x + 0.1
/// 所有的点以此线为界，上方为 Class 1，下方为 Class -1。
fn target_function(x: f64) -> f64 {
    0.3 * x + 0.1
}

// ==========================================
//              核心逻辑: 感知机
// ==========================================

/// 感知机结构体
struct Perceptron {
    /// 权重向量：对应 [x, y, bias]
    weights: Vec<f64>,
    /// 学习率
    lr: f64,
}

impl Perceptron {
    /// 创建一个新的感知机
    /// n: 输入数据的维度（例如二维坐标点 n=2）
    fn new(n: usize, lr: f64) -> Self {
        let mut rng = rand::rng();
        // 初始化权重：我们需要 n 个输入的权重 + 1 个偏置(bias)的权重
        // 权重通常随机初始化为 -1.0 到 1.0 之间的小数
        let weights = (0..n + 1).map(|_| rng.random_range(-1.0..1.0)).collect();
        Perceptron { weights, lr }
    }

    /// 激活函数 (Sign function / 符号函数)
    /// 将加权和转换为分类结果：大于0输出1，否则输出-1
    fn activate(&self, n: f64) -> i32 {
        if n >= 0.0 {
            1
        } else {
            -1
        }
    }

    /// 前馈 (Feedforward) / 猜测
    /// 1. 接收输入数据
    /// 2. 计算加权和: sum = x*w0 + y*w1 + bias*w2
    /// 3. 通过激活函数返回结果
    fn guess(&self, inputs: &[f64]) -> i32 {
        let sum: f64 = inputs
            .iter()
            .zip(self.weights.iter())
            .map(|(input, weight)| input * weight) // 对应元素相乘
            .sum();                                // 求和
        self.activate(sum)
    }

    /// 训练 (Train)
    /// 核心学习算法：根据误差调整权重
    fn train(&mut self, inputs: &[f64], target: i32) {
        let guess = self.guess(inputs);
        let error = target - guess; // 计算误差：目标值 - 猜测值
                                    // 误差可能的取值：
                                    //  0 (猜对了)
                                    //  2 (目标1，猜-1)
                                    // -2 (目标-1，猜1)

        // 如果存在误差，调整权重
        // 调整公式: 新权重 = 旧权重 + (误差 * 输入 * 学习率)
        if error != 0 {
            for (i, input) in inputs.iter().enumerate() {
                self.weights[i] += (error as f64) * input * self.lr;
            }
        }
    }

    /// 获取当前感知机认为的分类线函数 y = mx + b
    /// 推导过程：
    /// 感知机的决策边界是加权和为 0 的地方：
    /// w0 * x + w1 * y + w2 * bias = 0
    /// 移项求解 y：
    /// w1 * y = -w0 * x - w2 * bias
    /// y = -(w0/w1)x - (w2/w1)*bias
    fn get_current_line_y(&self, x: f64) -> f64 {
        let w0 = self.weights[0]; // x 的权重
        let w1 = self.weights[1]; // y 的权重
        let w2 = self.weights[2]; // bias 的权重

        // 避免除以零
        if w1.abs() < 1e-9 {
            return 0.0;
        }

        -(w2 / w1) * BIAS_VALUE - (w0 / w1) * x
    }
}

// ==========================================
//              辅助逻辑: 数据点
// ==========================================

/// 二维平面上的训练数据点
#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    label: i32, // 1 或 -1
}

impl Point {
    /// 随机生成一个点
    fn new() -> Self {
        let mut rng = rand::rng();
        // x, y 范围在 -1.0 到 1.0 之间
        let x = rng.random_range(-1.0..1.0);
        let y = rng.random_range(-1.0..1.0);

        // 根据预设的“正确答案”直线计算标签
        let line_y = target_function(x);
        let label = if y > line_y { 1 } else { -1 };

        Point { x, y, label }
    }

    /// 获取输入向量（包含 Bias）
    fn to_inputs(&self) -> Vec<f64> {
        vec![self.x, self.y, BIAS_VALUE]
    }
}

// ==========================================
//              可视化逻辑 (ASCII)
// ==========================================

/// 将逻辑坐标 (-1.0 ~ 1.0) 映射到 屏幕字符坐标
fn map_to_screen(val: f64, is_y: bool) -> usize {
    let size = if is_y { CANVAS_HEIGHT } else { CANVAS_WIDTH };
    // 归一化到 0.0 ~ 1.0
    let norm = (val + 1.0) / 2.0;
    let idx = (norm * (size as f64)).round() as isize;
    
    // 边界检查
    if idx < 0 {
        0
    } else if idx >= size as isize {
        size - 1
    } else {
        // Y轴反转（屏幕坐标系通常y向下增加，而数学坐标系y向上增加）
        if is_y {
            (size - 1) - idx as usize
        } else {
            idx as usize
        }
    }
}

/// 在控制台绘制当前的训练状态
fn draw_scene(perceptron: &Perceptron, points: &[Point]) {
    // 创建画布缓冲区
    let mut canvas = vec![vec![' '; CANVAS_WIDTH]; CANVAS_HEIGHT];

    // 1. 绘制坐标轴 (简单的十字)
    let center_x = map_to_screen(0.0, false);
    let center_y = map_to_screen(0.0, true);
    for y in 0..CANVAS_HEIGHT { canvas[y][center_x] = '│'; }
    for x in 0..CANVAS_WIDTH { canvas[center_y][x] = '─'; }
    canvas[center_y][center_x] = '┼';

    // 2. 绘制数据点
    for pt in points {
        let sx = map_to_screen(pt.x, false);
        let sy = map_to_screen(pt.y, true);
        
        // 猜测这个点是什么？
        // let guess = perceptron.guess(&pt.to_inputs());
        
        // 字符选择：
        // O / X : 表示真实的类别 1 / -1
        // 如果猜对了，用普通字符；如果猜错了，我们在后面加个 '!' 或者用特殊符号（这里受限于简单ASCII，我们用大小写区分）
        // 大写 = 猜对，小写/特殊 = 猜错 (这里简化：O/X表示位置，如果猜错可以暂时忽略复杂显示，重点看线)
        let ch = if pt.label == 1 { 'O' } else { '*' }; 
        canvas[sy][sx] = ch;
    }

    // 3. 绘制感知机的“当前猜测线” (Perceptron Decision Boundary)
    // 遍历屏幕的每一列 x，计算对应的 y
    for sx in 0..CANVAS_WIDTH {
        // 屏幕 x -> 逻辑 x
        let lx = (sx as f64 / CANVAS_WIDTH as f64) * 2.0 - 1.0;
        
        // 获取感知机认为的 y
        let ly = perceptron.get_current_line_y(lx);
        
        // 如果 y 在可视范围内，画出来
        if ly >= -1.0 && ly <= 1.0 {
            let sy = map_to_screen(ly, true);
            // 避免覆盖点
            if canvas[sy][sx] == ' ' || canvas[sy][sx] == '─' || canvas[sy][sx] == '│' {
                canvas[sy][sx] = '.'; // 感知机的线用点表示
            }
        }
    }

    // 4. 绘制“真实目标线” (Target Line) - 可选，为了对比
    // 用 '=' 表示
    for sx in 0..CANVAS_WIDTH {
        let lx = (sx as f64 / CANVAS_WIDTH as f64) * 2.0 - 1.0;
        let ly = target_function(lx);
        if ly >= -1.0 && ly <= 1.0 {
            let sy = map_to_screen(ly, true);
            if canvas[sy][sx] == ' ' {
                canvas[sy][sx] = '='; 
            }
        }
    }

    // --- 输出画布 ---
    println!("┌{}┐", "─".repeat(CANVAS_WIDTH));
    for row in canvas {
        let line: String = row.into_iter().collect();
        println!("│{}│", line);
    }
    println!("└{}┘", "─".repeat(CANVAS_WIDTH));
    println!("图例: 'O'/'*' = 数据点 | '=' = 真实目标线 | '.' = 感知机当前猜测线");
}

// ==========================================
//              主程序
// ==========================================

fn main() {
    println!(">>> 感知机 (Perceptron) 演示程序启动...");
    println!(">>> 目标: 学习分类直线 y = 0.3x + 0.1");

    // 1. 初始化感知机 (2个输入: x, y)
    let mut brain = Perceptron::new(2, LEARNING_RATE);

    // 2. 准备训练数据
    let training_data: Vec<Point> = (0..DATA_COUNT).map(|_| Point::new()).collect();

    // 3. 训练循环
    for epoch in 1..=EPOCHS {
        // --- 评估当前准确率 ---
        let mut correct_count = 0;
        for pt in &training_data {
            if brain.guess(&pt.to_inputs()) == pt.label {
                correct_count += 1;
            }
        }
        let accuracy = (correct_count as f64 / DATA_COUNT as f64) * 100.0;

        // --- 打印信息 ---
        println!("\nEpoch {}/{} | 准确率: {:.2}%", epoch, EPOCHS, accuracy);
        println!("当前权重: x={:.3}, y={:.3}, bias={:.3}", 
            brain.weights[0], brain.weights[1], brain.weights[2]);

        // --- 可视化 ---
        // 为了演示效果，我们每一轮都画出来
        draw_scene(&brain, &training_data);

        // 如果完全学会了，提前退出
        if correct_count == DATA_COUNT {
            println!("\n>>> 感知机已完全学会分类！🎉");
            break;
        }

        // --- 训练一轮 (调整权重) ---
        // 遍历所有数据点进行训练
        for pt in &training_data {
            brain.train(&pt.to_inputs(), pt.label);
        }
        
        // 简单的延时，让用户看清楚过程 (如果是完全CLI自动跑可以去掉，但为了演示这里保留一点节奏感)
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}
