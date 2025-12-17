//! # Chapter 10: Simple Neural Network (Perceptron)
//!
//! 这个文件演示了一个从零手写的简单多层感知机 (Multilayer Perceptron, MLP) 结构。
//! 它不依赖任何深度学习框架，使用纯 Rust 的 `Vec<f32>` 实现数据的存储和矩阵运算。
//!
//! 主要包含：
//! 1. `NeuralNetwork` 结构体：定义了输入层、隐藏层、输出层及其连接权重。
//! 2. 前馈 (Feed Forward) 算法：模拟信号在神经网络中的单向传播。
//! 3. 模拟场景：一个简单的“智能体”接收目标位置输入，并输出移动指令。

use rand::Rng;

use std::thread;

use std::time::Duration;

/// S 型激活函数 (Sigmoid Activation Function)
///
/// 将任意实数映射到 (0, 1) 区间。
/// 公式: f(x) = 1 / (1 + e^-x)

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// 简单的多层感知机网络结构
///
/// 包含三层：输入层 -> 隐藏层 -> 输出层。
/// 权重和偏置使用一维 `Vec<f32>` 扁平化存储，以模拟矩阵。

#[derive(Debug)]

pub struct NeuralNetwork {
    /// 输入层节点数
    input_nodes: usize,

    /// 隐藏层节点数
    hidden_nodes: usize,

    /// 输出层节点数
    output_nodes: usize,

    /// 输入层到隐藏层的权重矩阵 (Input -> Hidden)

    /// 大小: input_nodes * hidden_nodes
    weights_ih: Vec<f32>,

    /// 隐藏层到输出层的权重矩阵 (Hidden -> Output)

    /// 大小: hidden_nodes * output_nodes
    weights_ho: Vec<f32>,

    /// 隐藏层的偏置 (Biases)

    /// 大小: hidden_nodes
    bias_h: Vec<f32>,

    /// 输出层的偏置 (Biases)

    /// 大小: output_nodes
    bias_o: Vec<f32>,
}

impl NeuralNetwork {
    /// 创建一个新的神经网络，权重和偏置初始化为 -1.0 到 1.0 之间的随机值。

    pub fn new(input_nodes: usize, hidden_nodes: usize, output_nodes: usize) -> Self {
        let mut rng = rand::rng();

        // 辅助闭包：生成指定大小的随机 Vec<f32>

        let mut random_vec =
            |size: usize| -> Vec<f32> { (0..size).map(|_| rng.random_range(-1.0..1.0)).collect() };

        NeuralNetwork {
            input_nodes,

            hidden_nodes,

            output_nodes,

            // 权重矩阵大小 = 前一层节点数 * 后一层节点数
            weights_ih: random_vec(input_nodes * hidden_nodes),

            weights_ho: random_vec(hidden_nodes * output_nodes),

            // 偏置大小 = 当前层节点数
            bias_h: random_vec(hidden_nodes),

            bias_o: random_vec(output_nodes),
        }
    }

    /// 前馈算法 (Feed Forward)
    ///
    /// 接受输入信号，通过神经网络计算，返回输出结果。
    /// 过程： Inputs -> (Weights IH + Bias H) -> Activation -> Hidden -> (Weights HO + Bias O) -> Activation -> Outputs
    ///
    /// # 参数
    /// * `input_array` - 输入向量，长度必须等于 `input_nodes`

    pub fn feed_forward(&self, input_array: &[f32]) -> Vec<f32> {
        let (_, outputs) = self.calculate_layers(input_array);

        outputs
    }

    /// 内部辅助函数：计算并返回 (隐藏层输出, 输出层输出)

    fn calculate_layers(&self, input_array: &[f32]) -> (Vec<f32>, Vec<f32>) {
        if input_array.len() != self.input_nodes {
            panic!(
                "Input size mismatch. Expected {}, got {}",
                self.input_nodes,
                input_array.len()
            );
        }

        // --- 第一步：计算隐藏层输出 ---

        let mut hidden_inputs = vec![0.0; self.hidden_nodes];

        for i in 0..self.hidden_nodes {
            let mut sum = 0.0;

            for j in 0..self.input_nodes {
                let weight_index = j * self.hidden_nodes + i;

                sum += input_array[j] * self.weights_ih[weight_index];
            }

            sum += self.bias_h[i];

            hidden_inputs[i] = sum;
        }

        let hidden_outputs: Vec<f32> = hidden_inputs.iter().map(|&x| sigmoid(x)).collect();

        // --- 第二步：计算输出层输出 ---

        let mut final_inputs = vec![0.0; self.output_nodes];

        for i in 0..self.output_nodes {
            let mut sum = 0.0;

            for j in 0..self.hidden_nodes {
                let weight_index = j * self.output_nodes + i;

                sum += hidden_outputs[j] * self.weights_ho[weight_index];
            }

            sum += self.bias_o[i];

            final_inputs[i] = sum;
        }

        let outputs: Vec<f32> = final_inputs.iter().map(|&x| sigmoid(x)).collect();

        (hidden_outputs, outputs)
    }

    /// 可视化网络结构和数据流

    pub fn visualize(&self, input_array: &[f32]) {
        let (hidden, output) = self.calculate_layers(input_array);

        println!("\nNetwork Visualization:");
        println!("Input Layer           Hidden Layer            Output Layer");
        println!("-----------           ------------            ------------");

        let max_rows = self
            .input_nodes
            .max(self.hidden_nodes)
            .max(self.output_nodes);

        for r in 0..max_rows {
            // 1. Input Node

            let input_str = if r < self.input_nodes {
                format!("({: >5.2})", input_array[r])
            } else {
                "       ".to_string()
            };

            // Connector 1

            let conn1 = if r < self.input_nodes && r < self.hidden_nodes {
                "---w-->"
            } else if r < self.input_nodes {
                "---w-->" // 输入多于隐藏
            } else if r < self.hidden_nodes {
                "      >" // 隐藏多于输入
            } else {
                "       "
            };

            // 2. Hidden Node

            let hidden_str = if r < self.hidden_nodes {
                format!("({: >5.2})", hidden[r])
            } else {
                "       ".to_string()
            };

            // Connector 2

            let conn2 = if r < self.hidden_nodes && r < self.output_nodes {
                "---w-->"
            } else if r < self.hidden_nodes {
                "---w-->"
            } else if r < self.output_nodes {
                "      >"
            } else {
                "       "
            };

            // 3. Output Node + Label

            let output_str = if r < self.output_nodes {
                let label = match r {
                    0 => "[Thrust X]",

                    1 => "[Thrust Y]",

                    _ => "",
                };

                format!("({: >5.2}) {}", output[r], label)
            } else {
                "".to_string()
            };

            println!(
                " {}   {}   {}   {}   {}",
                input_str, conn1, hidden_str, conn2, output_str
            );
        }

        println!("\nLegend: (Value) --w--> Weights Connection\n");
    }
}

fn main() {
    // 1. 初始化
    let nn = NeuralNetwork::new(2, 4, 2);

    // 状态
    let mut tracker_pos = [0.0f32, 0.0f32];

    let target_pos = [10.0f32, 10.0f32];

    // 2. 模拟循环 (运行 100 帧)
    for frame in 1..=100 {
        // --- A. 计算输入 (Sensors) ---

        // 算出指向目标的向量

        let dx = target_pos[0] - tracker_pos[0];

        let dy = target_pos[1] - tracker_pos[1];

        let dist = (dx * dx + dy * dy).sqrt();

        // 归一化作为输入 (如果距离太近就输入 0)

        let input = if dist > 0.1 {
            vec![dx / dist, dy / dist]
        } else {
            vec![0.0, 0.0]
        };

        // --- B. 神经网络推理 (Brain) ---

        // 我们调用 visualize 来同时看结构，但物理计算需要原始数值

        // 由于 visualize 内部也会计算，性能损耗在这里可忽略

        let output = nn.feed_forward(&input);

        // --- C. 物理更新 (Actuators) ---

        // 网络输出是 (0.0 ~ 1.0)

        // 我们映射到 (-1.0 ~ 1.0) 作为速度向量

        let velocity_x = (output[0] - 0.5) * 2.0;

        let velocity_y = (output[1] - 0.5) * 2.0;

        tracker_pos[0] += velocity_x;

        tracker_pos[1] += velocity_y;

        // --- D. 渲染 (Display) ---

        // 清屏 (ANSI Escape Code)

        print!("\x1B[2J\x1B[1;1H");
        println!("==================================================");
        println!(
            "   Neural Network Real-time Simulation (Frame {:03})",
            frame
        );

        println!("==================================================");

        // 画网络

        nn.visualize(&input);

        // 画状态栏

        println!("--------------------------------------------------");
        println!("GAME STATE:");
        println!(
            "  Target  Pos : [{: >6.2}, {: >6.2}]",
            target_pos[0], target_pos[1]
        );

        println!(
            "  Tracker Pos : [{: >6.2}, {: >6.2}]",
            tracker_pos[0], tracker_pos[1]
        );

        println!("  Distance    : {: >6.2}", dist);
        println!("--------------------------------------------------");
        println!("ACTUATOR (Brain Output):");
        println!("  Raw Sigmoid : [{: >6.2}, {: >6.2}]", output[0], output[1]);
        println!(
            "  Velocity    : [{: >6.2}, {: >6.2}]",
            velocity_x, velocity_y
        );

        println!("--------------------------------------------------");

        // --- E. 休眠 (Tick Rate) ---
        thread::sleep(Duration::from_millis(100));
    }

    println!("\nSimulation Finished.");
}
