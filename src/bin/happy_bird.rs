use owo_colors::OwoColorize;
use rand::Rng;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

// --- 游戏配置常量 ---
const SCREEN_WIDTH: usize = 60;
const SCREEN_HEIGHT: usize = 20;
const GRAVITY: f32 = 0.15;
const JUMP_STRENGTH: f32 = -1.2;
const PIPE_SPEED: f32 = 0.5; // 水管每帧向左移动的速度
const PIPE_SPAWN_INTERVAL: f32 = 25.0; // 产生水管的水平距离间隔
const PIPE_GAP_SIZE: usize = 6; // 水管上下之间的空隙大小
const FRAME_DURATION: u64 = 50; // 每帧毫秒数 (约 20 FPS)

// --- ANSI 转义序列 ---
// 更多信息参考: https://en.wikipedia.org/wiki/ANSI_escape_code
const CLEAR_SCREEN: &str = "\x1b[2J"; // 清除整个屏幕
const MOVE_CURSOR_HOME: &str = "\x1b[H"; // 将光标移动到左上角 (1,1)
const HIDE_CURSOR: &str = "\x1b[?25l"; // 隐藏光标
const SHOW_CURSOR: &str = "\x1b[?25h"; // 显示光标
const RESET_COLOR: &str = "\x1b[0m"; // 重置颜色

/// 鸟的结构体
struct Bird {
    y: f32, // 垂直位置 (0 是顶部)
    velocity: f32,
}

impl Bird {
    fn new() -> Self {
        Bird {
            y: SCREEN_HEIGHT as f32 / 2.0,
            velocity: 0.0,
        }
    }

    fn update(&mut self) {
        self.velocity += GRAVITY;
        self.y += self.velocity;
    }

    fn jump(&mut self) {
        self.velocity = JUMP_STRENGTH;
    }
}

/// 水管结构体
struct Pipe {
    x: f32,       // 水平位置
    gap_y: usize, // 空隙的中心垂直位置
}

/// 游戏主状态
struct Game {
    bird: Bird,
    pipes: VecDeque<Pipe>,
    score: u32,
    frames: u64,
    last_pipe_spawn_x: f32, // 上一个水管生成的位置
    game_over: bool,
}

impl Game {
    fn new() -> Self {
        Game {
            bird: Bird::new(),
            pipes: VecDeque::new(),
            score: 0,
            frames: 0,
            last_pipe_spawn_x: SCREEN_WIDTH as f32, // 从屏幕最右侧开始计算
            game_over: false,
        }
    }

    fn update(&mut self) {
        if self.game_over {
            return;
        }

        self.frames += 1;
        self.bird.update();

        // --- 水管逻辑 ---

        // 移动水管
        for pipe in &mut self.pipes {
            pipe.x -= PIPE_SPEED;
        }

        // 移除超出屏幕的水管
        if let Some(pipe) = self.pipes.front() {
            if pipe.x < -1.0 {
                self.pipes.pop_front();
                self.score += 1;
            }
        }

        // 生成新水管
        // 我们追踪“虚拟”的最右侧生成点，而不是仅仅看最后一个水管的位置，这样更稳定
        // 这里简化逻辑：如果最后一个水管距离右边界足够远，或者还没有水管，就生成一个新的
        let right_most_x = self
            .pipes
            .back()
            .map(|p| p.x)
            .unwrap_or(self.last_pipe_spawn_x - PIPE_SPAWN_INTERVAL);

        if SCREEN_WIDTH as f32 - right_most_x >= PIPE_SPAWN_INTERVAL {
            let mut rng = rand::rng();
            // 确保空隙在屏幕内，并留出一些边界
            let min_gap_y = 2 + PIPE_GAP_SIZE / 2;
            let max_gap_y = SCREEN_HEIGHT - 2 - PIPE_GAP_SIZE / 2;
            let gap_y = rng.random_range(min_gap_y..=max_gap_y);

            self.pipes.push_back(Pipe {
                x: SCREEN_WIDTH as f32,
                gap_y,
            });
            self.last_pipe_spawn_x = SCREEN_WIDTH as f32;
        }

        // --- 碰撞检测 ---

        // 1. 地板和天花板碰撞
        if self.bird.y < 0.0 || self.bird.y >= SCREEN_HEIGHT as f32 {
            self.game_over = true;
        }

        // 2. 水管碰撞
        let bird_x = (SCREEN_WIDTH / 4) as f32; // 鸟固定在屏幕左侧 1/4 处
        let bird_y_int = self.bird.y as usize;

        for pipe in &self.pipes {
            // 简单的 AABB 碰撞检测
            // 鸟的水平判定范围 (宽约1格)
            if pipe.x <= bird_x + 0.5 && pipe.x >= bird_x - 0.5 {
                let gap_top = pipe.gap_y - PIPE_GAP_SIZE / 2;
                let gap_bottom = pipe.gap_y + PIPE_GAP_SIZE / 2;

                // 如果鸟不在空隙内，则碰撞
                if bird_y_int < gap_top || bird_y_int > gap_bottom {
                    self.game_over = true;
                }
            }
        }
    }

    fn draw(&self) {
        // 构建帧缓冲区 (Frame Buffer)
        let mut buffer = vec![vec![' '; SCREEN_WIDTH]; SCREEN_HEIGHT];

        // 1. 绘制鸟
        let bird_x = SCREEN_WIDTH / 4;
        let bird_y = self.bird.y as i32;
        if bird_y >= 0 && bird_y < SCREEN_HEIGHT as i32 {
            buffer[bird_y as usize][bird_x] = '@';
        }

        // 2. 绘制水管
        for pipe in &self.pipes {
            let pipe_x = pipe.x as i32;
            if pipe_x >= 0 && pipe_x < SCREEN_WIDTH as i32 {
                let gap_top = pipe.gap_y.saturating_sub(PIPE_GAP_SIZE / 2);
                let gap_bottom = pipe.gap_y + PIPE_GAP_SIZE / 2;

                for y in 0..SCREEN_HEIGHT {
                    // 如果不在空隙范围内，就是管子
                    if y < gap_top || y > gap_bottom {
                        buffer[y][pipe_x as usize] = '#';
                    }
                }
            }
        }

        // 3. 构建输出字符串
        // 使用 String buffer 一次性打印，减少闪烁
        // 由于加入了颜色代码，容量预估需要更大
        let mut output = String::with_capacity(SCREEN_WIDTH * SCREEN_HEIGHT * 2 + 500);

        output.push_str(MOVE_CURSOR_HOME); // 回到原点重绘

        // 绘制顶边框 (蓝色)
        output.push_str(&format!("{}", "+".blue()));
        for _ in 0..SCREEN_WIDTH {
            output.push_str(&format!("{}", "-".blue()));
        }
        output.push_str(&format!("{}\n", "+".blue()));

        for row in buffer {
            output.push_str(&format!("{}", "|".blue()));
            for ch in row {
                match ch {
                    '@' => output.push_str(&format!("{}", "@".yellow().bold())), // 鸟是黄色加粗
                    '#' => output.push_str(&format!("{}", "#".green())),         // 水管是绿色
                    _ => output.push(ch),
                }
            }
            output.push_str(&format!("{}\n", "|".blue()));
        }

        // 绘制底边框 (蓝色)
        output.push_str(&format!("{}", "+".blue()));
        for _ in 0..SCREEN_WIDTH {
            output.push_str(&format!("{}", "-".blue()));
        }
        output.push_str(&format!("{}\n", "+".blue()));

        // 状态栏
        output.push_str(&format!(
            "Score: {}  |  Press [Enter] to Jump  |  Ctrl+C to Quit\n",
            self.score.white().bold()
        ));

        if self.game_over {
            output.push_str(&format!(
                "\n{} Press [Enter] to restart...",
                "GAME OVER!".red().bold()
            ));
        }

        // 打印到标准输出
        print!("{}", output);
        io::stdout().flush().unwrap();
    }
}

/// 输入监听线程
fn spawn_input_listener() -> Receiver<()> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let stdin = io::stdin();
        let mut buffer = String::new();
        loop {
            // read_line 会阻塞直到用户按下回车
            // 我们不需要关心输入的内容，只要有回车就算跳跃
            if stdin.read_line(&mut buffer).is_ok() {
                // 发送跳跃信号
                let _ = tx.send(());
                buffer.clear();
            }
        }
    });
    rx
}

fn main() {
    // 1. 初始化终端
    print!("{}", HIDE_CURSOR); // 隐藏光标
    print!("{}", CLEAR_SCREEN); // 清屏
    io::stdout().flush().unwrap();

    let input_rx = spawn_input_listener();

    'game_loop: loop {
        let mut game = Game::new();

        // 游戏回合循环
        while !game.game_over {
            // 1. 处理输入
            // try_recv 是非阻塞的
            if input_rx.try_recv().is_ok() {
                game.bird.jump();
            }

            // 2. 更新游戏状态
            game.update();

            // 3. 渲染
            game.draw();

            // 4. 帧率控制
            thread::sleep(Duration::from_millis(FRAME_DURATION));
        }

        // 游戏结束处理
        // 阻塞等待用户再次按下回车来重启
        // 由于输入线程可能有积压的信号，我们先清空一下
        while input_rx.try_recv().is_ok() {}

        // 等待新的输入信号
        if input_rx.recv().is_err() {
            break 'game_loop;
        }

        // 清屏准备新游戏
        print!("{}", CLEAR_SCREEN);
    }

    // 恢复光标 (虽然通常 Ctrl+C 退出不会走到这里，但为了完整性)
    print!("{}", SHOW_CURSOR);
    print!("{}", RESET_COLOR);
}
