fn main() {
    println!("欢迎来到进化算法实验室！");
    println!("--------------------------------");
    println!("这是一个包含多个独立实验的 Rust 项目。");
    println!("\n当前可用的实验：");
    println!("1. 莎士比亚猴子 (Infinite Monkey Theorem)");
    println!("   说明：使用遗传算法让随机字符进化成 'to be or not to be'");
    println!("   运行命令：cargo run --bin shakespeare");

    println!("\n--------------------------------");
    println!("提示：日后添加新实验时，只需在 src/bin/ 目录下新建 .rs 文件即可。");
    println!(
        "例如：新建 src/bin/traveling_salesman.rs，然后运行 cargo run --bin traveling_salesman"
    );
}
