mod util;

fn main() {
    println!("Hello, world!");
}

struct Word {
    text: String,
}
impl Word {
    fn new(text: &str) -> Self {
        Word {
            text: text.to_string(),
        }
    }

    fn len(&self) -> usize {
        self.text.len()
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}