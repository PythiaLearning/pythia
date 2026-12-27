//! A scene from a program: its text, a time, a size, and a picture comes back.
//! cargo run --release -p phidias --example first
use phidias::{post, trace::Opt, world::World};

fn main() {
    let mut scene = String::from("camera 0 3 11 look 0 0.8 0 lens 45\nsky studio\nback #0b0b0d\nfloor plastic #131316 rough 0.3 fade 30\n");
    for (i, height) in [1.0, 1.6, 1.2, 2.4, 3.1].iter().enumerate() {
        scene += &format!("box 0.9 {height} 0.9 round 0.08 at {} 0 0 sit paint {}\n", i as f32 * 1.2 - 2.4, if i == 4 { "#ff4f00" } else { "#e4e2dc" });
    }
    let mut world = World::new(&scene).expect("a mistake in the text");
    let opt = Opt { w: 960, h: 540, spp: 64, ..Default::default() };
    let (pixels, _) = world.picture(0.0, &opt, 1.0, false, &|| {}).expect("nothing to draw");
    std::fs::write("first.png", post::png(&pixels, opt.w, opt.h)).unwrap();
    println!("first.png is ready");
}
