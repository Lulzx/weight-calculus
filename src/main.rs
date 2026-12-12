use num_traits::{ToPrimitive, Zero};
use std::{env, fs, io::Read, process::ExitCode};
use wl::*;

const USAGE: &str = "usage: wl demo | compile FILE.wl | flatten NET | lift NET | verify NET NET
       wl diff NET NET [TOLERANCE]
NET is a network JSON file or a .wl source. Use - to read standard input.
diff prints the exact maximum of |A - B| on [0,1] and fails above TOLERANCE.";

fn read(path: &str) -> Result<String> {
    if path == "-" {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| format!("stdin: {e}"))?;
        return Ok(s);
    }
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

// Networks come from JSON, or from Wλ source when the path ends in .wl.
fn load(path: &str) -> Result<Curve> {
    let text = read(path)?;
    let net = if path.ends_with(".wl") {
        compile(&text)
    } else {
        serde_json::from_str(&text).map_err(|e| e.to_string())
    };
    lift(&net.map_err(|e| format!("{path}: {e}"))?)
}

fn print_net(net: Network) {
    println!("{}", serde_json::to_string_pretty(&net).unwrap())
}

fn verify(a: &Curve, b: &Curve) -> Result<()> {
    if let Some(s) = a.witness(b) {
        return Err(format!("Not equivalent at {s}"));
    }
    println!("Equivalent on [0,1] ({} regions)", a.regions());
    Ok(())
}

fn diff(a: &Curve, b: &Curve, tolerance: Option<&str>) -> Result<()> {
    let (gap, x) = a.distance(b);
    if gap.is_zero() {
        println!("max |A - B| = 0 (equivalent on [0,1])");
    } else if gap.is_integer() {
        println!("max |A - B| = {gap} at x={x}");
    } else {
        let v = gap.to_f64().unwrap_or(f64::NAN);
        println!("max |A - B| = {gap} (about {v:e}) at x={x}");
    }
    if let Some(t) = tolerance {
        let t = wl::parse(t).map_err(|e| format!("tolerance: {e}"))?;
        if gap > t {
            return Err(format!("Exceeds tolerance {t}"));
        }
    }
    Ok(())
}

fn demo() -> Result<()> {
    let flat = lift(&compile(include_str!("../examples/wave.wl"))?)?.layer_pair();
    let f = lift(&flat)?;
    println!("Flat network with {} hidden units", flat[0].bias.len());
    let src = factor(f.clone());
    println!("{src}");
    verify(&f, &lift(&compile(&src)?)?)?;
    let edited = src.replace("repeat 4", "repeat 5");
    let regions = lift(&compile(&edited)?)?.regions();
    println!("After editing to repeat 5: {regions} regions");
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] | ["demo"] => demo()?,
        ["compile", p] => print_net(compile(&read(p)?).map_err(|e| format!("{p}: {e}"))?),
        ["flatten", p] => print_net(load(p)?.layer_pair()),
        ["lift", p] => print!("{}", factor(load(p)?)),
        ["verify", p, r] => verify(&load(p)?, &load(r)?)?,
        ["diff", p, r] => diff(&load(p)?, &load(r)?, None)?,
        ["diff", p, r, t] => diff(&load(p)?, &load(r)?, Some(t))?,
        ["-h" | "--help" | "help"] => println!("{USAGE}"),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
