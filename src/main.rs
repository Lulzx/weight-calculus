use std::{env, fs, process::ExitCode};
use wl::*;
fn read(path: &str) -> Result<String> {
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}
fn load(path: &str) -> Result<Curve> {
    lift(&serde_json::from_str(&read(path)?).map_err(|e| e.to_string())?)
}
fn print_net(net: Network) {
    println!("{}", serde_json::to_string_pretty(&net).unwrap())
}
fn verify(a: &Curve, b: &Curve) -> Result<()> {
    if let Some(s) = a.witness(b) {
        return Err(s);
    }
    println!("Equivalent on [0,1] ({} regions)", a.regions());
    Ok(())
}
fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice(){
 []|["demo"]=>{
 let flat=lift(&compile(include_str!("../examples/wave.wl"))?)?.layer_pair();
 let f=lift(&flat)?;
 println!("Flat network with {} hidden units",flat[0].bias.len());
 let src=factor(f.clone());
 println!("{src}");
 verify(&f,&lift(&compile(&src)?)?)?;
 let edited=src.replace("repeat 4","repeat 5");
 println!("After editing to repeat 5: {} regions",lift(&compile(&edited)?)?.regions());
 }
 ["compile",p]=>print_net(compile(&read(p)?)?),
 ["flatten",p]=>print_net(load(p)?.layer_pair()),
 ["lift",p]=>print!("{}",factor(load(p)?)),
 ["verify",p,r]=>verify(&load(p)?,&load(r)?)?,
 _=>return Err("usage: wl demo | compile FILE.wl | flatten NET.json | lift NET.json | verify A.json B.json".into())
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
