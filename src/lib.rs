use num_rational::BigRational as Q;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub type Result<T> = std::result::Result<T, String>;
fn q(n: i64) -> Q {
    Q::from_integer(n.into())
}
fn parse(s: &str) -> Result<Q> {
    s.parse().map_err(|_| format!("invalid rational {s}"))
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub weights: Vec<Vec<String>>,
    pub bias: Vec<String>,
}
pub type Network = Vec<Layer>;

// Vertices include both endpoints. Collinear interior vertices are redundant.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve(Vec<(Q, Q)>);
impl Curve {
    fn push(&mut self, x: Q, y: Q) {
        let n = self.0.len();
        if n >= 2 {
            let (a, b) = &self.0[n - 2];
            let (c, d) = &self.0[n - 1];
            if (d - b) * (&x - c) == (&y - d) * (c - a) {
                self.0.pop();
            }
        }
        self.0.push((x, y));
    }
    fn at(&self, x: &Q) -> Q {
        let i = self.0.partition_point(|(t, _)| t < x).max(1);
        let (a, b) = &self.0[i - 1];
        let (c, d) = &self.0[i];
        b + (x - a) * (d - b) / (c - a)
    }
    pub fn regions(&self) -> usize {
        self.0.len() - 1
    }
    pub fn witness(&self, other: &Self) -> Option<String> {
        self.0.iter().chain(&other.0).find_map(|(x, _)| {
            let a = self.at(x);
            let b = other.at(x);
            (a != b).then(|| format!("x={x}: {a} != {b}"))
        })
    }
    pub fn layer_pair(&self) -> Network {
        let mut hidden = Layer {
            weights: vec![],
            bias: vec![],
        };
        let mut row = vec![];
        let mut slope = q(0);
        for pair in self.0.windows(2) {
            let [(x, y), (u, v)] = pair else {
                unreachable!()
            };
            let next = (v - y) / (u - x);
            if next != slope {
                hidden.weights.push(vec!["1".into()]);
                hidden.bias.push((-x).to_string());
                row.push((&next - &slope).to_string());
            }
            slope = next;
        }
        let bias = vec![self.0[0].1.to_string()];
        if row.is_empty() {
            return vec![Layer {
                weights: vec![vec!["0".into()]],
                bias,
            }];
        }
        vec![
            hidden,
            Layer {
                weights: vec![row],
                bias,
            },
        ]
    }
}

// Hidden layers use ReLU. The output is affine.
pub fn lift(net: &Network) -> Result<Curve> {
    if net.is_empty() {
        return Err("empty network".into());
    }
    let mut state = vec![Curve(vec![(q(0), q(0)), (q(1), q(1))])];
    for (i, layer) in net.iter().enumerate() {
        if layer.bias.is_empty() || layer.bias.len() != layer.weights.len() {
            return Err(format!("bad bias size at layer {i}"));
        }
        let grid: BTreeSet<_> = state
            .iter()
            .flat_map(|c| c.0.iter().map(|p| &p.0))
            .collect();
        let mut out = vec![];
        for (row, b) in layer.weights.iter().zip(&layer.bias) {
            if row.len() != state.len() {
                return Err(format!("bad width at layer {i}"));
            }
            let w = row.iter().map(|s| parse(s)).collect::<Result<Vec<_>>>()?;
            let bias = parse(b)?;
            let mut curve = Curve(vec![]);
            let mut prev: Option<(&Q, Q)> = None;
            for &x in &grid {
                let y = w
                    .iter()
                    .zip(&state)
                    .fold(bias.clone(), |s, (a, c)| s + a * c.at(x));
                if i + 1 == net.len() {
                    curve.push(x.clone(), y);
                    continue;
                }
                if let Some((t, z)) = prev
                    && &z * &y < q(0)
                {
                    curve.push(t + (x - t) * &z / (&z - &y), q(0));
                }
                curve.push(x.clone(), y.clone().max(q(0)));
                prev = Some((x, y));
            }
            out.push(curve)
        }
        state = out;
    }
    if state.len() != 1 {
        return Err("expected scalar output".into());
    }
    Ok(state.remove(0))
}

// Source: apply the unit tent n times, then interpolate the listed vertices.
pub fn factor(mut f: Curve) -> String {
    let mut n = 0;
    let half = q(1) / q(2);
    // A symmetric curve factors through fold. Restrict to its left branch
    // and rescale that branch to recover the outer function.
    while f.regions() > 1
        && f.0
            .iter()
            .zip(f.0.iter().rev())
            .all(|((x, y), (u, v))| x + u == q(1) && y == v)
    {
        let mut g = Curve(vec![]);
        for (x, y) in &f.0 {
            if x >= &half {
                break;
            }
            g.push(x * q(2), y.clone())
        }
        g.push(q(1), f.at(&half));
        f = g;
        n += 1;
    }
    let mut s = format!("repeat {n} fold\n");
    for (x, y) in f.0 {
        s.push_str(&format!("point {x} {y}\n"))
    }
    s
}
pub fn compile(src: &str) -> Result<Network> {
    let mut lines = src
        .lines()
        .map(|l| {
            l.split('#')
                .next()
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());
    let header = lines.next().unwrap_or_default();
    let ["repeat", count, "fold"] = header.as_slice() else {
        return Err("expected repeat N fold".into());
    };
    let n = count.parse::<usize>().map_err(|_| "invalid count")?;
    let mut f = Curve(vec![]);
    for line in lines {
        let ["point", x, y] = line.as_slice() else {
            return Err("expected point X Y".into());
        };
        let x = parse(x)?;
        if f.0.last().is_some_and(|p| p.0 >= x) {
            return Err("points must increase".into());
        }
        f.push(x, parse(y)?);
    }
    if f.0.first().map(|p| &p.0) != Some(&q(0)) || f.0.last().unwrap().0 != q(1) {
        return Err("points must span [0,1]".into());
    }
    let fold = Curve(vec![(q(0), q(0)), (q(1) / q(2), q(1)), (q(1), q(0))]).layer_pair();
    let mut net = vec![];
    net.try_reserve(n.checked_mul(2).ok_or("count overflow")?)
        .map_err(|_| "network too large")?;
    // Extra hidden ReLUs after each fold are identities on [0,1].
    for _ in 0..n {
        net.extend(fold.clone())
    }
    net.extend(f.layer_pair());
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recover_flat() {
        let src = include_str!("../examples/wave.wl");
        let f = lift(&compile(src).unwrap()).unwrap();
        assert_eq!(f.regions(), 16);
        let flat = lift(&f.layer_pair()).unwrap();
        assert_eq!(factor(flat), src);
    }
    #[test]
    fn round_trips() {
        for points in [
            "0 -2\npoint 1 -2",
            "0 3\npoint 1/3 -1\npoint 1 2",
            "0 0\npoint 1/4 1\npoint 3/4 1\npoint 1 0",
        ] {
            let f = lift(&compile(&format!("repeat 2 fold\npoint {points}")).unwrap()).unwrap();
            assert_eq!(lift(&compile(&factor(f.clone())).unwrap()).unwrap(), f);
            assert_eq!(lift(&f.layer_pair()).unwrap(), f);
        }
    }
    #[test]
    fn crossing() {
        let net = serde_json::from_str(
            r#"[{"weights":[["-3"]],"bias":["1"]},{"weights":[["2"]],"bias":["-1"]}]"#,
        )
        .unwrap();
        let f = lift(&net).unwrap();
        assert_eq!(
            factor(f.clone()),
            "repeat 0 fold\npoint 0 1\npoint 1/3 -1\npoint 1 -1\n"
        );
        let g = Curve(vec![(q(0), q(1)), (q(1), q(-1))]);
        assert!(g.witness(&f).unwrap().contains("1/3"));
    }
    #[test]
    fn invalid() {
        assert!(compile("repeat 1 fold").is_err());
        assert!(compile("repeat 0 fold\npoint 0 1/0\npoint 1 2").is_err());
        assert!(lift(&vec![]).is_err());
    }
}
