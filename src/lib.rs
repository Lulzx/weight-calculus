use num_rational::BigRational as Q;
use num_traits::Signed;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
pub type Result<T> = std::result::Result<T, String>;
fn q(n: i64) -> Q {
    Q::from_integer(n.into())
}
// Exact rationals: integers, fractions such as -2/3, and decimals such as
// 0.125 or 1.5e-3. Decimals never pass through floating point.
pub fn parse(s: &str) -> Result<Q> {
    let err = || format!("invalid number {s}");
    if s.contains('/') {
        return s.parse().map_err(|_| err());
    }
    let (mantissa, exp) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], s[i + 1..].parse::<i32>().map_err(|_| err())?),
        None => (s, 0),
    };
    let unsigned = mantissa.trim_start_matches(['+', '-']);
    let sign = &mantissa[..mantissa.len() - unsigned.len()];
    let (int, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
    if sign.len() > 1 || int.len() + frac.len() == 0 || !digits(int) || !digits(frac) {
        return Err(err());
    }
    let shift = i64::from(exp) - frac.len() as i64;
    if shift.abs() > 1000 {
        return Err(format!("exponent out of range in {s}"));
    }
    let n: Q = format!("{sign}{int}{frac}").parse().map_err(|_| err())?;
    Ok(n * q(10).pow(shift as i32))
}

// Accept JSON numbers as well as strings. With arbitrary_precision the
// number keeps its literal text, so 0.1 stays exactly 1/10.
fn text<E: serde::de::Error>(v: Value) -> std::result::Result<String, E> {
    match v {
        Value::String(s) => Ok(s),
        Value::Number(n) => Ok(n.to_string()),
        other => Err(E::custom(format!("expected number, found {other}"))),
    }
}
fn numbers<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<String>, D::Error> {
    Vec::<Value>::deserialize(d)?
        .into_iter()
        .map(text)
        .collect()
}
fn matrix<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<Vec<String>>, D::Error> {
    Vec::<Vec<Value>>::deserialize(d)?
        .into_iter()
        .map(|row| row.into_iter().map(text).collect())
        .collect()
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    #[serde(deserialize_with = "matrix")]
    pub weights: Vec<Vec<String>>,
    #[serde(deserialize_with = "numbers")]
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
    // The difference is affine between adjacent knots of either curve, so
    // its largest magnitude on [0,1] occurs at one of those knots.
    // Returns the exact maximum of |self - other| and the first x reaching it.
    pub fn distance(&self, other: &Self) -> (Q, Q) {
        let mut best = (q(0), q(0));
        for (x, _) in self.0.iter().chain(&other.0) {
            let gap = (self.at(x) - other.at(x)).abs();
            if gap > best.0 || (gap == best.0 && x < &best.1) {
                best = (gap, x.clone());
            }
        }
        best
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
        .enumerate()
        .map(|(i, l)| {
            let words = l.split('#').next().unwrap().split_whitespace();
            (i + 1, words.collect::<Vec<_>>())
        })
        .filter(|(_, v)| !v.is_empty());
    let (_, header) = lines.next().unwrap_or_default();
    let ["repeat", count, "fold"] = header.as_slice() else {
        return Err("expected repeat N fold".into());
    };
    let n = count
        .parse::<usize>()
        .map_err(|_| format!("invalid count {count}"))?;
    let mut f = Curve(vec![]);
    for (i, line) in lines {
        let at = |e: String| format!("line {i}: {e}");
        let ["point", x, y] = line.as_slice() else {
            return Err(at("expected point X Y".into()));
        };
        let x = parse(x).map_err(at)?;
        if f.0.last().is_some_and(|p| p.0 >= x) {
            return Err(at("points must increase".into()));
        }
        f.push(x, parse(y).map_err(at)?);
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
        let e = compile("repeat 0 fold\npoint 0 0\n\npoint 0 1").unwrap_err();
        assert_eq!(e, "line 4: points must increase");
        for s in [
            "", ".", "1.2.3", "--1", "1e", "e3", "1e99999", "0x10", "1 ", "nan",
        ] {
            assert!(parse(s).is_err(), "{s:?}");
        }
    }
    #[test]
    fn distance() {
        let f = lift(&compile("repeat 1 fold\npoint 0 0\npoint 1 1").unwrap()).unwrap();
        let id = Curve(vec![(q(0), q(0)), (q(1), q(1))]);
        // The tent and the identity are farthest apart at x = 1.
        assert_eq!(f.distance(&id), (q(1), q(1)));
        assert_eq!(f.distance(&f), (q(0), q(0)));
        // The peak of a narrow bump lies on a knot of only one curve.
        let bump = Curve(vec![(q(0), q(0)), (q(1) / q(3), q(1) / q(5)), (q(1), q(0))]);
        let flat = Curve(vec![(q(0), q(0)), (q(1), q(0))]);
        assert_eq!(flat.distance(&bump), (q(1) / q(5), q(1) / q(3)));
        assert_eq!(bump.distance(&flat), flat.distance(&bump));
    }
    #[test]
    fn decimals() {
        let r = |s: &str| s.parse::<Q>().unwrap();
        for (s, v) in [
            ("0.5", "1/2"),
            ("-.25", "-1/4"),
            ("+3.", "3"),
            ("1.5e-3", "3/2000"),
            ("2E2", "200"),
            ("-7/14", "-1/2"),
        ] {
            assert_eq!(parse(s).unwrap(), r(v), "{s}");
        }
        // JSON numbers keep their literal decimal value.
        let net: Network = serde_json::from_str(r#"[{"weights":[[0.1]],"bias":[-1e-1]}]"#).unwrap();
        assert_eq!(net[0].weights[0][0], "0.1");
        let f = lift(&net).unwrap();
        assert_eq!(f, Curve(vec![(q(0), r("-1/10")), (q(1), q(0))]));
        assert!(serde_json::from_str::<Network>(r#"[{"weights":[[true]],"bias":[0]}]"#).is_err());
    }
}
