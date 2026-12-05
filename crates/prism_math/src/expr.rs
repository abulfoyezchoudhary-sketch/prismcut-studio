//! Sandboxed deterministic mathematical expression parser & evaluator.
//! Features local variables, conditionals, comparisons, ternary ops, scientific notation,
//! animation helpers (`valueAtTime`, `velocityAtTime`, `nearestKey`, `loopIn`/`loopOut`),
//! seeded deterministic randomness, gradient noise, and cross-layer cycle detection.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use thiserror::Error;

const MAX_AST_STEPS: usize = 8192;
const MAX_EXPR_DEPTH: u32 = 16;

thread_local! {
    static EXPR_RECURSION_DEPTH: RefCell<u32> = const { RefCell::new(0) };
}

#[derive(Debug, Error)]
pub enum ExprError {
    #[error("Syntax error at byte {0}: {1}")]
    Syntax(usize, String),
    #[error("Unknown identifier or function: {0}")]
    UnknownIdent(String),
    #[error("Invalid arguments for {0}: {1}")]
    BadArgs(String, String),
    #[error("Expression execution budget exceeded")]
    BudgetExceeded,
    #[error("Expression recursion cycle detected across linked properties")]
    CycleDetected,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprValue {
    Scalar(f64),
    Vec(Vec<f64>),
}

impl ExprValue {
    pub fn as_scalar(&self) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Vec(v) => v.first().copied().unwrap_or(0.0),
        }
    }

    pub fn as_vec(&self, dim: usize) -> Vec<f64> {
        match self {
            Self::Scalar(v) => vec![*v; dim],
            Self::Vec(v) => {
                let mut out = Vec::with_capacity(dim);
                for i in 0..dim {
                    out.push(v.get(i).copied().unwrap_or(0.0));
                }
                out
            }
        }
    }
}

pub trait ExprContext {
    fn time(&self) -> f64;
    fn frame(&self) -> f64;
    fn duration(&self) -> f64;
    fn comp_width(&self) -> f64;
    fn comp_height(&self) -> f64;
    fn base_value(&self) -> ExprValue;
    fn layer_index(&self) -> f64;
    fn lookup_layer_prop(&self, layer_name: &str, prop_path: &str) -> Option<ExprValue>;
    fn eval_loop_out(&self, mode: &str) -> Option<ExprValue>;

    fn value_at_time(&self, _t: f64) -> Option<ExprValue> { None }
    fn velocity_at_time(&self, _t: f64) -> Option<ExprValue> { None }
    fn num_keys(&self) -> usize { 0 }
    fn nearest_key_index(&self, _t: f64) -> usize { 0 }
    fn eval_loop_in(&self, _mode: &str) -> Option<ExprValue> { None }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Assign,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Dot,
    Semi,
    Eof,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, ExprError> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit()) {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                }
            }
            let num: f64 = input[start..i]
                .parse()
                .map_err(|_| ExprError::Syntax(start, "Invalid number".into()))?;
            out.push(Tok::Num(num));
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let start = i;
            while i < bytes.len() && (bytes[i] as char) != quote {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(ExprError::Syntax(start, "Unterminated string".into()));
            }
            out.push(Tok::Str(input[start..i].to_string()));
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(input[start..i].to_string()));
            continue;
        }
        let next = bytes.get(i + 1).copied().map(|b| b as char);
        let (tok, adv) = match (c, next) {
            ('=', Some('=')) => (Tok::EqEq, 2),
            ('!', Some('=')) => (Tok::NotEq, 2),
            ('<', Some('=')) => (Tok::Le, 2),
            ('>', Some('=')) => (Tok::Ge, 2),
            ('&', Some('&')) => (Tok::AndAnd, 2),
            ('|', Some('|')) => (Tok::OrOr, 2),
            ('=', _) => (Tok::Assign, 1),
            ('<', _) => (Tok::Lt, 1),
            ('>', _) => (Tok::Gt, 1),
            ('!', _) => (Tok::Bang, 1),
            ('?', _) => (Tok::Question, 1),
            (':', _) => (Tok::Colon, 1),
            ('+', _) => (Tok::Plus, 1),
            ('-', _) => (Tok::Minus, 1),
            ('*', _) => (Tok::Star, 1),
            ('/', _) => (Tok::Slash, 1),
            ('%', _) => (Tok::Percent, 1),
            ('(', _) => (Tok::LParen, 1),
            (')', _) => (Tok::RParen, 1),
            ('[', _) => (Tok::LBracket, 1),
            (']', _) => (Tok::RBracket, 1),
            ('{', _) => (Tok::LBrace, 1),
            ('}', _) => (Tok::RBrace, 1),
            (',', _) => (Tok::Comma, 1),
            ('.', _) => (Tok::Dot, 1),
            (';', _) => (Tok::Semi, 1),
            _ => return Err(ExprError::Syntax(i, format!("Unexpected character '{c}'"))),
        };
        out.push(tok);
        i += adv;
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Debug, Clone)]
enum Expr {
    Num(f64),
    Str(String),
    Ident(String),
    VecLit(Vec<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    BinOp(Op, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Assign(String, Box<Expr>),
    Block(Vec<Expr>),
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    LayerProp(String, String),
}

#[derive(Debug, Clone, Copy)]
enum Op { Add, Sub, Mul, Div, Mod, Eq, Ne, Lt, Le, Gt, Ge, And, Or }

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok { self.toks.get(self.pos).unwrap_or(&Tok::Eof) }
    fn peek2(&self) -> &Tok { self.toks.get(self.pos + 1).unwrap_or(&Tok::Eof) }
    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        self.pos += 1;
        t
    }

    fn parse_program(&mut self) -> Result<Expr, ExprError> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            stmts.push(self.parse_stmt()?);
            while *self.peek() == Tok::Semi {
                self.bump();
            }
        }
        if stmts.is_empty() {
            return Err(ExprError::Syntax(0, "Empty expression".into()));
        }
        Ok(if stmts.len() == 1 { stmts.pop().unwrap() } else { Expr::Block(stmts) })
    }

    fn parse_stmt(&mut self) -> Result<Expr, ExprError> {
        if let Tok::Ident(kw) = self.peek().clone() {
            if kw == "if" {
                self.bump();
                if self.bump() != Tok::LParen {
                    return Err(ExprError::Syntax(self.pos, "Expected '(' after if".into()));
                }
                let cond = self.parse_expr()?;
                if self.bump() != Tok::RParen {
                    return Err(ExprError::Syntax(self.pos, "Expected ')' after condition".into()));
                }
                let then_b = self.parse_block_or_stmt()?;
                let else_b = if matches!(self.peek(), Tok::Ident(s) if s == "else") {
                    self.bump();
                    self.parse_block_or_stmt()?
                } else {
                    Expr::Num(0.0)
                };
                return Ok(Expr::Ternary(Box::new(cond), Box::new(then_b), Box::new(else_b)));
            }
            if kw == "var" || kw == "let" || kw == "const" {
                self.bump();
                let name = match self.bump() {
                    Tok::Ident(s) => s,
                    _ => return Err(ExprError::Syntax(self.pos, "Expected variable identifier".into())),
                };
                if self.bump() != Tok::Assign {
                    return Err(ExprError::Syntax(self.pos, "Expected '=' after variable".into()));
                }
                let val = self.parse_expr()?;
                return Ok(Expr::Assign(name, Box::new(val)));
            }
            if *self.peek2() == Tok::Assign {
                let name = kw;
                self.bump();
                self.bump();
                let val = self.parse_expr()?;
                return Ok(Expr::Assign(name, Box::new(val)));
            }
        }
        self.parse_expr()
    }

    fn parse_block_or_stmt(&mut self) -> Result<Expr, ExprError> {
        if *self.peek() == Tok::LBrace {
            self.bump();
            let mut stmts = Vec::new();
            while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
                stmts.push(self.parse_stmt()?);
                while *self.peek() == Tok::Semi { self.bump(); }
            }
            if self.bump() != Tok::RBrace {
                return Err(ExprError::Syntax(self.pos, "Expected '}'".into()));
            }
            Ok(Expr::Block(stmts))
        } else {
            self.parse_stmt()
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, ExprError> {
        let cond = self.parse_or()?;
        if *self.peek() == Tok::Question {
            self.bump();
            let t_br = self.parse_expr()?;
            if self.bump() != Tok::Colon {
                return Err(ExprError::Syntax(self.pos, "Expected ':' in ternary expression".into()));
            }
            let f_br = self.parse_expr()?;
            return Ok(Expr::Ternary(Box::new(cond), Box::new(t_br), Box::new(f_br)));
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr, ExprError> {
        let mut l = self.parse_and()?;
        while *self.peek() == Tok::OrOr {
            self.bump();
            l = Expr::BinOp(Op::Or, Box::new(l), Box::new(self.parse_and()?));
        }
        Ok(l)
    }

    fn parse_and(&mut self) -> Result<Expr, ExprError> {
        let mut l = self.parse_cmp()?;
        while *self.peek() == Tok::AndAnd {
            self.bump();
            l = Expr::BinOp(Op::And, Box::new(l), Box::new(self.parse_cmp()?));
        }
        Ok(l)
    }

    fn parse_cmp(&mut self) -> Result<Expr, ExprError> {
        let mut l = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => Op::Eq,
                Tok::NotEq => Op::Ne,
                Tok::Lt => Op::Lt,
                Tok::Le => Op::Le,
                Tok::Gt => Op::Gt,
                Tok::Ge => Op::Ge,
                _ => break,
            };
            self.bump();
            l = Expr::BinOp(op, Box::new(l), Box::new(self.parse_add()?));
        }
        Ok(l)
    }

    fn parse_add(&mut self) -> Result<Expr, ExprError> {
        let mut left = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => Op::Add,
                Tok::Minus => Op::Sub,
                _ => break,
            };
            self.bump();
            let right = self.parse_mul()?;
            left = Expr::BinOp(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, ExprError> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => Op::Mul,
                Tok::Slash => Op::Div,
                Tok::Percent => Op::Mod,
                _ => break,
            };
            self.bump();
            let right = self.parse_unary()?;
            left = Expr::BinOp(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, ExprError> {
        if *self.peek() == Tok::Minus {
            self.bump();
            return Ok(Expr::Neg(Box::new(self.parse_unary()?)));
        }
        if *self.peek() == Tok::Bang {
            self.bump();
            return Ok(Expr::Not(Box::new(self.parse_unary()?)));
        }
        if *self.peek() == Tok::Plus {
            self.bump();
            return self.parse_unary();
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, ExprError> {
        let mut base = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::LBracket => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    if self.bump() != Tok::RBracket {
                        return Err(ExprError::Syntax(self.pos, "Expected ']'".into()));
                    }
                    base = Expr::Index(Box::new(base), Box::new(idx));
                }
                Tok::Dot => {
                    self.bump();
                    let field = match self.bump() {
                        Tok::Ident(s) => s,
                        _ => return Err(ExprError::Syntax(self.pos, "Expected property name after '.'".into())),
                    };
                    if let Expr::Ident(ref root) = base {
                        if root == "thisComp" && field == "layer" && *self.peek() == Tok::LParen {
                            self.bump();
                            let layer_name = match self.bump() {
                                Tok::Str(s) => s,
                                _ => return Err(ExprError::Syntax(self.pos, "layer(...) expects string literal".into())),
                            };
                            if self.bump() != Tok::RParen {
                                return Err(ExprError::Syntax(self.pos, "Expected ')'".into()));
                            }
                            let mut prop_parts = Vec::new();
                            while *self.peek() == Tok::Dot {
                                self.bump();
                                match self.bump() {
                                    Tok::Ident(p) => prop_parts.push(p),
                                    _ => return Err(ExprError::Syntax(self.pos, "Expected prop segment".into())),
                                }
                            }
                            base = Expr::LayerProp(layer_name, prop_parts.join("/"));
                            continue;
                        }
                        if root == "thisComp" || root == "thisLayer" {
                            base = Expr::Ident(format!("{root}.{field}"));
                            continue;
                        }
                    }
                    return Err(ExprError::UnknownIdent(field));
                }
                _ => break,
            }
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<Expr, ExprError> {
        match self.bump() {
            Tok::Num(n) => Ok(Expr::Num(n)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                if self.bump() != Tok::RParen {
                    return Err(ExprError::Syntax(self.pos, "Expected ')'".into()));
                }
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                if *self.peek() != Tok::RBracket {
                    loop {
                        items.push(self.parse_expr()?);
                        if *self.peek() == Tok::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                if self.bump() != Tok::RBracket {
                    return Err(ExprError::Syntax(self.pos, "Expected ']'".into()));
                }
                Ok(Expr::VecLit(items))
            }
            Tok::Ident(name) => {
                if *self.peek() == Tok::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    if *self.peek() != Tok::RParen {
                        loop {
                            args.push(self.parse_expr()?);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    if self.bump() != Tok::RParen {
                        return Err(ExprError::Syntax(self.pos, "Expected ')'".into()));
                    }
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(ExprError::Syntax(self.pos, format!("Unexpected token {other:?}"))),
        }
    }
}

fn hash2d(ix: i64, iy: i64) -> f64 {
    let mut n = (ix.wrapping_mul(374761393)).wrapping_add(iy.wrapping_mul(668265263)) as u64;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    let u = (n ^ (n >> 16)) & 0x00ff_ffff;
    (u as f64 / 8_388_607.5) - 1.0
}

pub fn value_noise_2d(x: f64, y: f64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let a = hash2d(ix, iy);
    let b = hash2d(ix + 1, iy);
    let c = hash2d(ix, iy + 1);
    let d = hash2d(ix + 1, iy + 1);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

struct EvalEnv {
    vars: HashMap<String, ExprValue>,
    seed: f64,
    timeless: bool,
    posterized_fps: Option<f64>,
}

fn eval_bin(op: Op, l: ExprValue, r: ExprValue) -> ExprValue {
    match op {
        Op::Eq => return ExprValue::Scalar(if (l.as_scalar() - r.as_scalar()).abs() < 1e-9 { 1.0 } else { 0.0 }),
        Op::Ne => return ExprValue::Scalar(if (l.as_scalar() - r.as_scalar()).abs() >= 1e-9 { 1.0 } else { 0.0 }),
        Op::Lt => return ExprValue::Scalar(if l.as_scalar() < r.as_scalar() { 1.0 } else { 0.0 }),
        Op::Le => return ExprValue::Scalar(if l.as_scalar() <= r.as_scalar() { 1.0 } else { 0.0 }),
        Op::Gt => return ExprValue::Scalar(if l.as_scalar() > r.as_scalar() { 1.0 } else { 0.0 }),
        Op::Ge => return ExprValue::Scalar(if l.as_scalar() >= r.as_scalar() { 1.0 } else { 0.0 }),
        Op::And => return ExprValue::Scalar(if l.as_scalar() != 0.0 && r.as_scalar() != 0.0 { 1.0 } else { 0.0 }),
        Op::Or => return ExprValue::Scalar(if l.as_scalar() != 0.0 || r.as_scalar() != 0.0 { 1.0 } else { 0.0 }),
        _ => {}
    }
    match (l, r) {
        (ExprValue::Scalar(a), ExprValue::Scalar(b)) => ExprValue::Scalar(match op {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => if b.abs() > 1e-12 { a / b } else { 0.0 },
            Op::Mod => if b.abs() > 1e-12 { a % b } else { 0.0 },
            _ => 0.0,
        }),
        (ExprValue::Vec(va), ExprValue::Vec(vb)) => {
            let len = va.len().max(vb.len());
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let a = va.get(i).copied().unwrap_or(0.0);
                let b = vb.get(i).copied().unwrap_or(0.0);
                out.push(match op {
                    Op::Add => a + b,
                    Op::Sub => a - b,
                    Op::Mul => a * b,
                    Op::Div => if b.abs() > 1e-12 { a / b } else { 0.0 },
                    Op::Mod => if b.abs() > 1e-12 { a % b } else { 0.0 },
                    _ => 0.0,
                });
            }
            ExprValue::Vec(out)
        }
        (ExprValue::Vec(va), ExprValue::Scalar(b)) => {
            ExprValue::Vec(va.into_iter().map(|a| match op {
                Op::Add => a + b,
                Op::Sub => a - b,
                Op::Mul => a * b,
                Op::Div => if b.abs() > 1e-12 { a / b } else { 0.0 },
                Op::Mod => if b.abs() > 1e-12 { a % b } else { 0.0 },
                _ => 0.0,
            }).collect())
        }
        (ExprValue::Scalar(a), ExprValue::Vec(vb)) => {
            ExprValue::Vec(vb.into_iter().map(|b| match op {
                Op::Add => a + b,
                Op::Sub => a - b,
                Op::Mul => a * b,
                Op::Div => if b.abs() > 1e-12 { a / b } else { 0.0 },
                Op::Mod => if b.abs() > 1e-12 { a % b } else { 0.0 },
                _ => 0.0,
            }).collect())
        }
    }
}

fn calc_active_time(ctx: &dyn ExprContext, posterized_fps: Option<f64>) -> f64 {
    let t = ctx.time();
    match posterized_fps {
        Some(fps) if fps > 0.01 => (t * fps).floor() / fps,
        _ => t,
    }
}

fn eval_ast(node: &Expr, ctx: &dyn ExprContext, env: &mut EvalEnv, steps: &mut usize) -> Result<ExprValue, ExprError> {
    *steps += 1;
    if *steps > MAX_AST_STEPS {
        return Err(ExprError::BudgetExceeded);
    }

    match node {
        Expr::Num(n) => Ok(ExprValue::Scalar(*n)),
        Expr::Str(_) => Err(ExprError::BadArgs("string".into(), "Strings only valid as function/layer arguments".into())),
        Expr::Ident(id) => {
            if let Some(v) = env.vars.get(id) {
                return Ok(v.clone());
            }
            match id.as_str() {
                "time" => Ok(ExprValue::Scalar(calc_active_time(ctx, env.posterized_fps))),
                "frame" => Ok(ExprValue::Scalar(ctx.frame())),
                "duration" | "thisComp.duration" => Ok(ExprValue::Scalar(ctx.duration())),
                "width" | "thisComp.width" => Ok(ExprValue::Scalar(ctx.comp_width())),
                "height" | "thisComp.height" => Ok(ExprValue::Scalar(ctx.comp_height())),
                "value" => Ok(ctx.base_value()),
                "index" | "thisLayer.index" => Ok(ExprValue::Scalar(ctx.layer_index())),
                "numKeys" => Ok(ExprValue::Scalar(ctx.num_keys() as f64)),
                "PI" => Ok(ExprValue::Scalar(PI)),
                "true" => Ok(ExprValue::Scalar(1.0)),
                "false" => Ok(ExprValue::Scalar(0.0)),
                _ => Err(ExprError::UnknownIdent(id.clone())),
            }
        }
        Expr::VecLit(items) => {
            let mut v = Vec::with_capacity(items.len());
            for item in items {
                v.push(eval_ast(item, ctx, env, steps)?.as_scalar());
            }
            Ok(ExprValue::Vec(v))
        }
        Expr::Neg(inner) => match eval_ast(inner, ctx, env, steps)? {
            ExprValue::Scalar(x) => Ok(ExprValue::Scalar(-x)),
            ExprValue::Vec(v) => Ok(ExprValue::Vec(v.into_iter().map(|x| -x).collect())),
        },
        Expr::Not(inner) => Ok(ExprValue::Scalar(
            if eval_ast(inner, ctx, env, steps)?.as_scalar() == 0.0 { 1.0 } else { 0.0 },
        )),
        Expr::BinOp(op, l, r) => {
            let lv = eval_ast(l, ctx, env, steps)?;
            let rv = eval_ast(r, ctx, env, steps)?;
            Ok(eval_bin(*op, lv, rv))
        }
        Expr::Ternary(cond, t_br, f_br) => {
            if eval_ast(cond, ctx, env, steps)?.as_scalar() != 0.0 {
                eval_ast(t_br, ctx, env, steps)
            } else {
                eval_ast(f_br, ctx, env, steps)
            }
        }
        Expr::Assign(name, val_expr) => {
            let v = eval_ast(val_expr, ctx, env, steps)?;
            env.vars.insert(name.clone(), v.clone());
            Ok(v)
        }
        Expr::Block(stmts) => {
            let mut last = ExprValue::Scalar(0.0);
            for st in stmts {
                last = eval_ast(st, ctx, env, steps)?;
            }
            Ok(last)
        }
        Expr::Index(base, idx) => {
            let bv = eval_ast(base, ctx, env, steps)?;
            let i = eval_ast(idx, ctx, env, steps)?.as_scalar().max(0.0) as usize;
            Ok(ExprValue::Scalar(match bv {
                ExprValue::Scalar(s) => s,
                ExprValue::Vec(v) => v.get(i).copied().unwrap_or(0.0),
            }))
        }
        Expr::LayerProp(layer, prop) => ctx
            .lookup_layer_prop(layer, prop)
            .ok_or_else(|| ExprError::UnknownIdent(format!("{layer}.{prop}"))),
        Expr::Call(name, args) => {
            if name == "loopOut" || name == "loopIn" {
                let mode = match args.first() {
                    Some(Expr::Str(s)) => s.as_str(),
                    None => "cycle",
                    _ => return Err(ExprError::BadArgs(name.clone(), "Expected string mode".into())),
                };
                let res = if name == "loopOut" { ctx.eval_loop_out(mode) } else { ctx.eval_loop_in(mode) };
                return Ok(res.unwrap_or_else(|| ctx.base_value()));
            }
            let vals: Vec<ExprValue> = args.iter().map(|a| eval_ast(a, ctx, env, steps)).collect::<Result<_, _>>()?;
            let s = |idx: usize| vals.get(idx).map(|v| v.as_scalar()).unwrap_or(0.0);
            match name.as_str() {
                "sin" => Ok(ExprValue::Scalar(s(0).sin())),
                "cos" => Ok(ExprValue::Scalar(s(0).cos())),
                "tan" => Ok(ExprValue::Scalar(s(0).tan())),
                "abs" => Ok(ExprValue::Scalar(s(0).abs())),
                "sqrt" => Ok(ExprValue::Scalar(s(0).max(0.0).sqrt())),
                "exp" => Ok(ExprValue::Scalar(s(0).exp())),
                "log" => Ok(ExprValue::Scalar(s(0).max(1e-12).ln())),
                "floor" => Ok(ExprValue::Scalar(s(0).floor())),
                "ceil" => Ok(ExprValue::Scalar(s(0).ceil())),
                "round" => Ok(ExprValue::Scalar(s(0).round())),
                "degreesToRadians" => Ok(ExprValue::Scalar(s(0).to_radians())),
                "radiansToDegrees" => Ok(ExprValue::Scalar(s(0).to_degrees())),
                "pow" => Ok(ExprValue::Scalar(s(0).powf(s(1)))),
                "min" => Ok(ExprValue::Scalar(vals.iter().map(|v| v.as_scalar()).fold(f64::INFINITY, f64::min))),
                "max" => Ok(ExprValue::Scalar(vals.iter().map(|v| v.as_scalar()).fold(f64::NEG_INFINITY, f64::max))),
                "clamp" => {
                    let lo = s(1).min(s(2));
                    let hi = s(1).max(s(2));
                    match &vals[0] {
                        ExprValue::Scalar(x) => Ok(ExprValue::Scalar(x.clamp(lo, hi))),
                        ExprValue::Vec(vs) => Ok(ExprValue::Vec(vs.iter().map(|x| x.clamp(lo, hi)).collect())),
                    }
                }
                "posterizeTime" => {
                    env.posterized_fps = Some(s(0).max(0.01));
                    Ok(ExprValue::Scalar(0.0))
                }
                "seedRandom" => {
                    env.seed = s(0);
                    env.timeless = s(1) != 0.0;
                    Ok(ExprValue::Scalar(0.0))
                }
                "random" => {
                    let t_part = if env.timeless { 0.0 } else { calc_active_time(ctx, env.posterized_fps) * 31.7 };
                    let r = (hash2d((env.seed * 100.0) as i64, (t_part * 100.0) as i64) + 1.0) * 0.5;
                    if vals.len() >= 2 {
                        Ok(ExprValue::Scalar(s(0) + (s(1) - s(0)) * r))
                    } else if vals.len() == 1 {
                        Ok(ExprValue::Scalar(s(0) * r))
                    } else {
                        Ok(ExprValue::Scalar(r))
                    }
                }
                "gaussRandom" => {
                    let t_part = if env.timeless { 0.0 } else { calc_active_time(ctx, env.posterized_fps) * 31.7 };
                    let mut sum = 0.0;
                    for k in 0..4 {
                        sum += hash2d((env.seed * 100.0) as i64 + k, (t_part * 100.0) as i64 + k * 7);
                    }
                    let g = (sum * 0.25 + 1.0) * 0.5;
                    Ok(ExprValue::Scalar(if vals.len() >= 2 { s(0) + (s(1) - s(0)) * g } else { g }))
                }
                "valueAtTime" => Ok(ctx.value_at_time(s(0)).unwrap_or_else(|| ctx.base_value())),
                "velocityAtTime" => Ok(ctx.velocity_at_time(s(0)).unwrap_or(ExprValue::Scalar(0.0))),
                "speedAtTime" => {
                    let v = ctx.velocity_at_time(s(0)).unwrap_or(ExprValue::Scalar(0.0));
                    Ok(ExprValue::Scalar(match v {
                        ExprValue::Scalar(x) => x.abs(),
                        ExprValue::Vec(vs) => vs.iter().map(|c| c * c).sum::<f64>().sqrt(),
                    }))
                }
                "nearestKey" => Ok(ExprValue::Scalar(ctx.nearest_key_index(s(0)) as f64)),
                "length" => {
                    if vals.len() >= 2 {
                        let d = eval_bin(Op::Sub, vals[0].clone(), vals[1].clone()).as_vec(3);
                        Ok(ExprValue::Scalar((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()))
                    } else {
                        let a = vals.first().cloned().unwrap_or(ExprValue::Scalar(0.0)).as_vec(3);
                        Ok(ExprValue::Scalar((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()))
                    }
                }
                "normalize" => {
                    let a = vals.first().cloned().unwrap_or(ExprValue::Vec(vec![0.0])).as_vec(3);
                    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                    if len > 1e-12 {
                        Ok(ExprValue::Vec(vec![a[0] / len, a[1] / len, a[2] / len]))
                    } else {
                        Ok(ExprValue::Vec(vec![0.0, 0.0, 0.0]))
                    }
                }
                "dot" => {
                    let a = vals.first().cloned().unwrap_or(ExprValue::Scalar(0.0)).as_vec(3);
                    let b = vals.get(1).cloned().unwrap_or(ExprValue::Scalar(0.0)).as_vec(3);
                    Ok(ExprValue::Scalar(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
                }
                "cross" => {
                    let a = vals.first().cloned().unwrap_or(ExprValue::Scalar(0.0)).as_vec(3);
                    let b = vals.get(1).cloned().unwrap_or(ExprValue::Scalar(0.0)).as_vec(3);
                    Ok(ExprValue::Vec(vec![
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ]))
                }
                "lerp" => {
                    let a = vals.get(0).ok_or_else(|| ExprError::BadArgs(name.clone(), "Need 3 args".into()))?;
                    let b = vals.get(1).ok_or_else(|| ExprError::BadArgs(name.clone(), "Need 3 args".into()))?;
                    let t = s(2).clamp(0.0, 1.0);
                    let diff = eval_bin(Op::Sub, b.clone(), a.clone());
                    let scaled = eval_bin(Op::Mul, diff, ExprValue::Scalar(t));
                    Ok(eval_bin(Op::Add, a.clone(), scaled))
                }
                "linear" | "ease" | "easeIn" | "easeOut" => {
                    if vals.len() < 5 {
                        return Err(ExprError::BadArgs(name.clone(), "Need (t, tMin, tMax, v1, v2)".into()));
                    }
                    let t = s(0);
                    let t0 = s(1);
                    let t1 = s(2);
                    let mut u = if (t1 - t0).abs() > 1e-12 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
                    u = match name.as_str() {
                        "ease" => u * u * (3.0 - 2.0 * u),
                        "easeIn" => u * u,
                        "easeOut" => 1.0 - (1.0 - u) * (1.0 - u),
                        _ => u,
                    };
                    let a = &vals[3];
                    let b = &vals[4];
                    let diff = eval_bin(Op::Sub, b.clone(), a.clone());
                    let scaled = eval_bin(Op::Mul, diff, ExprValue::Scalar(u));
                    Ok(eval_bin(Op::Add, a.clone(), scaled))
                }
                "noise" => Ok(ExprValue::Scalar(value_noise_2d(s(0), s(1)))),
                "wiggle" => {
                    let freq = s(0);
                    let amp = s(1);
                    let octaves = if vals.len() >= 3 { (s(2) as usize).clamp(1, 5) } else { 1 };
                    let amp_mult = if vals.len() >= 4 { s(3) } else { 0.5 };
                    let t = if vals.len() >= 5 { s(4) } else { calc_active_time(ctx, env.posterized_fps) };
                    let seed = (ctx.layer_index() + env.seed) * 17.31;
                    let base = ctx.base_value();
                    let sample_wiggle = |axis: usize| -> f64 {
                        let mut total = 0.0;
                        let mut f = freq;
                        let mut a = amp;
                        for oct in 0..octaves {
                            total += value_noise_2d(t * f + seed, (axis as f64) * 31.7 + (oct as f64) * 11.3) * a;
                            f *= 2.0;
                            a *= amp_mult;
                        }
                        total
                    };
                    match base {
                        ExprValue::Scalar(v) => Ok(ExprValue::Scalar(v + sample_wiggle(0))),
                        ExprValue::Vec(vec) => Ok(ExprValue::Vec(
                            vec.into_iter().enumerate().map(|(i, v)| v + sample_wiggle(i)).collect(),
                        )),
                    }
                }
                _ => Err(ExprError::UnknownIdent(name.clone())),
            }
        }
    }
}

pub fn eval_expression(source: &str, ctx: &dyn ExprContext) -> Result<ExprValue, ExprError> {
    EXPR_RECURSION_DEPTH.with(|cell| {
        let d = *cell.borrow();
        if d >= MAX_EXPR_DEPTH {
            return Err(ExprError::CycleDetected);
        }
        *cell.borrow_mut() = d + 1;
        let res = (|| {
            let toks = tokenize(source)?;
            let mut parser = Parser { toks, pos: 0 };
            let ast = parser.parse_program()?;
            let mut env = EvalEnv {
                vars: HashMap::new(),
                seed: ctx.layer_index(),
                timeless: false,
                posterized_fps: None,
            };
            let mut steps = 0;
            eval_ast(&ast, ctx, &mut env, &mut steps)
        })();
        *cell.borrow_mut() = d;
        res
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyCtx;
    impl ExprContext for DummyCtx {
        fn time(&self) -> f64 { 2.0 }
        fn frame(&self) -> f64 { 60.0 }
        fn duration(&self) -> f64 { 10.0 }
        fn comp_width(&self) -> f64 { 1920.0 }
        fn comp_height(&self) -> f64 { 1080.0 }
        fn base_value(&self) -> ExprValue { ExprValue::Vec(vec![100.0, 200.0]) }
        fn layer_index(&self) -> f64 { 1.0 }
        fn lookup_layer_prop(&self, layer: &str, prop: &str) -> Option<ExprValue> {
            if layer == "Ctrl" && prop == "transform/position" {
                Some(ExprValue::Vec(vec![50.0, 75.0]))
            } else {
                None
            }
        }
        fn eval_loop_out(&self, _mode: &str) -> Option<ExprValue> { None }
        fn value_at_time(&self, t: f64) -> Option<ExprValue> { Some(ExprValue::Scalar(t * 25.0)) }
    }

    #[test]
    fn expr_math_and_vector() {
        let v = eval_expression("[thisComp.width / 2, thisComp.height / 2] + [time * 10, -20]", &DummyCtx).unwrap();
        assert_eq!(v, ExprValue::Vec(vec![980.0, 520.0]));

        let w = eval_expression("wiggle(2, 25)", &DummyCtx).unwrap();
        match w {
            ExprValue::Vec(coords) => {
                assert!((coords[0] - 100.0).abs() <= 25.0);
                assert!((coords[1] - 200.0).abs() <= 25.0);
            }
            _ => panic!("expected vector"),
        }

        let linked = eval_expression(r#"thisComp.layer("Ctrl").transform.position[1] * 2"#, &DummyCtx).unwrap();
        assert_eq!(linked.as_scalar(), 150.0);
    }

    #[test]
    fn expr_vars_conditionals_and_time_methods() {
        let prog = "let x = valueAtTime(time - 1.0); if (x > 20) { x * 1e1 } else { 0 }";
        let out = eval_expression(prog, &DummyCtx).unwrap();
        assert_eq!(out.as_scalar(), 250.0);

        let tern = eval_expression("seedRandom(7, 1); (time > 1.5) ? random(10, 20) : 0", &DummyCtx).unwrap();
        assert!((10.0..=20.0).contains(&tern.as_scalar()));
    }
}

