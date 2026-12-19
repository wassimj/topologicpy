// SPDX-License-Identifier: LGPL-3.0-or-later
use pyo3::prelude::*;
use pyo3::types::{PyList,PyTuple};
use pyo3::conversion::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use std::collections::{HashMap,VecDeque};

enum Value { Null, Text(String), Bool(bool), Int(i64), Float(f64), Ref(i64), List(Vec<Value>), Call(String,Vec<Value>) }
struct Parser<'a>{data:&'a [u8],i:usize}
impl<'a> Parser<'a>{
    fn skip(&mut self){while self.i<self.data.len()&&self.data[self.i].is_ascii_whitespace(){self.i+=1}}
    fn peek(&self)->Option<u8>{self.data.get(self.i).copied()}
    fn slice(&self,start:usize)->Option<&str>{std::str::from_utf8(&self.data[start..self.i]).ok()}
    fn list(&mut self,depth:usize,nested:bool)->Option<Vec<Value>>{
        if depth>128{return None}
        self.skip();let mut result=Vec::new();
        if nested&&self.peek()==Some(b')'){self.i+=1;return Some(result)}
        if !nested&&self.peek().is_none(){return Some(result)}
        loop{
            result.push(self.value(depth+1)?);self.skip();
            match self.peek(){
                Some(b',')=>{self.i+=1;self.skip();}
                Some(b')') if nested=>{self.i+=1;return Some(result)}
                None if !nested=>return Some(result),
                _=>return None
            }
        }
    }
    fn value(&mut self,depth:usize)->Option<Value>{
        self.skip();let c=self.peek()?;
        match c{
            b'$'=>{self.i+=1;Some(Value::Null)}
            b'*'=>{self.i+=1;Some(Value::Text("*".into()))}
            b'#'=>{
                self.i+=1;let start=self.i;
                while self.peek().is_some_and(|x|x.is_ascii_digit()){self.i+=1}
                Some(Value::Ref(self.slice(start)?.parse().ok()?))
            }
            b'\''=>{
                self.i+=1;let mut out=Vec::new();
                loop{let c=self.peek()?;self.i+=1;if c==b'\''{if self.peek()==Some(b'\''){self.i+=1;out.push(c)}else{break}}else{out.push(c)}}
                Some(Value::Text(String::from_utf8(out).ok()?))
            }
            b'('=>{self.i+=1;Some(Value::List(self.list(depth,true)?))}
            b'.'=>{
                self.i+=1;let start=self.i;
                while self.peek().is_some_and(|x|x!=b'.'){self.i+=1}
                if self.peek()!=Some(b'.'){return None}
                let token=self.slice(start)?.to_ascii_uppercase();self.i+=1;
                // Python owns IFCLogicalUnknown, and non-standard enums.
                if token.is_empty()||!token.bytes().all(|x|x.is_ascii_alphanumeric()||x==b'_'){return None}
                match token.as_str(){"T"=>Some(Value::Bool(true)),"F"=>Some(Value::Bool(false)),"U"=>None,_=>Some(Value::Text(token))}
            }
            _ if c.is_ascii_alphabetic()||c==b'_'=>{
                let start=self.i;
                while self.peek().is_some_and(|x|x.is_ascii_alphanumeric()||x==b'_'||x==b'-'){self.i+=1}
                let word=self.slice(start)?.to_ascii_uppercase();self.skip();
                if self.peek()==Some(b'('){self.i+=1;Some(Value::Call(word,self.list(depth,true)?))}
                else{Some(Value::Text(word))}
            }
            _=>{
                let start=self.i;
                while self.peek().is_some_and(|x|x!=b','&&x!=b')'){self.i+=1}
                let token=self.slice(start)?.trim();
                if token.is_empty(){return None}
                if token.contains('.')||token.contains('e')||token.contains('E'){
                    let v:f64=token.parse().ok()?;if !v.is_finite(){return None}Some(Value::Float(v))
                }else{Some(Value::Int(token.parse().ok()?))}
            }
        }
    }
}
fn parse(s:&str)->Option<Vec<Value>>{
    // Preserve Python's string escape, Unicode, arbitrary-size integer and
    // malformed-input recovery semantics by deferring unsupported records.
    if !s.is_ascii()||s.as_bytes().iter().any(|&c|c==b'\\'||(c<32&&!matches!(c,b'\t'|b'\n'|b'\r'|b'\x0c'))){return None}
    let mut p=Parser{data:s.as_bytes(),i:0};p.list(0,false)
}
fn py_list(py:Python<'_>,values:Vec<Value>)->PyResult<Py<PyAny>>{
    let objects:Vec<Py<PyAny>>=values.into_iter().map(|v|to_py(py,v)).collect::<PyResult<_>>()?;
    Ok(PyList::new(py,objects)?.into_any().unbind())
}
fn to_py(py:Python<'_>,value:Value)->PyResult<Py<PyAny>>{
    match value{
        Value::Null=>Ok(py.None()),
        Value::Text(s)=>s.into_py_any(py),
        Value::Bool(b)=>b.into_py_any(py),
        Value::Int(i)=>i.into_py_any(py),
        Value::Float(f)=>f.into_py_any(py),
        Value::Ref(i)=>Ok(PyTuple::new(py,["REF".into_py_any(py)?,i.into_py_any(py)?])?.into_any().unbind()),
        Value::List(v)=>py_list(py,v),
        Value::Call(s,v)=>Ok(PyTuple::new(py,["CALL".into_py_any(py)?,s.into_py_any(py)?,py_list(py,v)?])?.into_any().unbind()),
    }
}
#[pyfunction]
pub fn parse_step_args(py:Python<'_>,records:Vec<String>)->PyResult<Vec<Option<Py<PyAny>>>>{
    let parsed=py.allow_threads(move||records.iter().map(|s|parse(s)).collect::<Vec<_>>());
    parsed.into_iter().map(|v|v.map(|v|py_list(py,v)).transpose()).collect()
}
#[pyfunction]
pub fn transform_points(py:Python<'_>,points:Vec<Vec<f64>>,m:Vec<Vec<f64>>,scale:f64)->PyResult<Vec<Vec<f64>>>{
    if m.len()<3||m.iter().take(3).any(|r|r.len()<4)||points.iter().any(|p|p.len()!=3){return Err(PyValueError::new_err("Invalid IFC placement data"))}
    Ok(py.allow_threads(move||points.iter().map(|p|(0..3).map(|i|scale*(m[i][0]*p[0]+m[i][1]*p[1]+m[i][2]*p[2]+m[i][3])).collect()).collect()))
}
#[pyfunction]
pub fn ordered_components(py:Python<'_>,rows:Vec<Vec<usize>>)->PyResult<Vec<Vec<usize>>>{
    let n=rows.len();if rows.iter().flatten().any(|&v|v>=n){return Err(PyValueError::new_err("Invalid IFC component adjacency"))}
    Ok(py.allow_threads(move||{
        let mut seen=vec![false;n];let mut groups=Vec::new();
        for s in 0..n{if seen[s]{continue}seen[s]=true;let mut q=VecDeque::from([s]);let mut g=Vec::new();
            while let Some(i)=q.pop_front(){g.push(i);for &j in &rows[i]{if !seen[j]{seen[j]=true;q.push_back(j)}}}
            g.sort_unstable();groups.push(g);
        }groups
    }))
}
#[pyfunction]
pub fn type_index(py:Python<'_>,types:Vec<String>,ids:Vec<i64>)->PyResult<Vec<(String,Vec<usize>)>>{
    if types.len()!=ids.len(){return Err(PyValueError::new_err("Invalid IFC entity index"))}
    Ok(py.allow_threads(move||{
        let mut groups:Vec<(String,Vec<usize>)>=Vec::new();let mut pos=HashMap::new();
        for (i,t) in types.into_iter().enumerate(){
            let k=*pos.entry(t.clone()).or_insert_with(||{let k=groups.len();groups.push((t,Vec::new()));k});
            groups[k].1.push(i);
        }
        for (_,positions) in &mut groups{positions.sort_by_key(|&i|ids[i]);}
        groups
    }))
}
