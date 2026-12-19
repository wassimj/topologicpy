// SPDX-License-Identifier: LGPL-3.0-or-later
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque, HashSet, BTreeMap};

#[derive(Clone, Copy)]
struct Entry(f64, usize, usize);
impl PartialEq for Entry { fn eq(&self, b: &Self)->bool {self.cmp(b)==Ordering::Equal} }
impl Eq for Entry {}
impl PartialOrd for Entry { fn partial_cmp(&self,b:&Self)->Option<Ordering>{Some(self.cmp(b))} }
impl Ord for Entry {
    fn cmp(&self,b:&Self)->Ordering {
        // Python heapq order (cost, hops, compact vertex). Canonicalize signed zero.
        let a0 = if self.0==0.0 {0.0} else {self.0};
        let b0 = if b.0==0.0 {0.0} else {b.0};
        b0.total_cmp(&a0).then_with(||b.1.cmp(&self.1)).then_with(||b.2.cmp(&self.2))
    }
}
type Weighted = Vec<Vec<(usize,f64)>>;
type EdgeRows = Vec<Vec<(usize,f64,usize)>>;
fn valid(rows:&Weighted)->bool {
    rows.iter().flatten().all(|&(v,w)|v<rows.len() && w.is_finite() && w>=0.0)
}
fn err()->PyErr { PyValueError::new_err("Invalid compact graph input") }

#[pyfunction(signature=(rows,sources,radius,maximum))]
pub fn weighted_summaries(py:Python<'_>,rows:Weighted,sources:Vec<usize>,radius:Option<f64>,maximum:bool)
 ->PyResult<Vec<(f64,usize,Option<f64>)>> {
    let n=rows.len();
    if !valid(&rows)||sources.iter().any(|&s|s>=n)||radius.is_some_and(|r|r.is_nan()||r<0.0){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut out=Vec::with_capacity(sources.len());
        for s in sources {
            let mut dist=vec![f64::INFINITY;n]; dist[s]=0.0;
            let mut heap=BinaryHeap::from([Entry(0.0,0,s)]);
            while let Some(Entry(d,_,u))=heap.pop(){
                if d>dist[u]{continue}
                for &(v,w) in &rows[u]{
                    let nd=d+w;
                    if radius.is_some_and(|r|nd>r){continue}
                    if nd<dist[v]{dist[v]=nd;heap.push(Entry(nd,0,v))}
                }
            }
            let(mut total,mut count,mut high)=(0.0,0,0.0_f64);
            for d in dist {if d.is_finite(){total+=d;count+=1;high=high.max(d)}}
            out.push((total,count,maximum.then_some(high)));
        } out
    }))
}

#[pyfunction(signature=(rows,edges,weighted,directed,radius))]
pub fn brandes(py:Python<'_>,rows:EdgeRows,edges:usize,weighted:bool,directed:bool,radius:Option<f64>)
 ->PyResult<(Vec<f64>,Vec<f64>,Vec<(f64,usize,f64)>)>{
    let n=rows.len();
    if rows.iter().flatten().any(|&(v,w,e)|v>=n||e>=edges||!w.is_finite()||w<0.0)
        ||radius.is_some_and(|r|r.is_nan()||r<0.0){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut cbv=vec![0.0;n];let mut cbe=vec![0.0;edges];let mut summaries=Vec::new();
        let hop_tie=rows.iter().flatten().any(|&(_,w,_)|w==0.0);
        const EPS:f64=1e-12;
        for source in 0..n {
            let mut pred=vec![Vec::<(usize,usize)>::new();n];
            let mut sigma=vec![0.0;n];sigma[source]=1.0;
            let mut order=Vec::with_capacity(n);
            if !weighted{
                let mut dist=vec![usize::MAX;n];dist[source]=0;
                let(mut total,mut reached,mut max_depth)=(0.0,1,0.0);
                order.push(source);let mut i=0;
                while i<order.len(){
                    let v=order[i];i+=1;let depth=dist[v]+1;
                    if radius.is_some_and(|r|depth as f64>r){continue}
                    for &(w,_,e) in &rows[v]{
                        if dist[w]==usize::MAX {dist[w]=depth;order.push(w);total+=depth as f64;reached+=1;max_depth=depth as f64;}
                        if dist[w]==depth {let paths=sigma[v];sigma[w]+=paths;pred[w].push((v,e))}
                    }
                }
                summaries.push((total,reached,max_depth));
            }else{
                let mut dist=vec![f64::INFINITY;n];let mut hops=vec![usize::MAX;n];let mut settled=vec![false;n];
                dist[source]=0.0;hops[source]=0;
                let mut heap=BinaryHeap::from([Entry(0.0,0,source)]);
                while let Some(Entry(cost,count,v))=heap.pop(){
                    if settled[v]||cost>dist[v]+EPS||(hop_tie&&count!=hops[v]){continue}
                    settled[v]=true;order.push(v);
                    for &(w,weight,e) in &rows[v]{
                        let candidate=cost+weight;let ch=count+1;
                        if radius.is_some_and(|r|candidate>r){continue}
                        let equal_cost=(candidate-dist[w]).abs()<=EPS;
                        let better=candidate<dist[w]-EPS||(hop_tie&&equal_cost&&ch<hops[w]);
                        let equal=equal_cost&&(!hop_tie||ch==hops[w]);
                        if better{
                            dist[w]=candidate;hops[w]=ch;sigma[w]=sigma[v];
                            pred[w].clear();pred[w].push((v,e));
                            heap.push(Entry(candidate,if hop_tie{ch}else{0},w));
                        }else if equal&&!settled[w]{let paths=sigma[v];sigma[w]+=paths;pred[w].push((v,e));}
                    }
                }
            }
            let mut delta=vec![0.0;n];
            while let Some(w)=order.pop(){
                for &(v,e) in &pred[w]{
                    let c=if sigma[w]!=0.0{(sigma[v]/sigma[w])*(1.0+delta[w])}else{0.0};
                    cbe[e]+=c;delta[v]+=c;
                }
                if w!=source{cbv[w]+=delta[w]}
            }
        }
        if !directed{for v in cbv.iter_mut().chain(cbe.iter_mut()){*v/=2.0}}
        (cbv,cbe,summaries)
    }))
}

// Exact shortest-tree cost association and minimum-hop tie break. Caller
// supplies sorted stable indices, eligible arcs, and per-destination costs.
#[pyfunction]
pub fn route_tree(py:Python<'_>, rows:EdgeRows, vertex_costs:Vec<f64>,source:usize)
 ->PyResult<(Vec<f64>,Vec<i64>,Vec<Option<usize>>,Vec<Option<usize>>)>{
    let n=rows.len();
    if source>=n||vertex_costs.len()!=n||vertex_costs.iter().any(|&x|!x.is_finite()||x<0.0)
        ||rows.iter().flatten().any(|&(v,w,_)|v>=n||!w.is_finite()||w<0.0){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut dist=vec![f64::INFINITY;n];let mut hops=vec![usize::MAX;n];
        let mut parent=vec![None;n];let mut edge=vec![None;n];
        dist[source]=0.0;hops[source]=0;
        let mut heap=BinaryHeap::from([Entry(0.0,0,source)]);
        while let Some(Entry(cost,count,u))=heap.pop(){
            if cost!=dist[u]{continue}
            for &(v,w,e) in &rows[u]{
                let nd=cost+w+vertex_costs[v];let nh=count+1;
                if nd<dist[v]||(nd==dist[v]&&nh<hops[v]){
                    dist[v]=nd;hops[v]=nh;parent[v]=Some(u);edge[v]=Some(e);
                    heap.push(Entry(nd,nh,v));
                }
            }
        }
        let h=hops.iter().map(|&h|if h==usize::MAX{-1}else{h as i64}).collect();
        for (i,d) in dist.iter_mut().enumerate(){if hops[i]==usize::MAX{*d=-1.0}}
        (dist,h,parent,edge)
    }))
}

#[pyfunction]
pub fn bfs(py:Python<'_>,rows:Vec<Vec<usize>>,source:usize)->PyResult<(Vec<i64>,Vec<i64>)>{
    let n=rows.len();if source>=n||rows.iter().flatten().any(|&v|v>=n){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut d=vec![-1;n];let mut p=vec![-1;n];let mut q=VecDeque::from([source]);d[source]=0;
        while let Some(u)=q.pop_front(){for &v in &rows[u]{if d[v]<0{d[v]=d[u]+1;p[v]=u as i64;q.push_back(v)}}}
        (d,p)
    }))
}

#[pyfunction]
pub fn components(py:Python<'_>,rows:Vec<Vec<usize>>)->PyResult<Vec<Vec<usize>>>{
    let n=rows.len();if rows.iter().flatten().any(|&v|v>=n){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut seen=vec![false;n];let mut groups=Vec::new();
        for s in 0..n{if seen[s]{continue}seen[s]=true;let mut q=VecDeque::from([s]);let mut group=Vec::new();
            while let Some(u)=q.pop_front(){group.push(u);for &v in &rows[u]{if !seen[v]{seen[v]=true;q.push_back(v)}}}
            groups.push(group);
        } groups
    }))
}

#[pyfunction]
pub fn clustering(py:Python<'_>,rows:Vec<Vec<usize>>)->PyResult<Vec<(usize,usize)>>{
    let n=rows.len();if rows.iter().flatten().any(|&v|v>=n){return Err(err())}
    Ok(py.allow_threads(move||{
        let sets:Vec<HashSet<usize>>=rows.iter().map(|r|r.iter().copied().collect()).collect();
        rows.iter().map(|r|{let mut links=0;for (i,&a) in r.iter().enumerate(){for b in &r[i+1..]{if sets[a].contains(b){links+=1}}}(r.len(),links)}).collect()
    }))
}

#[pyfunction]
pub fn mst(py:Python<'_>,n:usize,mut edges:Vec<(usize,usize,f64,usize)>)->PyResult<Vec<usize>>{
    if edges.iter().any(|&(u,v,w,_)|u>=n||v>=n||!w.is_finite()){return Err(err())}
    Ok(py.allow_threads(move||{
        edges.sort_by(|a,b|a.2.partial_cmp(&b.2).unwrap().then_with(||a.3.cmp(&b.3)));
        let mut parent:Vec<usize>=(0..n).collect();let mut output=Vec::new();
        for (u,v,_,i) in edges{let a=super::root(&mut parent,u);let b=super::root(&mut parent,v);
            if a!=b{parent[a.max(b)]=a.min(b);output.push(i)}}
        output
    }))
}

#[pyfunction]
pub fn eigenvector(py:Python<'_>,rows:Vec<Vec<usize>>,iterations:usize,tolerance:f64)->PyResult<Vec<f64>>{
    let n=rows.len();if n==0{return Ok(vec![])}if rows.iter().flatten().any(|&v|v>=n){return Err(err())}
    Ok(py.allow_threads(move||{
        let uniform=1.0/(n as f64).sqrt();let mut x=vec![uniform;n];
        for _ in 0..iterations.max(1){let mut next=x.clone();for (u,r) in rows.iter().enumerate(){for &v in r{next[v]+=x[u]}}
            let norm=next.iter().map(|v|v*v).sum::<f64>().sqrt();
            if norm>0.0{for v in &mut next{*v/=norm}}else{next.fill(uniform)}
            let diff=next.iter().zip(&x).map(|(a,b)|(a-b)*(a-b)).sum::<f64>().sqrt();x=next;if diff<=tolerance{break}}
        x
    }))
}

#[pyfunction]
pub fn pagerank(py:Python<'_>,rows:Vec<Vec<usize>>,counts:Vec<usize>,damping:f64,iterations:usize,tolerance:f64)->PyResult<Vec<f64>>{
    let n=rows.len();if n==0{return Ok(vec![])}
    if counts.len()!=n||rows.iter().flatten().any(|&v|v>=n)||rows.iter().zip(&counts).any(|(r,&c)|!r.is_empty()&&c==0){return Err(err())}
    Ok(py.allow_threads(move||{
        let mut x=vec![1.0/n as f64;n];let base=(1.0-damping)/n as f64;
        for _ in 0..iterations.max(1){
            let mut next=vec![base;n];let mut dangling=0.0;
            for (u,r) in rows.iter().enumerate(){if counts[u]==0{dangling+=x[u];continue}let c=damping*x[u]/counts[u] as f64;for &v in r{next[v]+=c}}
            let c=damping*dangling/n as f64;for v in &mut next{*v+=c}
            let diff=next.iter().zip(&x).map(|(a,b)|(a-b).abs()).sum::<f64>();x=next;if diff<=tolerance{break}
        } x
    }))
}

#[pyfunction]
pub fn accessibility(py:Python<'_>,rows:Weighted,step:usize)->PyResult<Vec<Vec<f64>>>{
    let n=rows.len();if !valid(&rows){return Err(err())}
    Ok(py.allow_threads(move||{
        // One source at a time; no intermediate dense n-by-n matrix.
        (0..n).map(|s|{
            let mut current=BTreeMap::from([(s,1.0)]);
            for _ in 0..step{
                let mut next=BTreeMap::new();
                for (u,p) in current{for &(v,w) in &rows[u]{*next.entry(v).or_insert(0.0)+=p*w}}
                current=next;
            } current.into_values().filter(|&p|p>0.0).collect()
        }).collect()
    }))
}

#[derive(Clone,Copy)]
struct PathEntry(f64,f64,usize);
impl PartialEq for PathEntry{fn eq(&self,b:&Self)->bool{self.cmp(b)==Ordering::Equal}}
impl Eq for PathEntry{}
impl PartialOrd for PathEntry{fn partial_cmp(&self,b:&Self)->Option<Ordering>{Some(self.cmp(b))}}
impl Ord for PathEntry{
 fn cmp(&self,b:&Self)->Ordering{
  fn z(x:f64)->f64{if x==0.0{0.0}else{x}}
  z(b.0).total_cmp(&z(self.0)).then_with(||z(b.1).total_cmp(&z(self.1))).then_with(||b.2.cmp(&self.2))
 }
}
#[pyfunction]
pub fn shortest_path(py:Python<'_>,rows:EdgeRows,vertex_costs:Vec<f64>,heuristic:Vec<f64>,source:usize,target:usize)
 ->PyResult<Option<(Vec<usize>,Vec<usize>,f64)>>{
 let n=rows.len();
 if source>=n||target>=n||vertex_costs.len()!=n||heuristic.len()!=n
 ||vertex_costs.iter().chain(&heuristic).any(|&x|!x.is_finite()||x<0.0)
 ||rows.iter().flatten().any(|&(v,w,_)|v>=n||!w.is_finite()||w<0.0){return Err(err())}
 Ok(py.allow_threads(move||{
  let mut dist=vec![f64::INFINITY;n];let mut parents=vec![None;n];
  dist[source]=0.0;let mut heap=BinaryHeap::from([PathEntry(heuristic[source],0.0,source)]);
  while let Some(PathEntry(_,cost,u))=heap.pop(){
   if cost!=dist[u]{continue}
   if u==target{
    let mut path=vec![u];let mut edges=Vec::new();let mut v=u;
    while v!=source{let (p,e)=parents[v]?;path.push(p);edges.push(e);v=p;}
    path.reverse();edges.reverse();return Some((path,edges,cost))
   }
   for &(v,w,e) in &rows[u]{
    let nd=cost+w+vertex_costs[v];if nd<dist[v]{dist[v]=nd;parents[v]=Some((u,e));heap.push(PathEntry(nd+heuristic[v],nd,v))}
   }
  }None
 }))
}
#[pyfunction]
pub fn traversal(py:Python<'_>,rows:Vec<Vec<usize>>,source:usize,depth_first:bool)->PyResult<Vec<usize>>{
 let n=rows.len();if source>=n||rows.iter().flatten().any(|&v|v>=n){return Err(err())}
 Ok(py.allow_threads(move||{
  let mut seen=vec![false;n];let mut q=VecDeque::from([source]);let mut order=Vec::new();
  if depth_first{
   while let Some(u)=q.pop_back(){if seen[u]{continue}seen[u]=true;order.push(u);for &v in rows[u].iter().rev(){if !seen[v]{q.push_back(v)}}}
  }else{
   seen[source]=true;while let Some(u)=q.pop_front(){order.push(u);for &v in &rows[u]{if !seen[v]{seen[v]=true;q.push_back(v)}}}
  }order
 }))
}

#[pyfunction(signature=(state_segments,starts,rows,weights,radius,choice,length_weighted))]
pub fn angular_exact(py:Python<'_>,state_segments:Vec<usize>,starts:Vec<Vec<usize>>,rows:Weighted,
 weights:Vec<f64>,radius:Option<f64>,choice:bool,length_weighted:bool)
 ->PyResult<(Vec<f64>,Vec<f64>,Vec<usize>,Vec<f64>)>{
 let n=starts.len();let size=rows.len();
 if !valid(&rows)||weights.len()!=n||state_segments.len()!=size||state_segments.iter().any(|&s|s>=n)
 ||starts.iter().flatten().any(|&s|s>=size)||weights.iter().any(|&w|!w.is_finite()||w<0.0)
 ||radius.is_some_and(|r|r.is_nan()||r<0.0){return Err(err())}
 Ok(py.allow_threads(move||{
  let(mut values,mut depths,mut counts,mut masses)=(vec![0.0;n],vec![0.0;n],vec![0;n],vec![0.0;n]);
  let hop_tie=rows.iter().flatten().any(|&(_,w)|w==0.0);const EPS:f64=1e-12;
  for source in 0..n{
   let mut dist=vec![f64::INFINITY;size];let mut hops=vec![usize::MAX;size];
   let mut sigma=vec![0.0;size];let mut pred=vec![Vec::<usize>::new();size];
   let mut settled=vec![false;size];let mut order=Vec::new();let mut heap=BinaryHeap::new();
   for &s in &starts[source]{dist[s]=0.0;hops[s]=0;sigma[s]=1.0;heap.push(Entry(0.0,0,s))}
   while let Some(Entry(cost,count,v))=heap.pop(){
    if settled[v]||cost>dist[v]+EPS||(hop_tie&&count!=hops[v]){continue}
    settled[v]=true;order.push(v);
    for &(w,weight) in &rows[v]{
     let candidate=cost+weight;let nh=count+1;
     if radius.is_some_and(|r|candidate>r){continue}
     let equal=(candidate-dist[w]).abs()<=EPS;
     if candidate<dist[w]-EPS||(hop_tie&&equal&&nh<hops[w]){
      dist[w]=candidate;hops[w]=nh;sigma[w]=sigma[v];pred[w].clear();pred[w].push(v);heap.push(Entry(candidate,if hop_tie{nh}else{0},w));
     }else if equal&&(!hop_tie||nh==hops[w])&&!settled[w]{let p=sigma[v];sigma[w]+=p;pred[w].push(v)}
    }
   }
   let mut demand=vec![0.0;size];let mut mass=weights[source];let mut total=0.0;let mut reached=0;
   for target in 0..n{
    if target==source||starts[target].is_empty(){continue}
    let best=starts[target].iter().map(|&s|dist[s]).fold(f64::INFINITY,f64::min);
    if !best.is_finite(){continue}
    reached+=1;total+=best*weights[target];mass+=weights[target];
    if choice{
     let mut terminal:Vec<usize>=starts[target].iter().copied().filter(|&s|(dist[s]-best).abs()<=EPS).collect();
     if hop_tie{let h=terminal.iter().map(|&s|hops[s]).min().unwrap_or(usize::MAX);terminal.retain(|&s|hops[s]==h)}
     let count=terminal.iter().map(|&s|sigma[s]).sum::<f64>();
     for s in terminal{demand[s]=weights[source]*weights[target]*sigma[s]/count}
     if length_weighted{let p=weights[source]*weights[target]/2.0;values[source]+=p;values[target]+=p}
    }
   }
   depths[source]=total;counts[source]=reached;masses[source]=mass;
   if choice{
    let mut delta=vec![0.0;size];for w in order.into_iter().rev(){
     for &v in &pred[w]{let c=sigma[v]/sigma[w]*(demand[w]+delta[w]);delta[v]+=c}
     if state_segments[w]!=source{values[state_segments[w]]+=delta[w]}
    }
   }
  } (values,depths,counts,masses)
 }))
}

#[pyfunction]
pub fn low_link(py:Python<'_>,n:usize,edges:Vec<(usize,usize,usize)>)->PyResult<(Vec<usize>,Vec<usize>,Vec<Vec<usize>>)>{
 if edges.iter().any(|&(u,v,_)|u>=n||v>=n){return Err(err())}
 Ok(py.allow_threads(move||{
  let mut adj=vec![Vec::new();n];let mut endpoints=std::collections::HashMap::new();
  for (u,v,e) in edges{if u==v{continue}adj[u].push((v,e));adj[v].push((u,e));endpoints.insert(e,(u,v));}
  let mut discovery=vec![usize::MAX;n];let mut low=vec![usize::MAX;n];
  let mut parent:Vec<Option<usize>>=vec![None;n];let mut parent_edge:Vec<Option<usize>>=vec![None;n];let mut children=vec![0;n];let mut cuts=vec![false;n];
  let mut bridges=Vec::new();let mut blocks=Vec::new();let mut edge_stack=Vec::new();let mut time=0;
  fn pop_block(stack:&mut Vec<usize>, endpoints:&std::collections::HashMap<usize,(usize,usize)>,stop:Option<usize>)->Vec<usize>{
   let mut members=Vec::new();while let Some(e)=stack.pop(){let(u,v)=endpoints[&e];members.push(u);members.push(v);if Some(e)==stop{break}}
   members.sort_unstable();members.dedup();members
  }
  for root in 0..n{
   if discovery[root]!=usize::MAX{continue}
   discovery[root]=time;low[root]=time;time+=1;
   if adj[root].is_empty(){blocks.push(vec![root]);continue}
   let mut stack=vec![(root,0)];
   while let Some(&(u,i))=stack.last(){
    if i==adj[u].len(){
     stack.pop();
     if let Some(p)=parent[u]{
      let e=parent_edge[u].unwrap();low[p]=low[p].min(low[u]);
      if low[u]>discovery[p]{bridges.push(e)}
      if low[u]>=discovery[p]{if parent[p].is_some()||children[p]>1{cuts[p]=true}
       let b=pop_block(&mut edge_stack,&endpoints,Some(e));if !b.is_empty(){blocks.push(b)}
      }
     }continue
    }
    stack.last_mut().unwrap().1+=1;
    let(v,e)=adj[u][i];if Some(e)==parent_edge[u]{continue}
    if discovery[v]==usize::MAX{parent[v]=Some(u);parent_edge[v]=Some(e);children[u]+=1;discovery[v]=time;low[v]=time;time+=1;edge_stack.push(e);stack.push((v,0))}
    else if discovery[v]<discovery[u]{low[u]=low[u].min(discovery[v]);edge_stack.push(e)}
   }
   if !edge_stack.is_empty(){let b=pop_block(&mut edge_stack,&endpoints,None);if !b.is_empty(){blocks.push(b)}}
  }
  blocks.sort_by(|a,b|a[0].cmp(&b[0]).then_with(||a.len().cmp(&b.len())).then_with(||a.cmp(b)));blocks.dedup();
  (bridges,cuts.iter().enumerate().filter_map(|(i,&v)|v.then_some(i)).collect(),blocks)
 }))
}

// Preserve original residual arc order, metadata indices and augmentation order.
#[pyfunction]
pub fn flow(py:Python<'_>,n:usize,arcs:Vec<(usize,usize,usize,f64,f64)>,source:usize,sink:usize,limit:f64,tol:f64,min_cost:bool)
 ->PyResult<(f64,usize,Vec<f64>,Vec<f64>)>{
 if source>=n||sink>=n||source==sink||arcs.iter().any(|&(u,v,r,c,w)|u>=n||v>=n||r>=arcs.len()||!c.is_finite()||c<0.0||!w.is_finite()){return Err(err())}
 Ok(py.allow_threads(move||{
  let mut adj=vec![Vec::new();n];let mut caps=Vec::new();
  for (i,&(u,_,_,c,_)) in arcs.iter().enumerate(){adj[u].push(i);caps.push(c)}
  let mut value=0.0;let mut augmentations=0;let mut potential=vec![0.0;n];
  while if min_cost{value+tol<limit}else{value<limit-tol}{
   let mut parent=vec![None;n];
   if min_cost{
    let mut dist=vec![f64::INFINITY;n];dist[source]=0.0;
    let mut serial=0;let mut heap=BinaryHeap::from([Entry(0.0,serial,source)]);
    while let Some(Entry(d,_,u))=heap.pop(){
     if d>dist[u]+tol{continue}
     for &i in &adj[u]{
      if caps[i]<=tol{continue}
      let(_,v,_,_,w)=arcs[i];let mut reduced=w+potential[u]-potential[v];
      if reduced<0.0&&reduced>=-tol{reduced=0.0}
      if reduced< -tol{continue}
      let nd=d+reduced;if nd+tol<dist[v]{dist[v]=nd;parent[v]=Some(i);serial+=1;heap.push(Entry(nd,serial,v))}
     }
    }
    if !dist[sink].is_finite(){break}
    for i in 0..n{if dist[i].is_finite(){potential[i]+=dist[i]}}
   }else{
    let mut seen=vec![false;n];seen[source]=true;let mut q=VecDeque::from([source]);
    while let Some(u)=q.pop_front(){
     if seen[sink]{break}
     for &i in &adj[u]{if caps[i]<=tol{continue}let v=arcs[i].1;if seen[v]{continue}
      seen[v]=true;parent[v]=Some(i);if v==sink{break}q.push_back(v);}
    }
    if !seen[sink]{break}
   }
   let mut path=Vec::new();let mut u=sink;
   while u!=source{if let Some(i)=parent[u]{path.push(i);u=arcs[i].0;}else{path.clear();break}}
   if path.is_empty(){break}
   let mut increment=path.iter().map(|&i|caps[i]).fold(f64::INFINITY,f64::min);
   if limit.is_finite(){increment=increment.min(limit-value)}
   if !increment.is_finite()||increment<=tol{break}
   if min_cost{path.reverse()}
   for i in path{caps[i]-=increment;caps[arcs[i].2]+=increment;if caps[i].abs()<=tol{caps[i]=0.0}}
   let next=value+increment;augmentations+=1;
   if next==value{break}value=next;
  }(value,augmentations,caps,potential)
 }))
}

#[pyfunction(signature=(rows,source,target))]
pub fn search_dijkstra(py:Python<'_>,rows:EdgeRows,source:usize,target:Option<usize>)
 ->PyResult<(Option<(Vec<usize>,Vec<usize>,f64)>,Vec<(usize,f64)>)>{
 let n=rows.len();
 if source>=n||target.is_some_and(|t|t>=n)||rows.iter().flatten().any(|&(v,w,_)|v>=n||!w.is_finite()||w<0.0){return Err(err())}
 Ok(py.allow_threads(move||{
  let mut d=vec![f64::INFINITY;n];d[source]=0.0;
  let mut discovered=vec![source];let mut p=vec![None;n];let mut heap=BinaryHeap::from([Entry(0.0,0,source)]);
  while let Some(Entry(cost,_,u))=heap.pop(){
   if cost!=d[u]{continue}
   if target==Some(u){
    let mut path=vec![u];let mut edges=Vec::new();let mut v=u;
    while v!=source{if let Some((parent,edge))=p[v]{path.push(parent);edges.push(edge);v=parent}else{return (None,vec![])}}
    path.reverse();edges.reverse();return (Some((path,edges,cost)),vec![])
   }
   for &(v,w,e) in &rows[u]{let nd=cost+w;if nd<d[v]{if !d[v].is_finite(){discovered.push(v)}d[v]=nd;p[v]=Some((u,e));heap.push(Entry(nd,0,v))}}
  }
  (None,discovered.into_iter().map(|i|(i,d[i])).collect())
 }))
}
