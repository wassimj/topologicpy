// Copyright (C) 2026 Wassim Jabi
// SPDX-License-Identifier: LGPL-3.0-or-later
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, VecDeque};
mod graph;
mod ifc;

type Point = [f64; 3];
type GridKey = [i64; 3];
type MeshIndex = (Vec<Point>, Vec<Vec<usize>>);
type RingIndex = (Vec<Point>, Vec<Vec<Vec<usize>>>);
type HopSummary = (f64, usize, Option<f64>);

#[pyfunction(signature = (adjacency, sources, radius, maximum))]
fn hop_summaries(
    py: Python<'_>,
    adjacency: Vec<Vec<usize>>,
    sources: Vec<usize>,
    radius: Option<f64>,
    maximum: bool,
) -> PyResult<Vec<HopSummary>> {
    let n = adjacency.len();
    if adjacency.iter().flatten().any(|&i| i >= n)
        || sources.iter().any(|&i| i >= n)
        || radius.is_some_and(|r| r.is_nan() || r < 0.0)
    {
        return Err(PyValueError::new_err("Invalid compact adjacency, source or radius"));
    }
    Ok(py.allow_threads(move || {
        let mut results = Vec::with_capacity(sources.len());
        let mut dist = vec![usize::MAX; n];
        let mut queue = VecDeque::new();
        for source in sources {
            dist.fill(usize::MAX);
            queue.clear();
            dist[source] = 0;
            queue.push_back(source);
            let mut total = 0.0;
            let mut count = 1;
            let mut max_depth = 0;
            while let Some(u) = queue.pop_front() {
                let d = dist[u] + 1;
                if radius.is_some_and(|r| (d as f64) > r) { continue; }
                for &v in &adjacency[u] {
                    if dist[v] == usize::MAX {
                        dist[v] = d;
                        total += d as f64;
                        count += 1;
                        max_depth = max_depth.max(d);
                        queue.push_back(v);
                    }
                }
            }
            results.push((total, count, maximum.then_some(max_depth as f64)));
        }
        results
    }))
}

// Keep Python's first candidate in lexicographic neighbouring-bucket order.
// Precision-sensitive comparisons return None so the original Python loop
// decides the result, including Python's floating point sum/pow behaviour.
fn weld_impl(polygons: Vec<Vec<Vec<f64>>>) -> Option<MeshIndex> {
    const TOL: f64 = 1e-7;
    let limit = TOL * TOL;
    let mut vertices: Vec<Point> = Vec::new();
    let mut indices = Vec::with_capacity(polygons.len());
    let mut lookup: HashMap<GridKey, Vec<usize>> = HashMap::new();
    for polygon in polygons {
        let mut ids = Vec::with_capacity(polygon.len());
        for p in polygon {
            let point: Point = p.try_into().ok()?;
            let mut key = [0_i64; 3];
            for k in 0..3 {
                let scaled = (point[k] / TOL).floor();
                if !scaled.is_finite() || scaled.abs() >= 9.0e15 {
                    return None;
                }
                key[k] = scaled as i64;
            }
            let mut found = None;
            'bucket: for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        if let Some(candidates) = lookup.get(&[key[0]+x, key[1]+y, key[2]+z]) {
                            for &i in candidates {
                                let delta = [point[0]-vertices[i][0], point[1]-vertices[i][1], point[2]-vertices[i][2]];
                                let d2 = delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2];
                                if (d2-limit).abs() <= limit*1e-12 { return None; }
                                if d2 <= limit {
                                    found = Some(i);
                                    break 'bucket;
                                }
                            }
                        }
                    }
                }
            }
            let i = found.unwrap_or_else(|| {
                let i = vertices.len();
                vertices.push(point);
                lookup.entry(key).or_default().push(i);
                i
            });
            if ids.last() != Some(&i) { ids.push(i); }
        }
        if ids.len() > 1 && ids.first() == ids.last() { ids.pop(); }
        indices.push(ids);
    }
    Some((vertices, indices))
}

#[pyfunction]
fn weld_polygons(py: Python<'_>, polygons: Vec<Vec<Vec<f64>>>) -> Option<(Vec<Vec<f64>>, Vec<Vec<usize>>)> {
    py.allow_threads(move || weld_impl(polygons)).map(|(points, ids)| {
        (points.into_iter().map(|p| p.to_vec()).collect(), ids)
    })
}

fn ring_impl(plan: Vec<Vec<Vec<Vec<f64>>>>) -> Result<RingIndex, &'static str> {
    let mut coords = Vec::new();
    let mut lookup: HashMap<[u64; 3], usize> = HashMap::new();
    let mut faces = Vec::with_capacity(plan.len());
    for face in plan {
        let mut rings = Vec::with_capacity(face.len());
        for ring in face {
            let mut ids = Vec::with_capacity(ring.len());
            for p in ring {
                let point: Point = p.try_into().map_err(|_| "Invalid planned shared vertex")?;
                if !point.iter().all(|x| x.is_finite()) { return Err("Invalid planned shared vertex"); }
                let key = point.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
                let id = *lookup.entry(key).or_insert_with(|| {
                    let id = coords.len(); coords.push(point); id
                });
                ids.push(id);
            }
            rings.push(ids);
        }
        faces.push(rings);
    }
    Ok((coords, faces))
}

#[pyfunction]
fn ring_index(py: Python<'_>, plan: Vec<Vec<Vec<Vec<f64>>>>) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<Vec<usize>>>)> {
    py.allow_threads(move || ring_impl(plan)).map(|(points, ids)| {
        (points.into_iter().map(|p| p.to_vec()).collect(), ids)
    }).map_err(PyValueError::new_err)
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

#[pyfunction]
fn cluster_roots(py: Python<'_>, n: usize, pairs: Vec<Vec<usize>>) -> PyResult<Vec<usize>> {
    if pairs.iter().any(|p| p.len() != 2 || p[0] >= n || p[1] >= n) {
        return Err(PyValueError::new_err("Invalid shared vertex pair"));
    }
    Ok(py.allow_threads(move || {
        let mut parent: Vec<usize> = (0..n).collect();
        for pair in pairs {
            let a = root(&mut parent, pair[0]);
            let b = root(&mut parent, pair[1]);
            if a != b { parent[a.max(b)] = a.min(b); }
        }
        (0..n).map(|i| root(&mut parent, i)).collect()
    }))
}

#[pymodule]
fn topologicpy_rust_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 2)?;
    m.add_function(wrap_pyfunction!(hop_summaries, m)?)?;
    m.add_function(wrap_pyfunction!(weld_polygons, m)?)?;
    m.add_function(wrap_pyfunction!(ring_index, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_roots, m)?)?;
    m.add_function(wrap_pyfunction!(graph::weighted_summaries, m)?)?;
    m.add_function(wrap_pyfunction!(graph::brandes, m)?)?;
    m.add_function(wrap_pyfunction!(graph::route_tree, m)?)?;
    m.add_function(wrap_pyfunction!(graph::bfs, m)?)?;
    m.add_function(wrap_pyfunction!(graph::components, m)?)?;
    m.add_function(wrap_pyfunction!(graph::clustering, m)?)?;
    m.add_function(wrap_pyfunction!(graph::mst, m)?)?;
    m.add_function(wrap_pyfunction!(graph::eigenvector, m)?)?;
    m.add_function(wrap_pyfunction!(graph::pagerank, m)?)?;
    m.add_function(wrap_pyfunction!(graph::accessibility, m)?)?;
    m.add_function(wrap_pyfunction!(ifc::parse_step_args, m)?)?;
    m.add_function(wrap_pyfunction!(ifc::transform_points, m)?)?;
    m.add_function(wrap_pyfunction!(ifc::ordered_components, m)?)?;
    m.add_function(wrap_pyfunction!(ifc::type_index, m)?)?;
    m.add_function(wrap_pyfunction!(graph::shortest_path, m)?)?;
    m.add_function(wrap_pyfunction!(graph::traversal, m)?)?;
    m.add_function(wrap_pyfunction!(graph::angular_exact, m)?)?;
    m.add_function(wrap_pyfunction!(graph::low_link, m)?)?;
    m.add_function(wrap_pyfunction!(graph::flow, m)?)?;
    m.add_function(wrap_pyfunction!(graph::search_dijkstra, m)?)?;
    Ok(())
}
