//! kd-tree nearest-neighbor search over triangle cones (`clusterizer.cpp`
//! internals, used by `meshopt_buildMeshletsFlex`).

use super::meshlets::{Cone, MESHLET_MAX_TREE_DEPTH};

/// Upstream `KDNode`: a union of `split`/`index` plus `axis : 2` and
/// `children : 30` bit-fields, which keeps the node at 8 bytes.
#[derive(Clone, Copy)]
pub(crate) struct KDNode {
    // split bits for branches, point index for leaves (upstream union)
    word: u32,
    // leaves: axis = 3, children = number of points including this one
    // branches: axis != 3, left subtree = skip 1, right subtree = skip 1+children
    // axis in the low 2 bits, children in the upper 30 (upstream bit-fields)
    packed: u32,
}

impl KDNode {
    const LEAF: u32 = 3;

    pub fn zero() -> KDNode {
        KDNode { word: 0, packed: 0 }
    }

    // Upstream: `node.index = ..; node.axis = 3; node.children = ..`
    fn leaf(index: u32, children: u32) -> KDNode {
        let mut node = KDNode {
            word: index,
            packed: Self::LEAF,
        };
        node.set_children(children);
        node
    }

    // Upstream: `node.split = ..; node.axis = ..`
    fn branch(split: f32, axis: u32) -> KDNode {
        KDNode {
            word: split.to_bits(),
            packed: axis,
        }
    }

    fn index(&self) -> u32 {
        self.word
    }

    fn split(&self) -> f32 {
        f32::from_bits(self.word)
    }

    fn axis(&self) -> u32 {
        self.packed & 0b11
    }

    fn children(&self) -> u32 {
        self.packed >> 2
    }

    // like the upstream bit-field, the store keeps axis and truncates children to 30 bits
    fn set_children(&mut self, children: u32) {
        self.packed = self.axis() | (children & 0x3fff_ffff) << 2;
    }
}

fn kdtree_partition(indices: &mut [u32], points: &[Cone], axis: usize, pivot: f32) -> usize {
    let mut m = 0usize;

    // invariant: elements in range [0, m) are < pivot, elements in range [m, i) are >= pivot
    for i in 0..indices.len() {
        let v = cone_coord(&points[indices[i] as usize], axis);

        // swap(m, i) unconditionally
        indices.swap(m, i);

        // when v >= pivot, we swap i with m without advancing it, preserving invariants
        m += usize::from(v < pivot);
    }

    m
}

fn cone_coord(point: &Cone, axis: usize) -> f32 {
    match axis {
        0 => point.px,
        1 => point.py,
        _ => point.pz,
    }
}

fn kdtree_build_leaf(offset: usize, nodes: &mut [KDNode], indices: &[u32], count: usize) -> usize {
    debug_assert!(offset + count <= nodes.len());

    nodes[offset] = KDNode::leaf(indices[0], count as u32);

    // all remaining points are stored in nodes immediately following the leaf
    for i in 1..count {
        // bogus value to prevent misuse
        nodes[offset + i] = KDNode::leaf(indices[i], 0x3fff_ffff);
    }

    offset + count
}

pub(crate) fn kdtree_build(
    offset: usize,
    nodes: &mut [KDNode],
    points: &[Cone],
    indices: &mut [u32],
    count: usize,
    leaf_size: usize,
    depth: i32,
) -> usize {
    debug_assert!(count > 0);
    debug_assert!(offset < nodes.len());

    if count <= leaf_size {
        return kdtree_build_leaf(offset, nodes, indices, count);
    }

    let mut mean = [0.0f32; 3];
    let mut vars = [0.0f32; 3];
    let mut runc = 1.0f32;
    let mut runs = 1.0f32;

    // gather statistics on the points in the subtree using Welford's algorithm
    for i in 0..count {
        let point = &points[indices[i] as usize];

        for k in 0..3 {
            let pk = cone_coord(point, k);
            let delta = pk - mean[k];
            mean[k] += delta * runs;
            vars[k] += delta * (pk - mean[k]);
        }

        runc += 1.0;
        runs = 1.0 / runc;
    }

    // split axis is one where the variance is largest
    let axis = if vars[0] >= vars[1] && vars[0] >= vars[2] {
        0
    } else if vars[1] >= vars[2] {
        1
    } else {
        2
    };

    let split = mean[axis];
    let middle = kdtree_partition(indices, points, axis, split);

    // when the partition is degenerate simply consolidate the points into a single node
    // this also ensures recursion depth is bounded on pathological inputs
    if middle <= leaf_size / 2 || middle >= count - leaf_size / 2 || depth >= MESHLET_MAX_TREE_DEPTH
    {
        return kdtree_build_leaf(offset, nodes, indices, count);
    }

    nodes[offset] = KDNode::branch(split, axis as u32);

    // left subtree is right after our node
    let next_offset = kdtree_build(
        offset + 1,
        nodes,
        points,
        &mut indices[..middle],
        middle,
        leaf_size,
        depth + 1,
    );

    // distance to the right subtree is represented explicitly
    debug_assert!(next_offset - offset > 1);
    nodes[offset].set_children((next_offset - offset - 1) as u32);

    kdtree_build(
        next_offset,
        nodes,
        points,
        &mut indices[middle..],
        count - middle,
        leaf_size,
        depth + 1,
    )
}

pub(crate) fn kdtree_nearest(
    nodes: &mut [KDNode],
    root: usize,
    points: &[Cone],
    emitted_flags: &[u8],
    position: [f32; 3],
    result: &mut u32,
    limit: &mut f32,
) {
    let node = nodes[root];

    if node.children() == 0 {
        return;
    }

    if node.axis() == KDNode::LEAF {
        // leaf
        let mut inactive = true;

        for i in 0..node.children() as usize {
            let index = nodes[root + i].index();

            if emitted_flags[index as usize] != 0 {
                continue;
            }

            inactive = false;

            let point = &points[index as usize];

            let dx = point.px - position[0];
            let dy = point.py - position[1];
            let dz = point.pz - position[2];
            let distance = crate::math::sqrt(dx * dx + dy * dy + dz * dz);

            if distance < *limit {
                *result = index;
                *limit = distance;
            }
        }

        // deactivate leaves that no longer have items to emit
        if inactive {
            nodes[root].set_children(0);
        }
    } else {
        // branch; we order recursion to process the node that search position is in first
        let axis = node.axis() as usize;
        let children = node.children() as usize;
        let delta = position[axis] - node.split();
        let first = if delta <= 0.0 { 0 } else { children };
        let second = first ^ children;

        // deactivate branches that no longer have items to emit to accelerate traversal
        // note that we do this *before* recursing which delays deactivation but keeps tail calls
        if nodes[root + 1 + first].children() | nodes[root + 1 + second].children() == 0 {
            nodes[root].set_children(0);
        }

        // recursion depth is bounded by tree depth (which is limited by construction)
        kdtree_nearest(
            nodes,
            root + 1 + first,
            points,
            emitted_flags,
            position,
            result,
            limit,
        );

        // only process the other node if it can have a match based on closest distance so far
        if delta.abs() <= *limit {
            kdtree_nearest(
                nodes,
                root + 1 + second,
                points,
                emitted_flags,
                position,
                result,
                limit,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    // Upstream entry points covered: none (internal kd-tree; pinned through
    // the meshlet fixtures).
    use super::*;

    #[test]
    fn node_layout_matches_upstream() {
        // upstream: union { float split; unsigned int index; } + axis:2 + children:30
        assert_eq!(core::mem::size_of::<KDNode>(), 8);

        let leaf = KDNode::leaf(7, 3);
        assert_eq!(
            (leaf.axis(), leaf.children(), leaf.index()),
            (KDNode::LEAF, 3, 7)
        );

        let mut branch = KDNode::branch(-1.25, 2);
        assert_eq!((branch.axis(), branch.split()), (2, -1.25));

        // storing children keeps the axis and truncates to 30 bits like the bit-field
        branch.set_children(0x3fff_ffff);
        assert_eq!((branch.axis(), branch.children()), (2, 0x3fff_ffff));
        branch.set_children(0);
        assert_eq!((branch.axis(), branch.children()), (2, 0));
    }
}
