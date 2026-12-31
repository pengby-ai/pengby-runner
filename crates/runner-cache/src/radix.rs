//! A radix tree over token ids that answers "which stored list shares the longest prefix?"

use std::collections::HashMap;

pub(crate) struct RadixIndex<T> {
    root: Node<T>,
    len: usize,
}

struct Node<T> {
    /// The tokens between the parent and this node.
    edge: Vec<u32>,
    children: HashMap<u32, Node<T>>,
    value: Option<Stored<T>>,
}

struct Stored<T> {
    item: T,
    trimmable: bool,
}

impl<T> Default for RadixIndex<T> {
    fn default() -> Self {
        Self { root: Node::new(Vec::new()), len: 0 }
    }
}

impl<T> Node<T> {
    fn new(edge: Vec<u32>) -> Self {
        Self { edge, children: HashMap::new(), value: None }
    }
}

fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<T: Copy> RadixIndex<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn insert(&mut self, tokens: &[u32], item: T, trimmable: bool) {
        let mut node = &mut self.root;
        let mut rest = tokens;
        while let Some(first) = rest.first() {
            let child = node.children.entry(*first).or_insert_with(|| Node::new(rest.to_vec()));
            let common = shared(&child.edge, rest);
            if common < child.edge.len() {
                // Split the edge where the new list leaves it.
                let tail = child.edge.split_off(common);
                let lower =
                    Node { edge: tail, children: std::mem::take(&mut child.children), value: child.value.take() };
                child.children.insert(lower.edge[0], lower);
            }
            rest = &rest[common..];
            node = child;
        }
        if node.value.replace(Stored { item, trimmable }).is_none() {
            self.len += 1;
        }
    }

    pub(crate) fn remove(&mut self, tokens: &[u32]) -> Option<T> {
        let removed = remove_below(&mut self.root, tokens)?;
        self.len -= 1;
        Some(removed.item)
    }

    /// The best match for `tokens`, with the number of tokens it shares.
    ///
    /// A list that is itself a prefix of the query always qualifies. One that continues
    /// differently, or further, qualifies only if it is trimmable.
    pub(crate) fn longest_prefix(&self, tokens: &[u32]) -> Option<(usize, T)> {
        // Each step holds a node, how many query tokens it agrees with, and whether the
        // whole path to it matched.
        let mut path: Vec<(usize, bool, &Node<T>)> = Vec::new();
        let mut node = &self.root;
        let mut depth = 0;
        while let Some(child) = tokens[depth..].first().and_then(|first| node.children.get(first)) {
            let common = shared(&child.edge, &tokens[depth..]);
            let whole = common == child.edge.len();
            depth += common;
            node = child;
            path.push((depth, whole, node));
            if !whole {
                break;
            }
        }
        // The deepest node may lead only to items that cannot be trimmed, so keep climbing
        // until some node offers a usable one.
        path.iter().rev().find_map(|(depth, whole, node)| {
            let own = node.value.as_ref().filter(|_| *whole).map(|stored| stored.item);
            own.or_else(|| shortest_trimmable(node, 0).map(|(_, item)| item)).map(|item| (*depth, item))
        })
    }

    /// Items stored for `tokens` itself or for any prefix of it.
    pub(crate) fn entries_on_path(&self, tokens: &[u32]) -> Vec<T> {
        let mut found = Vec::new();
        let mut node = &self.root;
        let mut rest = tokens;
        while let Some(child) = rest.first().and_then(|first| node.children.get(first)) {
            if shared(&child.edge, rest) < child.edge.len() {
                break;
            }
            found.extend(child.value.iter().map(|stored| stored.item));
            rest = &rest[child.edge.len()..];
            node = child;
        }
        found
    }
}

/// The trimmable item closest to `node`, because a shorter snapshot restores faster.
fn shortest_trimmable<T: Copy>(node: &Node<T>, below: usize) -> Option<(usize, T)> {
    if let Some(stored) = node.value.as_ref().filter(|s| s.trimmable) {
        return Some((below, stored.item));
    }
    node.children
        .values()
        .filter_map(|child| shortest_trimmable(child, below + child.edge.len()))
        .min_by_key(|(distance, _)| *distance)
}

fn remove_below<T>(node: &mut Node<T>, tokens: &[u32]) -> Option<Stored<T>> {
    let Some(first) = tokens.first() else { return node.value.take() };
    let child = node.children.get_mut(first)?;
    let rest = tokens.strip_prefix(child.edge.as_slice())?;
    let removed = remove_below(child, rest)?;
    if child.value.is_none() {
        match child.children.len() {
            0 => {
                node.children.remove(first);
            }
            1 => {
                // Join the only child back onto its parent's edge.
                let (_, lower) = child.children.drain().next().expect("there is one child");
                child.edge.extend(lower.edge);
                child.children = lower.children;
                child.value = lower.value;
            }
            _ => {}
        }
    }
    Some(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_full_partial_and_no_match() {
        let mut index = RadixIndex::default();
        index.insert(&[1, 2, 3, 4], 'a', true);
        index.insert(&[1, 2, 9], 'b', true);
        assert_eq!(index.longest_prefix(&[1, 2, 3, 4, 5]), Some((4, 'a')));
        assert_eq!(index.longest_prefix(&[1, 2, 3, 7]), Some((3, 'a')));
        assert_eq!(index.longest_prefix(&[1, 2, 9, 9]), Some((3, 'b')));
        // Both match two tokens; the shorter list is the cheaper one to restore.
        assert_eq!(index.longest_prefix(&[1, 2]), Some((2, 'b')));
        assert_eq!(index.longest_prefix(&[2]), None);
        assert_eq!(index.longest_prefix(&[]), None);
    }

    #[test]
    fn untrimmable_items_match_only_when_contained_whole() {
        let mut index = RadixIndex::default();
        index.insert(&[1, 2], 'a', false);
        index.insert(&[1, 2, 3, 4], 'b', false);
        assert_eq!(index.longest_prefix(&[1, 2, 3, 9]), Some((2, 'a')));
        assert_eq!(index.longest_prefix(&[1, 2, 3, 4, 5]), Some((4, 'b')));
        assert_eq!(index.longest_prefix(&[1]), None);
    }

    #[test]
    fn removal_joins_edges_again() {
        let mut index = RadixIndex::default();
        index.insert(&[1, 2, 3], 'a', true);
        index.insert(&[1, 2, 4], 'b', true);
        index.insert(&[1, 2], 'c', true);
        assert_eq!(index.remove(&[1, 2]), Some('c'));
        assert_eq!(index.remove(&[1, 2]), None);
        assert_eq!(index.remove(&[1, 2, 4]), Some('b'));
        assert_eq!(index.root.children[&1].edge, [1, 2, 3]);
        assert_eq!(index.longest_prefix(&[1, 2, 3]), Some((3, 'a')));
        assert_eq!(index.remove(&[1, 2, 3]), Some('a'));
        assert!(index.is_empty() && index.root.children.is_empty());
    }

    #[test]
    fn path_entries_include_the_list_itself() {
        let mut index = RadixIndex::default();
        index.insert(&[1], 'a', true);
        index.insert(&[1, 2, 3], 'b', true);
        index.insert(&[1, 5], 'c', true);
        assert_eq!(index.entries_on_path(&[1, 2, 3]), ['a', 'b']);
        assert_eq!(index.entries_on_path(&[1, 2]), ['a']);
    }

    /// Checks the tree against a brute-force search over pseudo-random lists.
    #[test]
    fn agrees_with_brute_force() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut index = RadixIndex::default();
        let mut lists: HashMap<Vec<u32>, (usize, bool)> = HashMap::new();
        for step in 0..3000usize {
            let list: Vec<u32> = (0..=next(7)).map(|_| next(3) as u32).collect();
            if next(3) == 0 {
                assert_eq!(index.remove(&list), lists.remove(&list).map(|(id, _)| id));
            } else {
                let trimmable = next(2) == 0;
                index.insert(&list, step, trimmable);
                lists.insert(list, (step, trimmable));
            }
            assert_eq!(index.len, lists.len());
            let query: Vec<u32> = (0..next(9)).map(|_| next(3) as u32).collect();
            let expected = lists
                .iter()
                .filter_map(|(list, (_, trimmable))| {
                    let n = shared(list, &query);
                    (n > 0 && (*trimmable || n == list.len())).then_some(n)
                })
                .max();
            let found = index.longest_prefix(&query);
            assert_eq!(found.map(|(n, _)| n), expected, "query {query:?}");
            if let Some((n, id)) = found {
                let (list, _) = lists.iter().find(|(_, (other, _))| *other == id).unwrap();
                assert_eq!(shared(list, &query), n);
            }
        }
    }
}
