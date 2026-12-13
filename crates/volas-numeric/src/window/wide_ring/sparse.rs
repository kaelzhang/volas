//! Sparse signed binary integers for exact rolling sums across extended exponents.

use crate::SpillExhausted;
use std::mem::size_of;
use std::ops::Range;

use crate::wide::Wide;

use super::super::charge;

const DEPTH: usize = 58;
const START: i64 = -(1_i64 << (DEPTH - 1));
const END: i64 = -START;
pub(super) const UPDATE_NODES: usize = 16 * DEPTH + 8;
pub(super) const EXPONENT_MARGIN: i64 = 4096;

pub(super) fn record_limit(window: usize) -> Option<usize> {
    window.checked_mul(6)?.checked_add(3)
}

pub(super) fn node_limit(window: usize) -> Option<usize> {
    record_limit(window)?.checked_mul(2 * DEPTH)?.checked_add(1 + UPDATE_NODES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    Zero,
    Ones,
    Node(usize),
}

impl Link {
    fn value(self) -> Option<u64> {
        match self {
            Self::Zero => Some(0),
            Self::Ones => Some(u64::MAX),
            Self::Node(_) => None,
        }
    }
}

#[derive(Clone, Copy)]
enum Node {
    Branch([Link; 2]),
    Limb(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) struct Record {
    pub first: i64,
    pub len: u64,
    pub bits: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SparseCursor {
    root: Link,
    free: Option<usize>,
    live: usize,
    end: usize,
}

impl Default for SparseCursor {
    fn default() -> Self {
        Self { root: Link::Zero, free: None, live: 0, end: 0 }
    }
}

#[derive(Default)]
pub(super) struct SparseSum {
    arena: Vec<Node>,
    cursor: SparseCursor,
    active: bool,
}

impl SparseSum {
    pub(super) fn max_bytes(window: usize) -> Option<usize> {
        node_limit(window)?.checked_mul(size_of::<Node>())
    }

    pub(super) fn capacity_bytes(&self) -> usize {
        self.arena.capacity() * size_of::<Node>()
    }

    pub(super) fn try_reserve_bytes(&mut self, bytes: usize) -> Result<(), SpillExhausted> {
        self.arena.try_reserve_exact(bytes / size_of::<Node>()).map_err(|_| SpillExhausted)
    }

    #[cfg(test)]
    pub(super) fn node_usage(&self) -> (usize, usize) {
        (self.cursor.live, self.arena.capacity())
    }

    pub(super) fn is_active(&self) -> bool {
        self.active
    }

    /// Reserve an update's maximum transient live nodes. Only unbudgeted
    /// windows may grow here; admitted windows use their already reserved slab.
    pub(super) fn prepare(&mut self, growth_limit: Option<usize>) -> Result<(), SpillExhausted> {
        let needed = self.cursor.live + UPDATE_NODES;
        if needed > self.arena.capacity() {
            let max = growth_limit.unwrap_or(0);
            if needed > max {
                return Err(SpillExhausted);
            }
            let capacity = needed.max(self.arena.capacity() * 2).min(max);
            self.arena.try_reserve_exact(capacity - self.arena.len()).map_err(|_| SpillExhausted)?;
        }
        Ok(())
    }

    pub(super) fn activate(&mut self) {
        self.active = true;
    }

    pub(super) fn clear(&mut self) {
        self.cursor = SparseCursor::default();
    }

    pub(super) fn discard_promotion(&mut self) {
        self.clear();
        self.active = false;
    }

    fn write(&mut self, index: usize, node: Node) {
        if index == self.arena.len() {
            debug_assert!(index < self.arena.capacity());
            self.arena.push(Node::Limb(0));
        }
        self.arena[index] = node;
    }

    fn allocate(&mut self, node: Node) -> Link {
        self.cursor.live += 1;
        let index = if let Some(index) = self.cursor.free {
            let Node::Limb(next) = self.arena[index] else { unreachable!() };
            let next = next as usize;
            self.cursor.free = (next != usize::MAX).then_some(next);
            index
        } else {
            let index = self.cursor.end;
            self.cursor.end += 1;
            index
        };
        self.write(index, node);
        Link::Node(index)
    }

    fn release(&mut self, index: usize) {
        self.cursor.live -= 1;
        // The released slot is reachable only from the free list. Its limb
        // payload holds the index of the next free slot.
        self.write(index, Node::Limb(self.cursor.free.unwrap_or(usize::MAX) as u64));
        self.cursor.free = Some(index);
    }

    fn children(&self, link: Link) -> [Link; 2] {
        match link {
            Link::Zero | Link::Ones => [link; 2],
            Link::Node(index) => {
                let Node::Branch(children) = self.arena[index] else { unreachable!() };
                children
            }
        }
    }

    fn get(&self, mut link: Link, mut low: i64, mut high: i64, index: i64) -> u64 {
        loop {
            charge(1);
            if let Some(bits) = link.value() {
                return bits;
            }
            let Link::Node(id) = link else { unreachable!() };
            match self.arena[id] {
                Node::Limb(bits) => return bits,
                Node::Branch(children) => {
                    let middle = low + (high - low) / 2;
                    if index < middle {
                        link = children[0];
                        high = middle;
                    } else {
                        link = children[1];
                        low = middle;
                    }
                }
            }
        }
    }

    fn limb(&self, index: i64) -> u64 {
        self.get(self.cursor.root, START, END, index)
    }

    fn replace(&mut self, link: Link, bounds: Range<i64>, range: &Range<i64>, bits: u64) -> Link {
        let Range { start: low, end: high } = bounds;
        charge(1);
        if range.start >= high || range.end <= low {
            return link;
        }
        if range.start <= low && range.end >= high {
            // Multi-limb fills only overwrite a homogeneous carry/borrow run.
            let value = match bits {
                0 => Link::Zero,
                u64::MAX => Link::Ones,
                _ => {
                    if let Link::Node(index) = link {
                        self.write(index, Node::Limb(bits));
                        return link;
                    }
                    return self.allocate(Node::Limb(bits));
                }
            };
            if let Link::Node(index) = link {
                debug_assert_eq!(high - low, 1);
                self.release(index);
            }
            return value;
        }
        let [left, right] = self.children(link);
        let middle = low + (high - low) / 2;
        let left = self.replace(left, low..middle, range, bits);
        let right = self.replace(right, middle..high, range, bits);
        if left == right && left.value().is_some() {
            if let Link::Node(index) = link {
                self.release(index);
            }
            left
        } else {
            let branch = Node::Branch([left, right]);
            if let Link::Node(index) = link {
                self.write(index, branch);
                link
            } else {
                self.allocate(branch)
            }
        }
    }

    fn set(&mut self, range: Range<i64>, bits: u64) {
        if !range.is_empty() {
            self.cursor.root = self.replace(self.cursor.root, START..END, &range, bits);
        }
    }

    fn find(
        &self, link: Link, low: i64, high: i64, range: &Range<i64>, skip: u64, reverse: bool,
    ) -> Option<i64> {
        charge(1);
        if range.start >= high || range.end <= low || link.value() == Some(skip) {
            return None;
        }
        if link.value().is_some() || high - low == 1 {
            return Some(if reverse { high.min(range.end) - 1 } else { low.max(range.start) });
        }
        let [left, right] = self.children(link);
        let middle = low + (high - low) / 2;
        if reverse {
            self.find(right, middle, high, range, skip, reverse)
                .or_else(|| self.find(left, low, middle, range, skip, reverse))
        } else {
            self.find(left, low, middle, range, skip, reverse)
                .or_else(|| self.find(right, middle, high, range, skip, reverse))
        }
    }

    fn first_different(&self, range: Range<i64>, skip: u64) -> Option<i64> {
        self.find(self.cursor.root, START, END, &range, skip, false)
    }

    fn add_limb(&mut self, index: i64, term: u64, negative: bool) {
        if term == 0 {
            return;
        }
        let old = self.limb(index);
        let (new, carry) = if negative { old.overflowing_sub(term) } else { old.overflowing_add(term) };
        self.set(index..index + 1, new);
        if carry {
            let skip = if negative { 0 } else { u64::MAX };
            let next = self.first_different(index + 1..END, skip).unwrap_or(END);
            self.set(index + 1..next, !skip);
            if next < END {
                let end = self.limb(next);
                self.set(next..next + 1, if negative { end - 1 } else { end + 1 });
            }
        }
    }

    pub(super) fn add(&mut self, term: Wide) {
        let (significand, power) = term.parts();
        debug_assert!(term.is_finite() && !term.is_zero());
        let bit = power - 52;
        let word = (significand.to_bits() & ((1_u64 << 52) - 1)) | (1_u64 << 52);
        let shifted = u128::from(word) << bit.rem_euclid(64);
        let index = bit.div_euclid(64);
        self.add_limb(index, shifted as u64, term.is_negative());
        self.add_limb(index + 1, (shifted >> 64) as u64, term.is_negative());
    }

    pub(super) fn is_zero(&self) -> bool {
        self.cursor.root == Link::Zero
    }

    /// Read the signed integer divided by an exact positive window length.
    /// The prefix holds the quotient's 53 bits, the divisor's at most 54 bits
    /// and the half-ULP bit. Only ties can depend on the remaining low bits.
    pub(super) fn mean(&self, divisor: usize) -> Wide {
        if self.is_zero() {
            return Wide::of(0.0);
        }
        let sign = self.limb(END - 1);
        let lowest = self.first_different(START..END, 0).unwrap();
        let different = self.find(self.cursor.root, START, END, &(START..END), sign, true);
        let highest = different.map_or(lowest, |index| index.max(lowest));
        let limb = |index| {
            let bits = self.limb(index);
            if sign == 0 || index < lowest {
                bits
            } else if index == lowest {
                bits.wrapping_neg()
            } else {
                !bits
            }
        };
        let top = highest * 64 + 63 - i64::from(limb(highest).leading_zeros());
        let den = divisor as u128;
        let mut bit = top - i64::from(divisor.ilog2()) - 52;
        let prefix = |bit: i64| {
            let index = bit.div_euclid(64);
            let offset = bit.rem_euclid(64) as u32;
            let low = u128::from(limb(index)) | (u128::from(limb(index + 1)) << 64);
            (low >> offset) | ((u128::from(limb(index + 2)) << 64) << (64 - offset))
        };
        let mut twice = prefix(bit - 1);
        if twice < (den << 53) {
            bit -= 1;
            twice = prefix(bit - 1);
        }
        let quo = twice / (2 * den);
        let rem = twice % (2 * den);
        let guard = bit - 1;
        let guard_index = guard.div_euclid(64);
        let guard_offset = guard.rem_euclid(64);
        let has_tail = || {
            lowest < guard_index || limb(guard_index) & ((1_u64 << guard_offset) - 1) != 0
        };
        let up = rem > den || (rem == den && (quo & 1 != 0 || has_tail()));
        let rounded = (quo + u128::from(up)) as f64;
        Wide::new(if sign == 0 { rounded } else { -rounded }, bit)
    }

    /// Visit nonzero records in position order, merging adjacent all-one limbs.
    /// The high sign run of a negative integer reaches the implicit boundary.
    #[cfg(test)]
    pub(super) fn records(&self, mut emit: impl FnMut(Record)) {
        let mut pending: Option<Record> = None;
        self.walk(self.cursor.root, START, END, &mut |record| {
            if let Some(last) = pending.as_mut() {
                if last.bits == u64::MAX && record.bits == u64::MAX
                    && last.first + last.len as i64 == record.first
                {
                    last.len += record.len;
                    return;
                }
            }
            if let Some(last) = pending.replace(record) {
                emit(last);
            }
        });
        if let Some(last) = pending {
            emit(last);
        }
    }

    #[cfg(test)]
    fn walk(&self, link: Link, low: i64, high: i64, emit: &mut impl FnMut(Record)) {
        charge(1);
        match link {
            Link::Zero => {}
            Link::Ones => emit(Record { first: low, len: (high - low) as u64, bits: u64::MAX }),
            Link::Node(index) => match self.arena[index] {
                Node::Branch([left, right]) => {
                    let middle = low + (high - low) / 2;
                    self.walk(left, low, middle, emit);
                    self.walk(right, middle, high, emit);
                }
                Node::Limb(bits) => emit(Record { first: low, len: 1, bits }),
            },
        }
    }
}
