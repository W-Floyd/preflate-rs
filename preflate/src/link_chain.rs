/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

//! A hash chain filled ahead of the decoder on another thread.
//!
//! When every position enters the dictionary, the chain a lookup at position p walks is just
//! the earlier positions whose hash equals p's, latest first, whatever the tokens were. So a
//! thread can record, for every position, how far back the previous one with the same hash
//! is, and the decoder walks those links instead of maintaining a chain itself.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::{
    bit_helper::DebugHash,
    hash_algorithm::{HashImplementation, LibdeflateHash3Secondary},
    hash_chain::HashChain,
    preflate_input::PreflateInput,
};

/// Positions the ring holds; a power of two.
const RING: usize = 1 << 20;

/// How far behind the decoder the filler keeps links: walks stop within the window.
const KEEP: u64 = 1 << 17;

/// How far the decoder moves between publishing its position; far less than RING - KEEP.
const PUBLISH: u64 = 1 << 16;

/// Positions filled between publishing progress and checking the decoder's position.
const STEP: usize = 1024;

/// Per position, the distance back to the previous position with the same hash (0 if none
/// within reach) in the low 16 bits, and the same for a secondary hash in the high 16.
pub(crate) struct Links {
    ring: Vec<AtomicU32>,
    /// absolute position of the first byte filled
    base: u64,
    /// positions before this are filled
    filled: AtomicU64,
    /// the decoder reads no link before this less KEEP
    consumer: AtomicU64,
    stop: AtomicBool,
    failed: AtomicBool,
}

impl Links {
    pub(crate) fn new(base: u64) -> Arc<Self> {
        Arc::new(Links {
            ring: (0..RING).map(|_| AtomicU32::new(0)).collect(),
            base,
            filled: AtomicU64::new(base),
            consumer: AtomicU64::new(base),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
        })
    }

    /// Ends filling, so that a decoder that fails early does not leave the filler waiting.
    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    #[inline]
    fn get(&self, pos: u64) -> u32 {
        self.ring[(pos as usize) & (RING - 1)].load(Ordering::Relaxed)
    }

    /// Waits until the link at `pos` is filled.
    #[inline]
    fn wait_for(&self, pos: u64) {
        if self.filled.load(Ordering::Acquire) > pos {
            return;
        }
        let mut spins = 0u32;
        while self.filled.load(Ordering::Acquire) <= pos {
            assert!(!self.failed.load(Ordering::Acquire), "hash links failed");
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Fills the links of every position of `data`, which starts at `base`, staying within
    /// the ring ahead of the decoder.
    pub(crate) fn fill<H: HashImplementation, const SECONDARY: bool>(&self, hash: H, data: &[u8]) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.fill_links::<H, SECONDARY>(hash, data)
        }));
        if r.is_err() {
            self.failed.store(true, Ordering::Release);
        }
    }

    fn fill_links<H: HashImplementation, const SECONDARY: bool>(&self, hash: H, data: &[u8]) {
        // 1 + the index of the latest position with each hash, 0 for none
        let mut head = vec![0u32; 65536];
        let mut head2 = vec![0u32; if SECONDARY { 65536 } else { 0 }];
        let link = |head: &mut [u32], h: u16, i: usize| {
            let prev = std::mem::replace(&mut head[usize::from(h)], i as u32 + 1);
            let d = i as u32 + 1 - prev;
            if prev != 0 && d <= 0xffff { d } else { 0 }
        };
        let mut i = 0;
        while i < data.len() {
            let limit = self.consumer.load(Ordering::Acquire) - self.base + RING as u64 - KEEP;
            if i as u64 >= limit {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                // far enough ahead that the decoder needs a while to come close
                std::thread::sleep(std::time::Duration::from_micros(100));
                continue;
            }
            let end = data.len().min(i + STEP).min(limit as usize);
            for j in i..end {
                let mut l = 0;
                if j + H::NUM_HASH_BYTES <= data.len() {
                    l = link(&mut head, hash.get_hash(&data[j..]), j);
                }
                if SECONDARY && j + 3 <= data.len() {
                    let h = LibdeflateHash3Secondary {}.get_hash(&data[j..]);
                    l |= link(&mut head2, h, j) << 16;
                }
                self.ring[(self.base as usize + j) & (RING - 1)].store(l, Ordering::Relaxed);
            }
            i = end;
            self.filled.store(self.base + i as u64, Ordering::Release);
        }
    }
}

/// A HashChain whose links another thread fills (see Links). With SECONDARY, a lookup first
/// tries the latest position with the same 3-byte hash, as HashChainLibflate4 does.
pub(crate) struct LinkChain<H: HashImplementation, const SECONDARY: bool> {
    links: Arc<Links>,
    hash: H,
    publisher: Publisher,
}

impl<H: HashImplementation, const SECONDARY: bool> LinkChain<H, SECONDARY> {
    pub(crate) fn new(links: Arc<Links>, hash: H) -> Self {
        Self {
            publisher: Publisher::new(&links),
            links,
            hash,
        }
    }
}

/// Tells the filler how far the decoder is, so that it may overwrite links behind it.
pub(crate) struct Publisher {
    links: Arc<Links>,
    published: u64,
}

impl Publisher {
    pub(crate) fn new(links: &Arc<Links>) -> Self {
        Self {
            links: links.clone(),
            published: links.base,
        }
    }

    #[inline(always)]
    pub(crate) fn publish(&mut self, pos: u64) {
        // seldom, since the filler reads the line it is on
        if pos - self.published >= PUBLISH {
            self.published = pos;
            self.links.consumer.store(pos, Ordering::Release);
        }
    }
}

impl<H: HashImplementation, const SECONDARY: bool> HashChain for LinkChain<H, SECONDARY> {
    fn get_num_hash_bytes() -> usize {
        H::NUM_HASH_BYTES
    }

    fn min_lookup_bytes() -> usize {
        if SECONDARY { 3 } else { H::NUM_HASH_BYTES }
    }

    #[inline]
    fn iterate<'a, const OFFSET: u32>(
        &'a self,
        input: &PreflateInput,
    ) -> impl Iterator<Item = u32> + 'a {
        let p = input.pos();
        let ref_pos = p + u64::from(OFFSET);
        self.links.wait_for(ref_pos);

        let mut first_match = None;
        // the position whose link the walk follows next, if any
        let mut from = Some(ref_pos);
        if OFFSET == 0 {
            if SECONDARY {
                let d = self.links.get(p) >> 16;
                if d != 0 {
                    first_match = Some(d);
                }
                if input.remaining() < 4 {
                    from = None;
                }
            }
        } else {
            // p is not in the chain yet: when it shares the hash of p + 1, it comes first at
            // distance 1 and the walk goes on from it, as the chain would after inserting it.
            if self.hash.get_hash(input.cur_chars(0)) == self.hash.get_hash(input.cur_chars(1)) {
                first_match = Some(1);
                from = Some(p);
            }
        }

        let links = &self.links;
        std::iter::from_fn(move || {
            if let Some(d) = first_match.take() {
                return Some(d);
            }
            let q = from?;
            let d = links.get(q) & 0xffff;
            if d == 0 {
                from = None;
                return None;
            }
            let q = q - u64::from(d);
            from = Some(q);
            Some((ref_pos - q) as u32)
        })
    }

    #[inline]
    fn update_hash(&mut self, _input: &[u8], pos: u64, _length: u32) {
        self.publisher.publish(pos);
    }

    fn start_at(&mut self, _pos: u64) {}

    fn restart_at(&mut self, _pos: u64) {}

    fn checksum(&self, _checksum: &mut DebugHash) {}
}
