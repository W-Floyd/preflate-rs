/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

//! Speculative prediction for recreating a stream.
//!
//! Recreating predicts every token, which is as slow as compressing, and each prediction
//! depends on where the previous token ended, which only the corrections say. But when every
//! position is added to the dictionary (DictionaryAddPolicy::AddAll), the hash chain at a
//! position no longer depends on how the text before it was split into tokens, so what
//! predict_token returns there is a function of the position alone. Worker threads therefore
//! predict segments of the plain text ahead of time, assuming no corrections; a parse started
//! at an arbitrary position falls into step with the real one within a few tokens. The decoder
//! takes those predictions wherever its own parse is at the same position and still predicts
//! the rest itself, so the output does not depend on the speculation at all.

use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::Scope;

use crate::{
    deflate::deflate_token::{DeflateToken, DeflateTokenReference},
    estimator::{
        add_policy_estimator::DictionaryAddPolicy,
        preflate_parameter_estimator::TokenPredictorParameters,
    },
    hash_algorithm::HashAlgorithm,
    hash_chain::MAX_UPDATE_HASH_BATCH,
    preflate_input::{PlainText, PreflateInput},
    stream_processor::WARM_UP_BYTES,
    token_predictor::TokenPredictor,
};

/// Plain text per speculated segment; warming up each costs WARM_UP_BYTES of hashing.
#[cfg(not(test))]
const SEGMENT_LEN: u32 = 1 << 17;
#[cfg(test)]
const SEGMENT_LEN: u32 = 1 << 12;

/// Below this much plain text, starting threads costs more than it saves.
#[cfg(not(test))]
const MIN_PLAIN_TEXT: usize = 1 << 18;
#[cfg(test)]
const MIN_PLAIN_TEXT: usize = 0;

/// Packs a prediction `pos` bytes into the chunk as `pos << 32 | 0` for a literal or
/// `pos << 32 | len << 16 | dist`. Relative, since a chunk fits u32 but the stream may not.
pub(crate) fn pack(pos: u32, token: &DeflateToken) -> u64 {
    let t = match token {
        DeflateToken::Literal(_) => 0,
        DeflateToken::Reference(r) => (r.len() << 16) | r.dist(),
    };
    (u64::from(pos) << 32) | u64::from(t)
}

struct Slots {
    done: Vec<Option<Vec<u64>>>,
    /// next segment to speculate; the decoder skips it past segments it predicts itself
    next: usize,
    /// segment the decoder is in; workers stay at most `ahead` segments past it
    consumed: usize,
}

pub(crate) struct Shared {
    base: u64,
    total: u32,
    segments: usize,
    ahead: usize,
    stop: AtomicBool,
    slots: Mutex<Slots>,
    cond: Condvar,
    /// called when the decoder moves to a segment, so that helpers can claim more
    on_consume: Option<Box<dyn Fn() + Send + Sync>>,
}

impl Shared {
    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _g = self.slots.lock().unwrap();
        self.cond.notify_all();
    }

    /// The next segment to speculate, waiting until the decoder is close enough if `wait`.
    fn claim(&self, wait: bool) -> Option<usize> {
        let mut slots = self.slots.lock().unwrap();
        loop {
            if self.stop.load(Ordering::SeqCst) || slots.next >= self.segments {
                return None;
            }
            if slots.next < slots.consumed + self.ahead {
                slots.next += 1;
                return Some(slots.next - 1);
            }
            if !wait {
                return None;
            }
            slots = self.cond.wait(slots).unwrap();
        }
    }

    fn work(&self, params: &TokenPredictorParameters, plain_text: &PlainText, k: usize) {
        // a segment that failed to speculate is just predicted by the decoder itself
        let entries = catch_unwind(AssertUnwindSafe(|| {
            speculate_segment(params, plain_text, k as u32, self.total)
        }))
        .unwrap_or_default();
        let mut slots = self.slots.lock().unwrap();
        slots.done[k] = Some(entries);
        self.cond.notify_all();
    }

    /// Speculates one segment on the caller's thread, if one may be speculated now.
    pub(crate) fn help(&self, params: &TokenPredictorParameters, plain_text: &PlainText) -> bool {
        match self.claim(false) {
            Some(k) => {
                self.work(params, plain_text, k);
                true
            }
            None => false,
        }
    }

    /// Whether help would find a segment to speculate.
    pub(crate) fn has_work(&self) -> bool {
        let slots = self.slots.lock().unwrap();
        !self.stop.load(Ordering::SeqCst)
            && slots.next < self.segments
            && slots.next < slots.consumed + self.ahead
    }
}

/// Stops the workers when dropped, so that the scope they run in can end even if decoding
/// fails or panics before it has read every segment.
pub(crate) struct StopOnDrop(Arc<Shared>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// The decoder's view of the speculated predictions, read forward in position order.
pub(crate) struct Oracle {
    shared: Arc<Shared>,
    seg: Option<usize>,
    entries: Vec<u64>,
    idx: usize,
}

impl Oracle {
    /// The speculated token at `pos`, if the speculation reached `pos` with no pending
    /// reference on either side: 0 for a literal, else `len << 16 | dist`.
    #[inline]
    pub(crate) fn lookup(&mut self, pos: u64) -> Option<u32> {
        let pos = u32::try_from(pos.checked_sub(self.shared.base)?).ok()?;
        let seg = (pos / SEGMENT_LEN) as usize;
        if self.seg != Some(seg) {
            if self.seg.is_some_and(|s| seg < s) {
                return None;
            }
            self.load(seg);
        }
        while self.idx < self.entries.len() && (self.entries[self.idx] >> 32) < u64::from(pos) {
            self.idx += 1;
        }
        match self.entries.get(self.idx) {
            Some(&e) if (e >> 32) as u32 == pos => {
                #[cfg(test)]
                HITS.fetch_add(1, Ordering::Relaxed);
                Some(e as u32)
            }
            _ => None,
        }
    }

    fn load(&mut self, seg: usize) {
        self.seg = Some(seg);
        self.idx = 0;
        self.entries = Vec::new();
        if seg >= self.shared.segments {
            return;
        }
        {
            let mut slots = self.shared.slots.lock().unwrap();
            slots.consumed = seg;
            self.shared.cond.notify_all();
            if slots.next <= seg {
                // no one has started it: predicting it here is sooner than waiting
                slots.next = seg + 1;
            } else {
                loop {
                    if let Some(v) = slots.done[seg].take() {
                        self.entries = v;
                        break;
                    }
                    slots = self.shared.cond.wait(slots).unwrap();
                }
            }
        }
        if let Some(f) = &self.shared.on_consume {
            f();
        }
    }
}

pub(crate) fn token_from_oracle(t: u32, input: &PreflateInput) -> DeflateToken {
    if t == 0 {
        DeflateToken::Literal(input.cur_char(0))
    } else {
        DeflateToken::Reference(DeflateTokenReference::new(t >> 16, t & 0xffff))
    }
}

/// Whether the hash chain at a position is a function of the plain text alone, not of how
/// the text before it was split into tokens.
pub(crate) fn position_determined(params: &TokenPredictorParameters) -> bool {
    params.add_policy == DictionaryAddPolicy::AddAll || params.hash_algorithm == HashAlgorithm::None
}

/// An oracle for `plain_text` whose segments are speculated by whoever calls Shared::help,
/// at most `ahead` segments past the decoder, or None where speculation would be wrong (the
/// hash chain depends on token boundaries) or not worth it. Stop the Shared when decoding
/// is done.
pub(crate) fn new(
    params: &TokenPredictorParameters,
    plain_text: &PlainText,
    ahead: usize,
    on_consume: Option<Box<dyn Fn() + Send + Sync>>,
) -> Option<(Oracle, Arc<Shared>)> {
    if plain_text.len() < MIN_PLAIN_TEXT
        || params.add_policy != DictionaryAddPolicy::AddAll
        || params.hash_algorithm == HashAlgorithm::None
    {
        return None;
    }
    let total = plain_text.len() as u32;
    let segments = total.div_ceil(SEGMENT_LEN) as usize;
    let shared = Arc::new(Shared {
        base: PreflateInput::new(plain_text).pos(),
        total,
        segments,
        ahead,
        stop: AtomicBool::new(false),
        slots: Mutex::new(Slots {
            done: (0..segments).map(|_| None).collect(),
            next: 0,
            consumed: 0,
        }),
        cond: Condvar::new(),
        on_consume,
    });
    let oracle = Oracle {
        shared: shared.clone(),
        seg: None,
        entries: Vec::new(),
        idx: 0,
    };
    Some((oracle, shared))
}

/// Starts speculating on `workers` threads in `scope`, or returns None as `new` does. Keep
/// the StopOnDrop alive until decoding is done.
pub(crate) fn start<'scope, 'env>(
    scope: &'scope Scope<'scope, 'env>,
    params: &'env TokenPredictorParameters,
    plain_text: &'env PlainText,
    workers: usize,
) -> Option<(Oracle, StopOnDrop)> {
    if workers == 0 {
        return None;
    }
    let (oracle, shared) = new(params, plain_text, 2 * workers, None)?;
    for _ in 0..workers.min(shared.segments) {
        let shared = shared.clone();
        scope.spawn(move || {
            while let Some(k) = shared.claim(true) {
                shared.work(params, plain_text, k);
            }
        });
    }
    Some((oracle, StopOnDrop(shared)))
}

fn speculate_segment(
    params: &TokenPredictorParameters,
    plain_text: &PlainText,
    k: u32,
    total: u32,
) -> Vec<u64> {
    let start = k * SEGMENT_LEN;
    let end = (start + SEGMENT_LEN).min(total);

    // In a continuation chunk the warm-up reaches into the previous chunk's dictionary,
    // whose hash chain does not depend on its tokens either.
    let mut predictor = TokenPredictor::new(params);
    let mut input = PreflateInput::new_at_prefix(plain_text);
    let prefix = plain_text.prefix().len() as u32;
    let base = input.pos() + u64::from(prefix);
    let warm_from = (prefix + start).saturating_sub(WARM_UP_BYTES);
    input.advance(warm_from);
    predictor.start_at(input.pos());
    let mut p = warm_from;
    while p < prefix + start {
        let n = (prefix + start - p).min(MAX_UPDATE_HASH_BATCH);
        predictor.skip_hash(n, &mut input);
        p += n;
    }

    let mut out = Vec::new();
    predictor.speculate(base, end, &mut input, &mut out);
    out
}

#[cfg(test)]
static HITS: AtomicUsize = AtomicUsize::new(0);

/// Every sample must recreate exactly with speculation on, whole or in chunks, and
/// speculation must be used.
#[test]
fn recreate_samples_with_oracle() {
    use crate::{PreflateConfig, PreflateStreamProcessor, RecreateStreamProcessor};
    use std::io::Cursor;

    let mut files: Vec<_> =
        std::fs::read_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../samples"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".deflate"))
            .collect();
    files.sort();

    // streams recreated whole, and in more than one chunk
    let mut recreated = [0, 0];
    for f in files {
        let data = crate::utils::read_file(&f);
        for (i, plain_text_limit) in [128 << 20, 256 << 10].into_iter().enumerate() {
            let config = PreflateConfig {
                verify_compression: false,
                plain_text_limit,
                ..PreflateConfig::default()
            };
            let mut analyzer = PreflateStreamProcessor::new(&config);
            let mut recreator = RecreateStreamProcessor::with_config(config);
            let mut out = Vec::new();
            let mut start = 0;
            let mut chunks = 0;
            while !analyzer.is_done() {
                // a single block may hold more plain text than the limit
                let Ok(r) = analyzer.decompress(&data[start..]) else {
                    break;
                };
                start += r.compressed_size;
                let (chunk, _) = recreator
                    .recompress(
                        &mut Cursor::new(analyzer.plain_text().text()),
                        &r.corrections,
                    )
                    .unwrap();
                out.extend(chunk);
                chunks += 1;
                analyzer.shrink_to_dictionary();
            }
            assert!(out[..] == data[..start], "{f} limit {plain_text_limit}");
            if analyzer.is_done() && (i == 0 || chunks > 1) {
                recreated[i] += 1;
            }
        }
    }
    println!("recreated {recreated:?}");
    assert!(recreated[0] > 30 && recreated[1] > 30, "{recreated:?}");
    assert!(HITS.load(Ordering::Relaxed) > 100_000);
}
