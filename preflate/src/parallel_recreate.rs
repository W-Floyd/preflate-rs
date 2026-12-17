/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

//! Recreates the chunks of a stream concurrently.
//!
//! A chunk's corrections are a CABAC stream of their own, and the only state a chunk takes
//! from the one before is the hash chain, the dictionary and the bits of a partial byte.
//! Where the hash chain is a function of the plain text alone (oracle::position_determined),
//! a chunk's predictor can be rebuilt from the dictionary, so each chunk is recreated on a
//! thread of its own and the outputs are joined at whatever bit the previous one ended.
//! Other streams are recreated one chunk at a time, as RecreateStreamProcessor does.

use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;

use crate::{
    PreflateConfig, RecreateStreamProcessor, Result,
    cabac::vp8::VP8Reader,
    cabac_codec::PredictionDecoderCabac,
    deflate::{
        deflate_token::{DeflateTokenBlock, DeflateTokenBlockType},
        deflate_writer::DeflateWriter,
    },
    estimator::preflate_parameter_estimator::TokenPredictorParameters,
    oracle,
    preflate_error::{AddContext, ExitCode, PreflateError},
    preflate_input::{PlainText, PreflateInput},
    stream_processor::{ReconstructionData, recreate_blocks},
    token_predictor::TokenPredictor,
};

/// PlainText::shrink_to_dictionary keeps this much, so a chunk's matches reach no further.
const DICTIONARY: usize = 32768;

/// A chunk's output as recreated from a byte boundary.
struct ChunkOutput {
    bytes: Vec<u8>,
    bits: u64,
    bits_len: u32,
    /// Stored blocks and the last block pad to a byte, so from the first of them the output
    /// depends on the bit the chunk starts at: the output before it, and the blocks from it.
    aligned_tail: Option<(Vec<u8>, u64, u32, Vec<DeflateTokenBlock>)>,
}

type Job = Box<dyn FnOnce() + Send>;

/// A chunk being decoded whose speculation idle threads may help with.
struct Helpable {
    chunk: u64,
    shared: Arc<oracle::Shared>,
    params: TokenPredictorParameters,
    text: Arc<PlainText>,
}

#[derive(Default)]
struct PoolState {
    jobs: VecDeque<Job>,
    /// in chunk order, so the chunk whose output is due next is helped first
    helpable: Vec<Helpable>,
    idle: usize,
    shutdown: bool,
}

/// Threads that recreate chunks and, while there are fewer chunks than threads, speculate
/// predictions for the chunks being recreated.
#[derive(Default)]
struct PoolShared {
    state: Mutex<PoolState>,
    cond: Condvar,
}

impl PoolShared {
    fn wake(&self) {
        // the lock keeps a thread from missing the wake between its check and its wait
        let g = self.state.lock().unwrap();
        if g.idle > 0 {
            self.cond.notify_all();
        }
    }

    fn run(&self) {
        let mut g = self.state.lock().unwrap();
        loop {
            if let Some(job) = g.jobs.pop_front() {
                drop(g);
                job();
                g = self.state.lock().unwrap();
                continue;
            }
            if g.shutdown {
                return;
            }
            if let Some(h) = g.helpable.iter().find(|h| h.shared.has_work()) {
                let (shared, params, text) = (h.shared.clone(), h.params, h.text.clone());
                drop(g);
                shared.help(&params, &text);
                g = self.state.lock().unwrap();
                continue;
            }
            g.idle += 1;
            g = self.cond.wait(g).unwrap();
            g.idle -= 1;
        }
    }
}

struct Pool {
    shared: Arc<PoolShared>,
    threads: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(n: usize) -> Self {
        let shared = Arc::new(PoolShared::default());
        let threads = (0..n)
            .map(|_| {
                let shared = shared.clone();
                std::thread::spawn(move || shared.run())
            })
            .collect();
        Pool { shared, threads }
    }

    fn submit(&self, job: Job) {
        self.shared.state.lock().unwrap().jobs.push_back(job);
        self.shared.cond.notify_one();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut g = self.shared.state.lock().unwrap();
            g.shutdown = true;
            g.jobs.clear();
        }
        self.shared.cond.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

enum Mode {
    /// before the first chunk, whose corrections carry the parameters
    Start,
    Parallel(TokenPredictorParameters),
    Sequential(Box<RecreateStreamProcessor>),
}

/// Recreates a stream from its chunks' plain text and corrections, as
/// PreflateStreamProcessor gave them, recreating several chunks at once where that is sound.
/// Output comes back in stream order but may lag the chunks fed; `finish` returns the rest.
pub struct ParallelRecreateStreamProcessor {
    config: PreflateConfig,
    mode: Mode,
    /// the last DICTIONARY bytes of the plain text fed so far
    dictionary: Vec<u8>,
    pos: u64,
    in_flight: VecDeque<mpsc::Receiver<Result<ChunkOutput>>>,
    max_in_flight: usize,
    chunks: u64,
    threads: usize,
    writer: DeflateWriter,
    pool: Option<Pool>,
    failed: bool,
}

impl ParallelRecreateStreamProcessor {
    /// Holds at most `max_in_flight` chunks (their plain text, corrections and output) at once;
    /// 0 means one per thread.
    pub fn new(config: PreflateConfig, max_in_flight: usize) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            config,
            mode: Mode::Start,
            dictionary: Vec::new(),
            pos: 0,
            in_flight: VecDeque::new(),
            max_in_flight: if max_in_flight == 0 {
                threads
            } else {
                max_in_flight
            },
            chunks: 0,
            threads,
            writer: DeflateWriter::new(),
            pool: None,
            failed: false,
        }
    }

    /// A recreator for a stream from the chunk starting `position` bytes into its plain text,
    /// fed that chunk and those after as `new`'s would be, without the chunks before.
    /// `first_corrections` is the stream's first chunk's record, for the parameters.
    /// `lead_in` is the plain text just before the chunk: at least its last 32 KiB, or all of
    /// it when shorter. The chunk's output starts with the byte holding its first bit,
    /// `boundary_byte`, whose low `skip_bits` bits end the chunk before.
    ///
    /// Fails with NotResumable unless oracle::position_determined: only then is the hash
    /// chain a function of the plain text, rebuilt from the lead-in as each chunk's is when
    /// recreating from the start. At `position` 0 this is `new`.
    pub fn resume(
        config: PreflateConfig,
        max_in_flight: usize,
        first_corrections: &[u8],
        lead_in: &[u8],
        position: u64,
        boundary_byte: u8,
        skip_bits: u32,
    ) -> Result<Self> {
        if skip_bits > 7 || (position == 0 && skip_bits != 0) {
            return Err(PreflateError::new(
                ExitCode::InvalidParameter,
                "skip_bits out of range",
            ));
        }
        if lead_in.len() as u64 > position
            || (lead_in.len() as u64) < position.min(DICTIONARY as u64)
        {
            return Err(PreflateError::new(
                ExitCode::InvalidParameter,
                "lead-in shorter than the dictionary, or longer than the text before",
            ));
        }
        let params = read_first(&config, first_corrections)?.parameters;
        let mut r = Self::new(config, max_in_flight);
        if position == 0 {
            return Ok(r);
        }
        if !oracle::position_determined(&params) {
            return Err(PreflateError::new(
                ExitCode::NotResumable,
                "hash chain depends on the tokens before",
            ));
        }
        let dictionary = &lead_in[lead_in.len().saturating_sub(DICTIONARY)..];
        if config.parallel {
            r.mode = Mode::Parallel(params);
            r.pool = Some(Pool::new(r.threads));
            r.dictionary = dictionary.to_vec();
            r.pos = position;
            if skip_bits > 0 {
                r.writer
                    .append_bits(&[], u64::from(boundary_byte), skip_bits);
            }
        } else {
            r.mode = Mode::Sequential(Box::new(RecreateStreamProcessor::resumed(
                config,
                TokenPredictor::new(&params),
                dictionary,
                position,
                boundary_byte,
                skip_bits,
            )));
        }
        Ok(r)
    }

    /// Takes the next chunk and returns the output of the chunks done so far, in order.
    pub fn feed(&mut self, plain_text: &[u8], corrections: &[u8]) -> Result<Vec<u8>> {
        if self.failed {
            return Err(PreflateError::new(
                ExitCode::InvalidParameter,
                "an earlier chunk failed",
            ));
        }
        let r = self.feed_inner(plain_text, corrections);
        self.failed = r.is_err();
        r
    }

    /// Waits for every chunk fed and returns the rest of the output.
    pub fn finish(&mut self) -> Result<Vec<u8>> {
        if self.failed {
            return Err(PreflateError::new(
                ExitCode::InvalidParameter,
                "an earlier chunk failed",
            ));
        }
        let r = self.collect(0);
        self.failed = r.is_err();
        r.map(|()| self.writer.detach_output())
    }

    fn feed_inner(&mut self, plain_text: &[u8], corrections: &[u8]) -> Result<Vec<u8>> {
        if corrections.len() > self.config.correction_limit {
            return Err(PreflateError::new(
                ExitCode::InvalidPredictionData,
                "Correction size limit exceeded",
            ));
        }
        if plain_text.len() > self.config.plain_text_limit {
            return Err(PreflateError::new(
                ExitCode::PlainTextLimit,
                "Reconstruction plaintext limit exceeded",
            ));
        }
        if plain_text.len() > i32::MAX as usize - DICTIONARY {
            return Err(PreflateError::new(
                ExitCode::PlainTextWindowLimit,
                "Plaintext held at once exceeds 2 GiB",
            ));
        }

        let first;
        if let Mode::Start = self.mode {
            let r = read_first(&self.config, corrections)?;
            if !oracle::position_determined(&r.parameters) || !self.config.parallel {
                self.mode =
                    Mode::Sequential(Box::new(RecreateStreamProcessor::with_config(self.config)));
            } else {
                self.mode = Mode::Parallel(r.parameters);
                self.pool = Some(Pool::new(self.threads));
            }
            first = Some(r.corrections);
        } else {
            first = None;
        }

        match &mut self.mode {
            Mode::Start => unreachable!(),
            Mode::Sequential(p) => {
                let (out, _) = p.recompress(&mut Cursor::new(plain_text), corrections)?;
                Ok(out)
            }
            Mode::Parallel(params) => {
                let params = *params;
                self.start_chunk(params, plain_text, first.as_deref().unwrap_or(corrections));
                self.collect(self.max_in_flight)?;
                Ok(self.writer.detach_output())
            }
        }
    }

    fn start_chunk(
        &mut self,
        params: TokenPredictorParameters,
        plain_text: &[u8],
        corrections: &[u8],
    ) {
        let text = PlainText::with_prefix(&self.dictionary, plain_text, self.pos);
        let corrections = corrections.to_vec();
        self.pos += plain_text.len() as u64;
        if plain_text.len() >= DICTIONARY {
            self.dictionary.clear();
            self.dictionary
                .extend_from_slice(&plain_text[plain_text.len() - DICTIONARY..]);
        } else {
            self.dictionary.extend_from_slice(plain_text);
            let excess = self.dictionary.len().saturating_sub(DICTIONARY);
            self.dictionary.drain(..excess);
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let pool = self.pool.as_ref().unwrap().shared.clone();
        let chunk = self.chunks;
        self.chunks += 1;
        let ahead = 2 * self.threads;
        let job: Job = Box::new(move || {
            let text = Arc::new(text);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                recreate_chunk(&params, &text, &corrections, ahead, chunk, &pool)
            }))
            .unwrap_or_else(|_| {
                Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "chunk recreation panicked",
                ))
            });
            let _ = tx.send(r);
        });
        self.pool.as_ref().unwrap().submit(job);
        self.in_flight.push_back(rx);
    }

    /// Appends the output of done chunks in order, waiting until at most `keep` are left.
    fn collect(&mut self, keep: usize) -> Result<()> {
        while let Some(rx) = self.in_flight.front() {
            let r = if self.in_flight.len() > keep {
                rx.recv().unwrap()
            } else {
                match rx.try_recv() {
                    Ok(r) => r,
                    Err(_) => break,
                }
            };
            self.in_flight.pop_front();
            self.append(r?)?;
        }
        Ok(())
    }

    fn append(&mut self, c: ChunkOutput) -> Result<()> {
        let (_, offset) = self.writer.pending_bits();
        match c.aligned_tail {
            Some((head, bits, bits_len, blocks)) if offset != 0 => {
                #[cfg(test)]
                REALIGNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.writer.append_bits(&head, bits, bits_len);
                for b in &blocks {
                    self.writer.encode_block(b)?;
                }
                self.writer.flush();
            }
            _ => self.writer.append_bits(&c.bytes, c.bits, c.bits_len),
        }
        Ok(())
    }
}

/// A stream's first chunk record, within `config`'s limits.
fn read_first(config: &PreflateConfig, corrections: &[u8]) -> Result<ReconstructionData> {
    let r = ReconstructionData::read(corrections)?;
    if r.corrections.len() > config.correction_limit {
        return Err(PreflateError::new(
            ExitCode::InvalidPredictionData,
            "Decoded correction size limit exceeded",
        ));
    }
    if r.parameters.max_chain > config.max_chain_length {
        return Err(PreflateError::new(
            ExitCode::InvalidPredictionData,
            "Reconstruction chain depth limit exceeded",
        ));
    }
    Ok(r)
}

/// Recreates the chunk `text` holds from its corrections, with a predictor rebuilt from the
/// dictionary before it, from a byte boundary. Idle pool threads speculate for it.
fn recreate_chunk(
    params: &TokenPredictorParameters,
    text: &Arc<PlainText>,
    corrections: &[u8],
    ahead: usize,
    chunk: u64,
    pool: &Arc<PoolShared>,
) -> Result<ChunkOutput> {
    let mut predictor = TokenPredictor::new(params);
    if !text.prefix().is_empty() {
        predictor.warm_up_dictionary(text);
    }

    let wake = pool.clone();
    let oracle = oracle::new(params, text, ahead, Some(Box::new(move || wake.wake())));
    if let Some((_, shared)) = &oracle {
        let mut g = pool.state.lock().unwrap();
        let at = g.helpable.partition_point(|h| h.chunk < chunk);
        g.helpable.insert(
            at,
            Helpable {
                chunk,
                shared: shared.clone(),
                params: *params,
                text: text.clone(),
            },
        );
        drop(g);
        pool.wake();
    }
    let (oracle, shared) = oracle.unzip();

    let mut input = PreflateInput::new(text);
    let mut writer = DeflateWriter::new();
    let blocks = (|| {
        let mut decoder = PredictionDecoderCabac::new(VP8Reader::new(Cursor::new(corrections))?)?;
        predictor.set_oracle(oracle);
        recreate_blocks(&mut predictor, &mut decoder, &mut writer, &mut input)
    })();
    predictor.set_oracle(None);
    if let Some(shared) = shared {
        shared.stop();
        pool.state
            .lock()
            .unwrap()
            .helpable
            .retain(|h| !Arc::ptr_eq(&h.shared, &shared));
    }
    let blocks = blocks.context()?;
    writer.flush();
    let (bits, bits_len) = writer.pending_bits();

    let aligned_tail = blocks
        .iter()
        .position(|b| b.last || matches!(b.block_type, DeflateTokenBlockType::Stored { .. }))
        .map(|i| {
            let mut head = DeflateWriter::new();
            for b in &blocks[..i] {
                head.encode_block(b).unwrap();
            }
            head.flush();
            let (hb, hl) = head.pending_bits();
            let mut blocks = blocks;
            blocks.drain(..i);
            (head.detach_output(), hb, hl, blocks)
        });

    Ok(ChunkOutput {
        bytes: writer.detach_output(),
        bits,
        bits_len,
        aligned_tail,
    })
}

#[cfg(test)]
static REALIGNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Every sample recreated chunk by chunk, several chunks at once, must equal the original,
/// fed whole or in chunks small enough that they start at every bit offset.
#[test]
fn recreate_samples_in_parallel() {
    use crate::PreflateStreamProcessor;

    let mut files: Vec<_> =
        std::fs::read_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../samples"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".deflate"))
            .collect();
    files.sort();

    let mut chunked = 0;
    for f in files {
        let data = crate::utils::read_file(&f);
        for plain_text_limit in [128 << 20, 1 << 20, 64 << 10, 16 << 10] {
            let config = PreflateConfig {
                verify_compression: false,
                plain_text_limit,
                ..PreflateConfig::default()
            };
            let mut analyzer = PreflateStreamProcessor::new(&config);
            let mut chunks = Vec::new();
            let mut start = 0;
            while !analyzer.is_done() {
                // a single block may hold more plain text than the limit
                let Ok(r) = analyzer.decompress(&data[start..]) else {
                    break;
                };
                start += r.compressed_size;
                chunks.push((analyzer.plain_text().text().to_vec(), r.corrections));
                analyzer.shrink_to_dictionary();
            }
            for max_in_flight in [0, 2] {
                let mut recreator = ParallelRecreateStreamProcessor::new(config, max_in_flight);
                let mut out = Vec::new();
                for (plain, corrections) in &chunks {
                    out.extend(recreator.feed(plain, corrections).unwrap());
                }
                out.extend(recreator.finish().unwrap());
                assert!(out[..] == data[..start], "{f} limit {plain_text_limit}");
                if chunks.len() > 1 && matches!(recreator.mode, Mode::Parallel(_)) {
                    chunked += 1;
                }
            }
        }
    }
    let realigned = REALIGNED.load(std::sync::atomic::Ordering::Relaxed);
    println!("chunked in parallel {chunked}, realigned {realigned}");
    assert!(chunked >= 10 && realigned > 0, "{chunked} {realigned}");
}
