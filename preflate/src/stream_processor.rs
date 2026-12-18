/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

//! Responsible for performing preflate and recreation on a chunk by chunk basis

use std::io::{BufRead, Cursor};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use crate::cabac::vp8::{VP8Reader, VP8Writer};
use bitcode::{Decode, Encode};

use crate::{
    PreflateConfig, Result,
    cabac_codec::{PredictionDecoderCabac, PredictionEncoderCabac},
    deflate::{
        deflate_constants::{MAX_BLOCKS_PER_CHUNK, MAX_MATCH},
        deflate_reader::{DeflateContents, DeflateParser},
        deflate_token::{DeflateToken, DeflateTokenBlock, DeflateTokenBlockType},
        deflate_writer::DeflateWriter,
    },
    estimator::add_policy_estimator::DictionaryAddPolicy,
    estimator::preflate_parameter_estimator::{
        TokenPredictorParameters, estimate_preflate_parameters, estimate_preflate_parameters_with,
    },
    hash_chain_holder::new_link_chain_holder,
    link_chain::{Links, Publisher},
    preflate_error::{AddContext, ExitCode, PreflateError},
    preflate_input::{PlainText, PreflateInput},
    statistical_codec::{CodecCorrection, PredictionDecoder, PredictionEncoder},
    token_predictor::TokenPredictor,
};

/// Version byte written in front of the serialized `ReconstructionData`. Bump this whenever the
/// corrections format changes in a way that other versions cannot decode.
///
/// The high bit is set because unversioned blobs from 0.7 and earlier start with a small bitcode
/// byte (0x00 or 0x01 in practice), so they are rejected here instead of being misinterpreted.
pub(crate) const RECONSTRUCTION_DATA_VERSION: u8 = 0x81;

/// Version for records whose corrections may contain explicit distances (`DIST_ESCAPE` in
/// token_predictor.rs). Written when the stream continues past the first chunk or the first
/// chunk needed one, so releases that cannot decode them reject the record up front. Records
/// without escapes decode the same under both versions.
pub(crate) const RECONSTRUCTION_DATA_VERSION_ESCAPES: u8 = 0x82;

/// the data required to reconstruct the deflate stream exactly the way that it was
#[derive(Encode, Decode)]
pub(crate) struct ReconstructionData {
    pub parameters: TokenPredictorParameters,
    pub corrections: Vec<u8>,
}

impl ReconstructionData {
    #[cfg(test)]
    pub fn write(&self) -> Vec<u8> {
        self.write_version(RECONSTRUCTION_DATA_VERSION)
    }

    fn write_version(&self, version: u8) -> Vec<u8> {
        let mut data = vec![version];
        data.extend_from_slice(&bitcode::encode(self));
        data
    }

    pub(crate) fn read(data: &[u8]) -> Result<Self> {
        let result: Self = match data.split_first() {
            Some((&version, payload))
                if version == RECONSTRUCTION_DATA_VERSION
                    || version == RECONSTRUCTION_DATA_VERSION_ESCAPES =>
            {
                bitcode::decode(payload).map_err(|e| {
                    PreflateError::new(
                        ExitCode::InvalidCompressedWrapper,
                        format!("{:?}", e).as_str(),
                    )
                })
            }
            Some((&version, _)) => Err(PreflateError::new(
                ExitCode::InvalidCompressedWrapper,
                format!(
                    "unsupported corrections version {version:#04x}, expected {RECONSTRUCTION_DATA_VERSION:#04x} or {RECONSTRUCTION_DATA_VERSION_ESCAPES:#04x}"
                )
                .as_str(),
            )),
            None => Err(PreflateError::new(
                ExitCode::InvalidCompressedWrapper,
                "empty corrections",
            )),
        }?;
        result.parameters.validate()?;
        Ok(result)
    }
}

/// Result of a call to PreflateStreamProcessor::decompress
pub struct PreflateStreamChunkResult {
    /// the extra data that is needed to reconstruct the deflate stream exactly as it was written
    pub corrections: Vec<u8>,

    /// the number of bytes that were processed from the compressed stream (this will be exactly the
    /// data that will be recreated using the cabac_encoded data)
    pub compressed_size: usize,

    /// the parameters that were used to compress the stream. Only returned for the first
    /// chunk that is passed in.
    pub parameters: Option<TokenPredictorParameters>,

    pub blocks: Vec<DeflateTokenBlock>,
}

pub(crate) fn charge_effort(effort: &mut Option<u64>, amount: u64) -> Result<()> {
    if let Some(remaining) = effort {
        if let Some(balance) = remaining.checked_sub(amount) {
            *remaining = balance;
        } else {
            *remaining = 0;
            return Err(PreflateError::new(
                ExitCode::CompressionEffortLimit,
                "Compression effort limit exceeded",
            ));
        }
    }
    Ok(())
}

fn charge_prediction_effort(
    effort: &mut Option<u64>,
    blocks: &[DeflateTokenBlock],
    max_chain: u32,
) -> Result<()> {
    let mut tokens = 0u64;
    let mut stored = 0u64;
    for block in blocks {
        match &block.block_type {
            DeflateTokenBlockType::Stored { uncompressed } => {
                stored = stored.saturating_add(uncompressed.len() as u64);
            }
            DeflateTokenBlockType::Huffman {
                tokens: block_tokens,
                ..
            } => {
                tokens = tokens.saturating_add(block_tokens.len() as u64);
            }
        }
    }
    charge_effort(
        effort,
        stored.saturating_add(tokens.saturating_mul(u64::from(max_chain) * 2 + 8)),
    )
}

/// Takes a stream of deflate compressed data removes the deflate compression, recording the data
/// that can be used to reconstruct it along with the plain-text.
#[derive(Debug)]
pub struct PreflateStreamProcessor {
    predictor: Option<TokenPredictor>,
    validator: Option<Validator>,
    parser: DeflateParser,
    max_chain_length: u32,
    correction_limit: usize,
    remaining_effort: Option<u64>,
    parallel: bool,
    plain_text_limit: usize,
    /// corrupts the corrections the background validator is given, to test that it fails
    #[cfg(test)]
    corrupt_check: bool,
}

impl PreflateStreamProcessor {
    /// Creates a new PreflateStreamProcessor
    /// plain_text_limit: the maximum size of the plain text that will decompressed to memory
    /// verify: if true, the decompressed data will be recompressed and compared to the original as it is run
    pub fn new(config: &PreflateConfig) -> Self {
        Self {
            predictor: None,
            parser: DeflateParser::new(config.plain_text_limit),
            max_chain_length: config.max_chain_length,
            correction_limit: config.correction_limit,
            remaining_effort: config.compression_effort_limit,
            parallel: config.parallel,
            plain_text_limit: config.plain_text_limit,
            validator: config
                .verify_compression
                .then(|| Validator::new(RecreateStreamProcessor::with_config(*config))),
            #[cfg(test)]
            corrupt_check: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.parser.is_done()
    }

    /// The parameters the first chunk estimated, which every later chunk is predicted with.
    pub fn parameters(&self) -> Option<TokenPredictorParameters> {
        self.predictor.as_ref().map(|p| *p.params())
    }

    /// How far into the byte after the last chunk's compressed data the stream has been
    /// read: the next chunk starts with that byte, and resume takes this as skip_bits.
    pub fn next_skip_bits(&self) -> u32 {
        match self.parser.carried_bits() {
            0 => 0,
            n => 8 - n,
        }
    }

    /// Resumes analysis of a stream at a block boundary, so that chunks can be analyzed
    /// apart: `dictionary` is the plain text before the boundary (its last 32 KiB matter),
    /// which is `position` bytes into the stream's plain text, and the data given next starts
    /// with the byte holding the boundary, `skip_bits` into it. `params` are the first
    /// chunk's (parameters). Give `warm` the blocks before the next chunk first: they fill
    /// the predictor as analyzing the stream from its start would have.
    pub fn resume(
        config: &PreflateConfig,
        params: TokenPredictorParameters,
        dictionary: &[u8],
        position: u64,
        skip_bits: u32,
    ) -> Self {
        let mut p = Self::new(config);
        p.parser = DeflateParser::resume(config.plain_text_limit, dictionary, position, skip_bits);
        p.predictor = Some(TokenPredictor::new(&params));
        p
    }

    /// Parses the blocks of compressed_data, which must end with the byte holding the
    /// boundary the next chunk begins at (no whole block fits in its few bits), and fills a
    /// fresh predictor's hash chain from their tokens as warm_up does a segment's. Unless
    /// they start the stream, they must inflate to at least WARM_UP_BYTES: the window and the
    /// matches that reach into it. Returns the bytes taken; the chunk starts there,
    /// next_skip_bits into the byte.
    pub fn warm(&mut self, compressed_data: &[u8]) -> Result<usize> {
        let limit = self.parser.set_plain_text_limit(usize::MAX);
        let contents = self.parser.parse_with_effort(compressed_data, &mut None);
        self.parser.set_plain_text_limit(limit);
        let contents = contents?;
        let plain_text = self.parser.plain_text();
        let mut input = PreflateInput::new(plain_text);
        let start = input.pos();
        let end = start + plain_text.len() as u64;
        if start > 0 && end - start < u64::from(WARM_UP_BYTES) {
            return Err(PreflateError::new(
                ExitCode::InvalidParameter,
                "warm-up shorter than the window",
            ));
        }
        let params = *self.predictor.as_ref().unwrap().params();
        let warm_from = end.saturating_sub(u64::from(WARM_UP_BYTES));
        let mut predictor = TokenPredictor::new(&params);
        warm_up(&mut predictor, &contents.blocks, warm_from, &mut input);
        // the validator recompresses each chunk as recreation would: warmed alike
        let validator = self.validator.as_ref().map(|v| {
            let config = v.config();
            let mut p = TokenPredictor::new(&params);
            warm_up(
                &mut p,
                &contents.blocks,
                warm_from,
                &mut PreflateInput::new(plain_text),
            );
            (config, p)
        });
        self.predictor = Some(predictor);
        self.parser.shrink_to_dictionary();
        if let Some((config, p)) = validator {
            let skip = self.next_skip_bits();
            let boundary = if skip > 0 {
                compressed_data[contents.compressed_size]
            } else {
                0
            };
            let text = self.parser.plain_text();
            self.validator = Some(Validator::new(RecreateStreamProcessor::resumed(
                config,
                p,
                text.prefix(),
                text.total_length(),
                boundary,
                skip,
            )));
        }
        Ok(contents.compressed_size)
    }

    /// Waits for the checks of every chunk analyzed so far and returns the first failure.
    /// With verify_in_background, call it before using the corrections of an analyzer that
    /// stops short of the stream's end; the call that finishes the stream does it itself.
    /// Dropping the analyzer instead skips the checks still queued.
    pub fn finish_verification(&mut self) -> Result<()> {
        match &mut self.validator {
            Some(Validator::Background(v)) => v.finish(),
            _ => Ok(()),
        }
    }

    pub fn plain_text(&self) -> &PlainText {
        &self.parser.plain_text()
    }

    pub fn shrink_to_dictionary(&mut self) {
        self.parser.shrink_to_dictionary();
    }

    pub fn detach_plain_text(self) -> PlainText {
        self.parser.detach_plain_text()
    }

    fn check_max_chain(&self, params: &TokenPredictorParameters) -> Result<()> {
        if params.max_chain > self.max_chain_length {
            return Err(PreflateError::new(
                ExitCode::NoCompressionCandidates,
                format!(
                    "max_chain {} is larger than configured max_chain_length {}",
                    params.max_chain, self.max_chain_length
                ),
            ));
        }
        Ok(())
    }

    /// An estimated `AddFirst(n)` also selects zlib's greedy settings, so mistaking an `AddAll`
    /// compressor for it costs a lot. Returns `AddAll` parameters if they predict the start of
    /// the chunk better. Both are judged, and `AddAll` estimated, on the first MiB only, which
    /// costs a little precision but keeps the extra analysis small.
    fn add_all_if_better(
        &self,
        params: &TokenPredictorParameters,
        contents: &mut DeflateContents,
        effort: &mut Option<u64>,
    ) -> Result<Option<TokenPredictorParameters>> {
        const SAMPLE_BYTES: usize = 1 << 20;

        let mut sample_len = 0;
        let mut sample_blocks = 0;
        while sample_len < SAMPLE_BYTES && sample_blocks < contents.blocks.len() {
            sample_len += block_plain_len(&contents.blocks[sample_blocks]) as usize;
            sample_blocks += 1;
        }
        let sample_text =
            PlainText::new_with_data(self.parser.plain_text().text()[..sample_len].to_vec());

        let rest = contents.blocks.split_off(sample_blocks);
        let alt = self.add_all_is_better(params, contents, &sample_text, effort);
        contents.blocks.extend(rest);
        alt
    }

    fn add_all_is_better(
        &self,
        params: &TokenPredictorParameters,
        sample: &DeflateContents,
        sample_text: &PlainText,
        effort: &mut Option<u64>,
    ) -> Result<Option<TokenPredictorParameters>> {
        charge_effort(effort, (sample_text.len() as u64).saturating_mul(6))?;
        let Ok(alt) = estimate_preflate_parameters_with(
            sample,
            sample_text,
            Some(DictionaryAddPolicy::AddAll),
        ) else {
            return Ok(None);
        };
        if self.check_max_chain(&alt).is_err() {
            return Ok(None);
        }
        let alt_len =
            predict_corrections(&alt, &sample.blocks, sample_text, effort, self.parallel)?
                .1
                .len();
        let len = predict_corrections(params, &sample.blocks, sample_text, effort, self.parallel)?
            .1
            .len();
        Ok((alt_len < len).then_some(alt))
    }

    /// decompresses a deflate stream and returns the plaintext and cabac_encoded data that can be used to reconstruct it
    pub fn decompress(&mut self, compressed_data: &[u8]) -> Result<PreflateStreamChunkResult> {
        let mut effort = self.remaining_effort;
        let result = self.decompress_with_effort(compressed_data, &mut effort);
        self.remaining_effort = effort;
        result
    }

    /// Analyzes a stream while charging the optional compression-only work budget.
    pub fn decompress_with_effort(
        &mut self,
        compressed_data: &[u8],
        effort: &mut Option<u64>,
    ) -> Result<PreflateStreamChunkResult> {
        // a chunk checked in the background fails the call after it
        if let Some(Validator::Background(v)) = &mut self.validator {
            v.poll()?;
        }
        let (mut contents, overlapped) = if self.predictor.is_some() && self.can_overlap(effort) {
            let (contents, cabac_encoded) = self.parse_and_predict(compressed_data, effort)?;
            (contents, Some(cabac_encoded))
        } else {
            (
                self.parser.parse_with_effort(compressed_data, effort)?,
                None,
            )
        };

        if self.predictor.is_none() {
            // Up to six hash-table candidates traverse the plaintext in the estimator.
            charge_effort(
                effort,
                (self.parser.plain_text().len() as u64).saturating_mul(6),
            )?;
        }

        if let Some(predictor) = &mut self.predictor {
            let cabac_encoded = if let Some(cabac_encoded) = overlapped {
                cabac_encoded
            } else {
                let mut cabac_encoded = Vec::new();
                let mut cabac_encoder =
                    PredictionEncoderCabac::new(VP8Writer::new(&mut cabac_encoded).unwrap());
                charge_prediction_effort(effort, &contents.blocks, predictor.max_chain())?;
                let plain_text = self.parser.plain_text();

                // we are missing the last couple hashes in the dictionary since we didn't
                // have the full plaintext yet.
                predictor.add_missing_previous_hash(&PreflateInput::new(plain_text));

                predict_blocks_parallel(
                    &contents.blocks,
                    predictor,
                    &mut cabac_encoder,
                    plain_text,
                    self.parallel,
                )?;

                cabac_encoder.finish();
                drop(cabac_encoder);
                cabac_encoded
            };
            if cabac_encoded.len() > self.correction_limit {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Correction size limit exceeded",
                ));
            }

            self.validate(
                &cabac_encoded,
                &compressed_data[..contents.compressed_size],
                &contents,
            )?;

            Ok(PreflateStreamChunkResult {
                corrections: cabac_encoded,
                compressed_size: contents.compressed_size,
                parameters: None,
                blocks: contents.blocks,
            })
        } else {
            let mut params =
                estimate_preflate_parameters(&contents, self.parser.plain_text()).context()?;
            self.check_max_chain(&params)?;
            if params.add_policy.may_be_add_all()
                && let Some(alt) = self.add_all_if_better(&params, &mut contents, effort)?
            {
                params = alt;
            }

            let (token_predictor, cabac_encoded) = predict_corrections(
                &params,
                &contents.blocks,
                self.parser.plain_text(),
                effort,
                self.parallel,
            )?;

            if cabac_encoded.len() > self.correction_limit {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Correction size limit exceeded",
                ));
            }

            let reconstruction_data = ReconstructionData {
                parameters: params,
                corrections: cabac_encoded,
            }
            .write_version(if token_predictor.escaped() || !self.parser.is_done() {
                RECONSTRUCTION_DATA_VERSION_ESCAPES
            } else {
                RECONSTRUCTION_DATA_VERSION
            });
            if reconstruction_data.len() > self.correction_limit {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Correction size limit exceeded",
                ));
            }

            self.predictor = Some(token_predictor);

            self.validate(
                &reconstruction_data,
                &compressed_data[..contents.compressed_size],
                &contents,
            )?;

            Ok(PreflateStreamChunkResult {
                corrections: reconstruction_data,
                compressed_size: contents.compressed_size,
                parameters: Some(params),
                blocks: contents.blocks,
            })
        }
    }

    /// Recompresses the chunk just analyzed from its corrections, as recreation would, and
    /// requires the stream's bytes back: here, or on the validator's thread, whose failures
    /// come back by the call that reports the stream done.
    fn validate(
        &mut self,
        corrections: &[u8],
        compressed: &[u8],
        _contents: &DeflateContents,
    ) -> Result<()> {
        let text = self.parser.plain_text().text();
        match &mut self.validator {
            None => Ok(()),
            Some(Validator::Inline(validator)) => {
                let (recompressed, _rec_blocks) =
                    validator.recompress(&mut Cursor::new(text), corrections)?;

                #[cfg(test)]
                for i in 0.._contents.blocks.len() {
                    crate::utils::assert_block_eq(&_contents.blocks[i], &_rec_blocks[i]);
                }

                // we should always succeed here in test code
                #[cfg(test)]
                crate::utils::assert_eq_array(&recompressed, compressed);

                if recompressed[..] != compressed[..] {
                    return Err(PreflateError::new(
                        ExitCode::RoundtripMismatch,
                        "recompressed data does not match original",
                    ));
                }
                Ok(())
            }
            Some(Validator::Background(v)) => {
                #[allow(unused_mut)]
                let mut corrections = corrections.to_vec();
                #[cfg(test)]
                if self.corrupt_check {
                    let i = corrections.len() / 2;
                    corrections[i] ^= 0x55;
                }
                v.submit(CheckJob {
                    plain_text: text.to_vec(),
                    corrections,
                    compressed: compressed.to_vec(),
                })?;
                if self.parser.is_done() {
                    v.finish()?;
                }
                Ok(())
            }
        }
    }

    /// Whether parse_and_predict may run this chunk. Parsing and prediction then charge the
    /// budget in another order, so it must cover the worst case, where no charge can fail.
    fn can_overlap(&self, effort: &Option<u64>) -> bool {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        if !self.parallel
            || threads < 2
            || self.plain_text_limit < PARALLEL_MIN_PLAIN_TEXT
            || self.parser.plain_text().len() != 0
        {
            return false;
        }
        let max_chain = u64::from(self.predictor.as_ref().unwrap().max_chain());
        let worst = (self.plain_text_limit as u64)
            .saturating_mul(2 * max_chain + 10)
            .saturating_add(512 * (MAX_BLOCKS_PER_CHUNK as u64 + 1));
        effort.is_none_or(|e| e >= worst)
    }

    /// Parses a continuation chunk while predicting it, giving the corrections that parsing
    /// then predict_blocks_parallel would. Each segment is predicted on a worker once
    /// LOOKAHEAD bytes past it are parsed, from a copy of its plain text, and the corrections
    /// are encoded in stream order as segments finish.
    fn parse_and_predict(
        &mut self,
        compressed_data: &[u8],
        effort: &mut Option<u64>,
    ) -> Result<(DeflateContents, Vec<u8>)> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let target = (OVERLAP_SEGMENT_BYTES / threads)
            .min(self.plain_text_limit / (threads * SEGMENTS_PER_THREAD))
            .clamp(WARM_UP_BYTES as usize, OVERLAP_SEGMENT_BYTES / 2) as u64;
        let parser = &mut self.parser;
        let predictor = self.predictor.as_mut().unwrap();
        let params = *predictor.params();
        let max_chain = predictor.max_chain();
        let mut cabac_encoded = Vec::new();

        let abort = AtomicBool::new(false);
        let (job_tx, job_rx) = mpsc::channel::<SegmentJob>();
        let job_rx = Mutex::new(job_rx);
        let (msg_tx, msg_rx) = mpsc::channel::<SegmentMsg>();

        let (parsed, encoded, segments) = std::thread::scope(|s| {
            let (abort, job_rx, params) = (&abort, &job_rx, &params);
            for _ in 1..threads {
                let msg_tx = msg_tx.clone();
                s.spawn(move || {
                    loop {
                        // the guard must drop before the job runs
                        let job = job_rx.lock().unwrap().recv();
                        let Ok(job) = job else { break };
                        if abort.load(Ordering::Relaxed) {
                            continue;
                        }
                        let r = predict_piece(&job, params)
                            .map(|(rec, p)| (rec, p.escaped(), job.last.then_some(p)));
                        let _ = msg_tx.send(SegmentMsg::Done(job.k, r));
                    }
                });
            }
            let encoder = s.spawn(|| {
                let r = encode_in_order(predictor, &mut cabac_encoded, msg_rx);
                if r.is_err() {
                    abort.store(true, Ordering::Relaxed);
                }
                r
            });

            let mut d = Dispatcher {
                target,
                chunk_start: parser.plain_text().total_length(),
                text_len: 0,
                segments: Vec::new(),
                open: Segment::default(),
                awaiting: None,
                job_tx,
                msg_tx,
            };
            d.open.start = d.chunk_start;
            let parsed = parser.parse_blocks(compressed_data, effort, &mut |block, text| {
                d.add(block, text)
            });
            if parsed.is_ok() {
                d.finish(parser.plain_text());
            } else {
                abort.store(true, Ordering::Relaxed);
                let _ = d.msg_tx.send(SegmentMsg::Abort);
            }
            let segments = std::mem::take(&mut d.segments);
            drop(d);
            let encoded = match encoder.join() {
                Ok(r) => r,
                Err(p) => std::panic::resume_unwind(p),
            };
            (parsed, encoded, segments)
        });

        let compressed_size = parsed?;
        let (escaped, last) = encoded?;
        if let Some(last) = last {
            *predictor = last;
            predictor.add_escaped(escaped);
        }

        let mut blocks = Vec::new();
        for segment in segments {
            let segment = Arc::try_unwrap(segment).ok().unwrap();
            blocks.extend(segment.blocks);
        }
        charge_prediction_effort(effort, &blocks, max_chain)?;

        Ok((
            DeflateContents {
                compressed_size,
                blocks,
            },
            cabac_encoded,
        ))
    }
}

/// Bytes past a segment's end its plain text copy holds, so that predictions near the end see
/// the same: matches look MAX_MATCH ahead, hash updates up to MAX_UPDATE_HASH_BATCH plus the
/// hash's bytes.
const LOOKAHEAD: u64 = 1024;

/// Divided by the threads, the segment length parse_and_predict aims for. With many threads
/// the parse limits a chunk, and smaller segments leave less to predict after it ends; with
/// few, prediction does, and larger segments repeat less warm-up.
const OVERLAP_SEGMENT_BYTES: usize = 2 << 20;

#[derive(Default)]
struct Segment {
    blocks: Vec<DeflateTokenBlock>,
    /// stream position of each block
    starts: Vec<u64>,
    start: u64,
    end: u64,
}

struct SegmentJob {
    k: usize,
    /// the segment before, whose blocks from warm_block on warm the hash chain up
    prev: Option<Arc<Segment>>,
    warm_block: usize,
    segment: Arc<Segment>,
    /// plain text from prev.starts[warm_block], or from the prefix for the first segment,
    /// to LOOKAHEAD past the segment or the end of the chunk
    piece: PlainText,
    /// holds the chunk's last block
    last: bool,
}

#[allow(clippy::type_complexity)]
enum SegmentMsg {
    First(SegmentJob),
    Done(
        usize,
        Result<(RecordingEncoder, bool, Option<TokenPredictor>)>,
    ),
    Total(usize),
    Abort,
}

/// Cuts parsed blocks into segments and hands each out once LOOKAHEAD bytes past it are
/// parsed: the first to the encoder thread, which predicts it with the chunk's predictor,
/// the rest to workers.
struct Dispatcher {
    target: u64,
    chunk_start: u64,
    text_len: usize,
    segments: Vec<Arc<Segment>>,
    open: Segment,
    /// closed, waiting for LOOKAHEAD bytes after it
    awaiting: Option<Segment>,
    job_tx: mpsc::Sender<SegmentJob>,
    msg_tx: mpsc::Sender<SegmentMsg>,
}

impl Dispatcher {
    fn add(&mut self, block: DeflateTokenBlock, text: &PlainText) {
        self.open.blocks.push(block);
        self.open
            .starts
            .push(self.chunk_start + self.text_len as u64);
        self.text_len = text.len();
        self.open.end = self.chunk_start + self.text_len as u64;

        if let Some(a) = &self.awaiting
            && self.open.end - a.end >= LOOKAHEAD
        {
            let a = self.awaiting.take().unwrap();
            self.dispatch(a, false, text);
        }
        // target >= WARM_UP_BYTES > LOOKAHEAD, so the segment before is out by now
        if self.open.end - self.open.start >= self.target {
            debug_assert!(self.awaiting.is_none());
            let next = Segment {
                start: self.open.end,
                end: self.open.end,
                ..Segment::default()
            };
            self.awaiting = Some(std::mem::replace(&mut self.open, next));
        }
    }

    fn finish(&mut self, text: &PlainText) {
        if let Some(a) = self.awaiting.take() {
            let last = self.open.blocks.is_empty();
            self.dispatch(a, last, text);
        }
        if !self.open.blocks.is_empty() || self.segments.is_empty() {
            let open = std::mem::take(&mut self.open);
            self.dispatch(open, true, text);
        }
        let _ = self.msg_tx.send(SegmentMsg::Total(self.segments.len()));
    }

    fn dispatch(&mut self, segment: Segment, last: bool, text: &PlainText) {
        let k = self.segments.len();
        let end = ((segment.end + LOOKAHEAD).min(self.chunk_start + self.text_len as u64)
            - self.chunk_start) as usize;
        let segment = Arc::new(segment);
        if k == 0 {
            let _ = self.msg_tx.send(SegmentMsg::First(SegmentJob {
                k,
                prev: None,
                warm_block: 0,
                segment: segment.clone(),
                piece: text.head(end),
                last,
            }));
        } else {
            // every segment spans at least WARM_UP_BYTES, so the warm-up starts in prev
            let prev = self.segments[k - 1].clone();
            let warm_from = segment.start - u64::from(WARM_UP_BYTES);
            let warm_block = prev.starts.partition_point(|&s| s <= warm_from) - 1;
            let start = (prev.starts[warm_block] - self.chunk_start) as usize;
            let _ = self.job_tx.send(SegmentJob {
                k,
                prev: Some(prev),
                warm_block,
                segment: segment.clone(),
                piece: text.slice(start, end),
                last,
            });
        }
        self.segments.push(segment);
    }
}

/// Predicts a segment after the first with a predictor of its own, warmed up as
/// predict_segment does.
fn predict_piece(
    job: &SegmentJob,
    params: &TokenPredictorParameters,
) -> Result<(RecordingEncoder, TokenPredictor)> {
    let mut predictor = TokenPredictor::new(params);
    let mut input = PreflateInput::new(&job.piece);
    let prev = job.prev.as_ref().unwrap();
    warm_up(
        &mut predictor,
        &prev.blocks[job.warm_block..],
        job.segment.start - u64::from(WARM_UP_BYTES),
        &mut input,
    );
    let mut recorder = RecordingEncoder::default();
    predict_segment_blocks(
        &job.segment.blocks,
        job.last,
        &mut predictor,
        &mut recorder,
        &mut input,
    )?;
    Ok((recorder, predictor))
}

/// Predicts the first segment with `predictor` and replays the others' corrections after it
/// in order. Returns whether any segment escaped and, if there were several, the last one's
/// predictor, to continue the stream with.
fn encode_in_order(
    predictor: &mut TokenPredictor,
    out: &mut Vec<u8>,
    rx: mpsc::Receiver<SegmentMsg>,
) -> Result<(bool, Option<TokenPredictor>)> {
    let mut encoder = PredictionEncoderCabac::new(VP8Writer::new(out).unwrap());
    let mut done = Vec::new();
    let mut first_done = false;
    let mut next = 1;
    let mut total = usize::MAX;
    let mut escaped = false;
    let mut last = None;
    while !first_done || next < total {
        match rx.recv() {
            Ok(SegmentMsg::First(job)) => {
                let mut input = PreflateInput::new(&job.piece);
                // we are missing the last couple hashes in the dictionary since we didn't
                // have the full plaintext yet.
                predictor.add_missing_previous_hash(&input);
                predict_segment_blocks(
                    &job.segment.blocks,
                    job.last,
                    predictor,
                    &mut encoder,
                    &mut input,
                )?;
                escaped = predictor.escaped();
                first_done = true;
            }
            Ok(SegmentMsg::Done(k, r)) => {
                if done.len() <= k {
                    done.resize_with(k + 1, || None);
                }
                done[k] = Some(r);
            }
            Ok(SegmentMsg::Total(n)) => total = n,
            Ok(SegmentMsg::Abort) | Err(_) => {
                return Err(PreflateError::new(ExitCode::InvalidDeflate, "parse failed"));
            }
        }
        while first_done && next < done.len() && done[next].is_some() {
            let (recorder, segment_escaped, segment_predictor) = done[next].take().unwrap()?;
            recorder.replay(&mut encoder);
            escaped |= segment_escaped;
            last = segment_predictor.or(last);
            next += 1;
        }
    }
    encoder.finish();
    Ok((escaped, last))
}

/// predict_block_range over a segment's blocks; last if they end the chunk.
fn predict_segment_blocks(
    blocks: &[DeflateTokenBlock],
    last: bool,
    token_predictor: &mut TokenPredictor,
    encoder: &mut impl PredictionEncoder,
    input: &mut PreflateInput,
) -> Result<()> {
    for (i, block) in blocks.iter().enumerate() {
        let last = last && i == blocks.len() - 1;
        token_predictor.predict_block(block, encoder, input, last)?;
        encoder.encode_correction_bool(CodecCorrection::EndOfChunk, last, input.remaining() == 0);
    }
    if last {
        assert!(input.remaining() == 0);
    }
    Ok(())
}

/// Fills the hash chain from blocks, which start at input, with the tokens that end past
/// warm_from, so that lookups after it find what a predictor run from the start would.
fn warm_up(
    predictor: &mut TokenPredictor,
    blocks: &[DeflateTokenBlock],
    warm_from: u64,
    input: &mut PreflateInput,
) {
    let mut started = false;
    let mut commit = |predictor: &mut TokenPredictor,
                      token: &DeflateToken,
                      len: u32,
                      input: &mut PreflateInput| {
        if input.pos() + u64::from(len) <= warm_from {
            input.advance(len);
        } else {
            if !started {
                predictor.start_at(input.pos());
                started = true;
            }
            predictor.commit_token(token, input);
        }
    };

    for block in blocks {
        match &block.block_type {
            DeflateTokenBlockType::Stored { uncompressed } => {
                for &c in uncompressed.iter() {
                    commit(predictor, &DeflateToken::Literal(c), 1, input);
                }
            }
            DeflateTokenBlockType::Huffman { tokens, .. } => {
                for t in tokens.iter() {
                    let len = match t {
                        DeflateToken::Literal(_) => 1,
                        DeflateToken::Reference(r) => r.len(),
                    };
                    commit(predictor, t, len, input);
                }
            }
        }
    }
}

/// Decompresses a deflate stream and returns the plaintext and diff data that can be used to reconstruct it
/// via recreate_whole_deflate_stream
pub fn preflate_whole_deflate_stream(
    compressed_data: &[u8],
    config: &PreflateConfig,
) -> Result<(PreflateStreamChunkResult, PlainText)> {
    let mut state = PreflateStreamProcessor::new(config);
    let r = state.decompress(compressed_data)?;

    Ok((r, state.parser.detach_plain_text()))
}

/// The recreator that checks each analyzed chunk, on the analyzing thread or its own.
#[derive(Debug)]
enum Validator {
    Inline(RecreateStreamProcessor),
    Background(BackgroundValidator),
}

impl Validator {
    fn new(recreator: RecreateStreamProcessor) -> Self {
        if recreator.config.verify_in_background {
            Validator::Background(BackgroundValidator::new(recreator))
        } else {
            Validator::Inline(recreator)
        }
    }

    fn config(&self) -> PreflateConfig {
        match self {
            Validator::Inline(r) => r.config,
            Validator::Background(v) => v.config,
        }
    }
}

/// A chunk to check: recompressed from its plain text and corrections, it must give
/// `compressed`.
struct CheckJob {
    plain_text: Vec<u8>,
    corrections: Vec<u8>,
    compressed: Vec<u8>,
}

/// Checks chunks in order on a thread of its own, one chunk behind the analysis. The first
/// failure is kept and returned by every call after.
#[derive(Debug)]
struct BackgroundValidator {
    config: PreflateConfig,
    jobs: Option<mpsc::SyncSender<CheckJob>>,
    results: mpsc::Receiver<Result<()>>,
    pending: usize,
    failed: Option<PreflateError>,
    /// set when dropped, so that chunks not yet checked are skipped
    abort: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl BackgroundValidator {
    fn new(mut recreator: RecreateStreamProcessor) -> Self {
        let config = recreator.config;
        let (jobs, job_rx) = mpsc::sync_channel::<CheckJob>(1);
        let (result_tx, results) = mpsc::channel();
        let abort = Arc::new(AtomicBool::new(false));
        let stop = abort.clone();
        let thread = std::thread::spawn(move || {
            let mut failed = false;
            for job in job_rx {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                // after a failure the recreator's state is not the stream's: fail the rest
                let r = if failed {
                    Err(PreflateError::new(
                        ExitCode::RoundtripMismatch,
                        "an earlier chunk failed its check",
                    ))
                } else {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        check(&mut recreator, &job)
                    }))
                    .unwrap_or_else(|_| {
                        Err(PreflateError::new(
                            ExitCode::AssertionFailure,
                            "recompression panicked",
                        ))
                    })
                };
                failed |= r.is_err();
                if result_tx.send(r).is_err() {
                    break;
                }
            }
        });
        Self {
            config,
            jobs: Some(jobs),
            results,
            pending: 0,
            failed: None,
            abort,
            thread: Some(thread),
        }
    }

    fn take(&mut self, r: std::result::Result<Result<()>, mpsc::RecvError>) {
        self.pending -= 1;
        let r = r.unwrap_or_else(|_| {
            Err(PreflateError::new(
                ExitCode::AssertionFailure,
                "validator thread ended",
            ))
        });
        if let Err(e) = r {
            self.failed.get_or_insert(e);
        }
    }

    /// The first failure of the chunks checked so far, without waiting.
    fn poll(&mut self) -> Result<()> {
        while self.pending > 0 {
            match self.results.try_recv() {
                Ok(r) => self.take(Ok(r)),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => self.take(Err(mpsc::RecvError)),
            }
        }
        match &self.failed {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Queues a chunk once the one before is checked: a failure comes back from the call
    /// after the chunk's own, and one chunk's copies are held.
    fn submit(&mut self, job: CheckJob) -> Result<()> {
        self.finish()?;
        if self.jobs.as_ref().unwrap().send(job).is_err() {
            return Err(PreflateError::new(
                ExitCode::AssertionFailure,
                "validator thread ended",
            ));
        }
        self.pending += 1;
        Ok(())
    }

    /// Waits until every chunk queued is checked.
    fn finish(&mut self) -> Result<()> {
        while self.pending > 0 {
            let r = self.results.recv();
            self.take(r);
        }
        self.poll()
    }
}

impl Drop for BackgroundValidator {
    fn drop(&mut self) {
        // the chunk being checked finishes; those queued behind it are skipped
        self.abort.store(true, Ordering::Relaxed);
        self.jobs = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn check(recreator: &mut RecreateStreamProcessor, job: &CheckJob) -> Result<()> {
    let (recompressed, _) =
        recreator.recompress(&mut Cursor::new(&job.plain_text), &job.corrections)?;
    if recompressed != job.compressed {
        let at = recompressed
            .iter()
            .zip(&job.compressed)
            .position(|(a, b)| a != b)
            .unwrap_or(recompressed.len().min(job.compressed.len()));
        return Err(PreflateError::new(
            ExitCode::RoundtripMismatch,
            format!(
                "recompressed data does not match original at byte {at} of {}",
                job.compressed.len()
            ),
        ));
    }
    Ok(())
}

/// recreates the original deflate stream, piece-by-piece
#[derive(Debug)]
pub struct RecreateStreamProcessor {
    predictor: Option<TokenPredictor>,
    writer: DeflateWriter,
    plain_text: PlainText,
    config: PreflateConfig,
}

impl RecreateStreamProcessor {
    pub fn new() -> Self {
        Self::with_config(PreflateConfig::default())
    }

    /// A recreator at a block boundary a resumed analysis was warmed to: `predictor` warmed
    /// as its was, `dictionary` the plain text before, ending at `position`, and the first
    /// `skip_bits` bits of the byte holding the boundary, the block before's end, pending.
    pub(crate) fn resumed(
        config: PreflateConfig,
        predictor: TokenPredictor,
        dictionary: &[u8],
        position: u64,
        boundary_byte: u8,
        skip_bits: u32,
    ) -> Self {
        let mut writer = DeflateWriter::new();
        if skip_bits > 0 {
            writer.append_bits(
                &[],
                u64::from(boundary_byte) & ((1 << skip_bits) - 1),
                skip_bits,
            );
        }
        Self {
            predictor: Some(predictor),
            writer,
            plain_text: PlainText::with_prefix(dictionary, &[], position),
            config,
        }
    }

    pub fn with_config(config: PreflateConfig) -> Self {
        Self {
            predictor: None,
            writer: DeflateWriter::new(),
            plain_text: PlainText::new(),
            config,
        }
    }

    pub fn recompress(
        &mut self,
        plain_text: &mut impl BufRead,
        corrections: &[u8],
    ) -> Result<(Vec<u8>, Vec<DeflateTokenBlock>)> {
        if corrections.len() > self.config.correction_limit {
            return Err(PreflateError::new(
                ExitCode::InvalidPredictionData,
                "Correction size limit exceeded",
            ));
        }
        loop {
            let buf = plain_text.fill_buf().context()?;
            let buf_len = buf.len();
            if buf_len == 0 {
                break;
            }

            if buf_len
                > self
                    .config
                    .plain_text_limit
                    .saturating_sub(self.plain_text.len())
            {
                return Err(PreflateError::new(
                    ExitCode::PlainTextLimit,
                    "Reconstruction plaintext limit exceeded",
                ));
            }
            self.plain_text.check_growth(buf_len)?;
            self.plain_text.append(buf);

            plain_text.consume(buf_len);
        }

        let mut input = PreflateInput::new(&self.plain_text);

        if let Some(predictor) = &mut self.predictor {
            let mut cabac_decoder =
                PredictionDecoderCabac::new(VP8Reader::new(Cursor::new(corrections))?)?;

            if crate::oracle::position_determined(predictor.params()) {
                // recreate_blocks_parallel may have walked links instead of keeping the chain
                predictor.warm_up_dictionary(&self.plain_text);
            } else {
                predictor.add_missing_previous_hash(&input);
            }

            let blocks = recreate_blocks_parallel(
                predictor,
                &mut cabac_decoder,
                &mut self.writer,
                &mut input,
                &self.plain_text,
                oracle_workers(self.config.parallel),
            )
            .context()?;

            self.plain_text.shrink_to_dictionary();

            self.writer.flush();

            Ok((self.writer.detach_output(), blocks))
        } else {
            let r = ReconstructionData::read(corrections)?;
            if r.corrections.len() > self.config.correction_limit {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Decoded correction size limit exceeded",
                ));
            }
            if r.parameters.max_chain > self.config.max_chain_length {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Reconstruction chain depth limit exceeded",
                ));
            }

            let mut predictor = TokenPredictor::new(&r.parameters);

            let mut cabac_decoder =
                PredictionDecoderCabac::new(VP8Reader::new(Cursor::new(r.corrections))?)?;

            let blocks = recreate_blocks_parallel(
                &mut predictor,
                &mut cabac_decoder,
                &mut self.writer,
                &mut input,
                &self.plain_text,
                oracle_workers(self.config.parallel),
            )
            .context()?;

            self.predictor = Some(predictor);

            self.plain_text.shrink_to_dictionary();

            self.writer.flush();

            Ok((self.writer.detach_output(), blocks))
        }
    }
}

/// recompresses a deflate stream using the cabac_encoded data that was returned from decompress_deflate_stream
pub fn recreate_whole_deflate_stream(
    plain_text: &[u8],
    prediction_corrections: &[u8],
) -> Result<Vec<u8>> {
    let mut state = RecreateStreamProcessor::new();

    let (recompressed, _) =
        state.recompress(&mut Cursor::new(&plain_text), prediction_corrections)?;

    Ok(recompressed)
}

/// takes a deflate compressed stream, analyzes it, decoompresses it, and records
/// any differences in the encoder codec
#[cfg(test)]
fn encode_mispredictions(
    deflate: &crate::deflate::deflate_reader::DeflateContents,
    plain_text: &PlainText,
    params: &TokenPredictorParameters,
    encoder: &mut impl PredictionEncoder,
) -> Result<()> {
    let mut input = PreflateInput::new(plain_text);

    let mut token_predictor = TokenPredictor::new(&params);

    predict_blocks(&deflate.blocks, &mut token_predictor, encoder, &mut input)?;

    Ok(())
}

/// Predicts `blocks` from the start of `plain_text`, returning the predictor to continue with
/// and the corrections.
fn predict_corrections(
    params: &TokenPredictorParameters,
    blocks: &[DeflateTokenBlock],
    plain_text: &PlainText,
    effort: &mut Option<u64>,
    parallel: bool,
) -> Result<(TokenPredictor, Vec<u8>)> {
    charge_prediction_effort(effort, blocks, params.max_chain)?;

    let mut corrections = Vec::new();
    let mut encoder = PredictionEncoderCabac::new(VP8Writer::new(&mut corrections).unwrap());
    let mut token_predictor = TokenPredictor::new(params);
    predict_blocks_parallel(
        blocks,
        &mut token_predictor,
        &mut encoder,
        plain_text,
        parallel,
    )?;
    encoder.finish();
    drop(encoder);

    Ok((token_predictor, corrections))
}

fn predict_blocks(
    blocks: &[DeflateTokenBlock],
    token_predictor: &mut TokenPredictor,
    encoder: &mut impl PredictionEncoder,
    input: &mut PreflateInput,
) -> Result<()> {
    if blocks.len() > MAX_BLOCKS_PER_CHUNK {
        return Err(PreflateError::new(
            ExitCode::InvalidPredictionData,
            "Block count exceeds per-chunk limit",
        ));
    }
    predict_block_range(blocks, 0, blocks.len(), token_predictor, encoder, input)
}

fn predict_block_range(
    blocks: &[DeflateTokenBlock],
    first: usize,
    end: usize,
    token_predictor: &mut TokenPredictor,
    encoder: &mut impl PredictionEncoder,
    input: &mut PreflateInput,
) -> Result<()> {
    for i in first..end {
        let last = i == blocks.len() - 1;
        token_predictor.predict_block(&blocks[i], encoder, input, last)?;
        // end of stream normally is the last block
        encoder.encode_correction_bool(CodecCorrection::EndOfChunk, last, input.remaining() == 0);
    }
    if end == blocks.len() {
        assert!(input.remaining() == 0);
    }
    Ok(())
}

/// Below this much plain text, prediction stays on one thread.
#[cfg(not(test))]
const PARALLEL_MIN_PLAIN_TEXT: usize = 1 << 18;
#[cfg(test)]
const PARALLEL_MIN_PLAIN_TEXT: usize = 0;

/// Segments per thread, so that segments that predict slower than others still balance.
const SEGMENTS_PER_THREAD: usize = 4;

/// How far before a segment its hash chain is filled. Lookups never reach further back than
/// the window, so beyond this the chain only has entries every search stops at anyway.
pub(crate) const WARM_UP_BYTES: u32 = (1 << 15) + 2 * MAX_MATCH + 16;

const CORRECTIONS: [CodecCorrection; CodecCorrection::MAX as usize] = [
    CodecCorrection::TokenCount,
    CodecCorrection::BlockTypeCorrection,
    CodecCorrection::LenCorrection,
    CodecCorrection::DistOnlyCorrection,
    CodecCorrection::DistAfterLenCorrection,
    CodecCorrection::TreeCodeBitLengthCorrection,
    CodecCorrection::LDTypeCorrection,
    CodecCorrection::RepeatCountCorrection,
    CodecCorrection::LDBitLengthCorrection,
    CodecCorrection::TreeCodeCountCorrection,
    CodecCorrection::LiteralCountCorrection,
    CodecCorrection::DistanceCountCorrection,
    CodecCorrection::UncompressBlockLenCorrection,
    CodecCorrection::Last,
    CodecCorrection::EndOfChunk,
    CodecCorrection::LiteralPredictionWrong,
    CodecCorrection::ReferencePredictionWrong,
];

/// Records corrections, one byte each when the value is below 7, so that a segment
/// predicted on another thread can be replayed into the real encoder in stream order.
#[derive(Default)]
struct RecordingEncoder {
    buf: Vec<u8>,
}

impl PredictionEncoder for RecordingEncoder {
    fn encode_correction(&mut self, action: CodecCorrection, value: u32) {
        debug_assert!(CORRECTIONS[action as usize] == action);
        let small = value.min(7);
        self.buf.push(((action as u8) << 3) | small as u8);
        if small == 7 {
            let mut v = value - 7;
            loop {
                let b = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    self.buf.push(b);
                    break;
                }
                self.buf.push(b | 0x80);
            }
        }
    }

    fn encode_verify_state(&mut self, _message: &'static str, _checksum: u64) {}

    fn finish(&mut self) {}
}

impl RecordingEncoder {
    fn replay(&self, encoder: &mut impl PredictionEncoder) {
        let mut i = 0;
        while i < self.buf.len() {
            let b = self.buf[i];
            i += 1;
            let mut value = u32::from(b & 7);
            if value == 7 {
                let mut shift = 0;
                loop {
                    let c = self.buf[i];
                    i += 1;
                    value += u32::from(c & 0x7f) << shift;
                    shift += 7;
                    if c & 0x80 == 0 {
                        break;
                    }
                }
            }
            encoder.encode_correction(CORRECTIONS[usize::from(b >> 3)], value);
        }
    }
}

fn block_plain_len(block: &DeflateTokenBlock) -> u32 {
    match &block.block_type {
        DeflateTokenBlockType::Stored { uncompressed } => uncompressed.len() as u32,
        DeflateTokenBlockType::Huffman { tokens, .. } => tokens
            .iter()
            .map(|t| match t {
                DeflateToken::Literal(_) => 1,
                DeflateToken::Reference(r) => r.len(),
            })
            .sum(),
    }
}

/// Predicts blocks[first..end] with a predictor of its own, whose hash chain is first filled
/// from the tokens that end within WARM_UP_BYTES before the segment.
fn predict_segment(
    blocks: &[DeflateTokenBlock],
    block_start: &[u32],
    first: usize,
    end: usize,
    params: &TokenPredictorParameters,
    plain_text: &PlainText,
) -> Result<(RecordingEncoder, TokenPredictor)> {
    let mut predictor = TokenPredictor::new(params);
    let mut input = PreflateInput::new(plain_text);
    let base = input.pos();

    if first > 0 {
        let warm_from = block_start[first].saturating_sub(WARM_UP_BYTES);
        let mut b = first;
        while b > 0 && block_start[b] > warm_from {
            b -= 1;
        }
        input.advance(block_start[b]);
        warm_up(
            &mut predictor,
            &blocks[b..first],
            base + u64::from(warm_from),
            &mut input,
        );
    }

    let mut recorder = RecordingEncoder::default();
    predict_block_range(
        blocks,
        first,
        end,
        &mut predictor,
        &mut recorder,
        &mut input,
    )?;
    Ok((recorder, predictor))
}

/// Same corrections as predict_blocks, but segments after the first are predicted on other
/// threads by predictors of their own. Leaves `predictor` as predict_blocks would, for any
/// following chunk.
fn predict_blocks_parallel(
    blocks: &[DeflateTokenBlock],
    predictor: &mut TokenPredictor,
    encoder: &mut impl PredictionEncoder,
    plain_text: &PlainText,
    parallel: bool,
) -> Result<()> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    if !parallel || plain_text.len() < PARALLEL_MIN_PLAIN_TEXT {
        let mut input = PreflateInput::new(plain_text);
        return predict_blocks(blocks, predictor, encoder, &mut input);
    }
    let segment_len = plain_text.len() / (threads * SEGMENTS_PER_THREAD);
    predict_blocks_segmented(blocks, predictor, encoder, plain_text, threads, segment_len)
}

/// predict_blocks_parallel with explicit threads and segment length, cut at the first
/// block boundary at or past segment_len bytes of plain text.
fn predict_blocks_segmented(
    blocks: &[DeflateTokenBlock],
    predictor: &mut TokenPredictor,
    encoder: &mut impl PredictionEncoder,
    plain_text: &PlainText,
    threads: usize,
    segment_len: usize,
) -> Result<()> {
    if blocks.len() > MAX_BLOCKS_PER_CHUNK {
        return Err(PreflateError::new(
            ExitCode::InvalidPredictionData,
            "Block count exceeds per-chunk limit",
        ));
    }

    let mut block_start = Vec::with_capacity(blocks.len() + 1);
    let mut pos = 0u32;
    block_start.push(0);
    for b in blocks {
        pos += block_plain_len(b);
        block_start.push(pos);
    }

    // Later segments warm up from this chunk's tokens only, so in a continuation chunk the
    // first segment, predicted by `predictor` itself, must span the warm-up.
    let continuation = PreflateInput::new(plain_text).bytes_before() > 0;
    let target = segment_len.max(1).min(u32::MAX as usize) as u32;
    let mut segments = Vec::new();
    let mut first = 0;
    for i in 0..blocks.len() {
        let len = block_start[i + 1] - block_start[first];
        let min_len = if segments.is_empty() && continuation {
            target.max(WARM_UP_BYTES)
        } else {
            target
        };
        if len >= min_len || i == blocks.len() - 1 {
            segments.push((first, i + 1));
            first = i + 1;
        }
    }

    if threads <= 1 || segments.len() < 2 {
        let mut input = PreflateInput::new(plain_text);
        return predict_blocks(blocks, predictor, encoder, &mut input);
    }

    let params = *predictor.params();
    let next = std::sync::atomic::AtomicUsize::new(1);
    #[allow(clippy::type_complexity)]
    let results: Vec<
        std::sync::Mutex<Option<Result<(RecordingEncoder, bool, Option<TokenPredictor>)>>>,
    > = segments
        .iter()
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let work = || {
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= segments.len() {
                break;
            }
            let (first, end) = segments[k];
            let r = predict_segment(blocks, &block_start, first, end, &params, plain_text)
                .map(|(rec, p)| (rec, p.escaped(), (end == blocks.len()).then_some(p)));
            *results[k].lock().unwrap() = Some(r);
        }
    };

    let first_result = std::thread::scope(|s| {
        let handles: Vec<_> = (1..threads.min(segments.len()))
            .map(|_| s.spawn(work))
            .collect();
        let mut input = PreflateInput::new(plain_text);
        let r = predict_block_range(blocks, 0, segments[0].1, predictor, encoder, &mut input);
        if r.is_ok() {
            work();
        } else {
            next.store(segments.len(), std::sync::atomic::Ordering::Relaxed);
        }
        for h in handles {
            if let Err(p) = h.join() {
                std::panic::resume_unwind(p);
            }
        }
        r
    });
    first_result?;

    let mut last_predictor = None;
    let mut escaped = predictor.escaped();
    for r in results.into_iter().skip(1) {
        let (recorder, segment_escaped, segment_predictor) = r.into_inner().unwrap().unwrap()?;
        recorder.replay(encoder);
        escaped |= segment_escaped;
        last_predictor = segment_predictor;
    }
    *predictor = last_predictor.unwrap();
    predictor.add_escaped(escaped);
    Ok(())
}

#[cfg(test)]
fn decode_mispredictions(
    params: &TokenPredictorParameters,
    input: &mut PreflateInput,
    decoder: &mut impl crate::statistical_codec::PredictionDecoder,
) -> Result<(Vec<u8>, Vec<DeflateTokenBlock>)> {
    let mut deflate_writer: DeflateWriter = DeflateWriter::new();
    let mut predictor = TokenPredictor::new(&params);

    let output_blocks = recreate_blocks(&mut predictor, decoder, &mut deflate_writer, input)?;

    deflate_writer.flush();

    Ok((deflate_writer.detach_output(), output_blocks))
}

/// Speculation workers for one chunk recreated alone.
fn oracle_workers(parallel: bool) -> usize {
    if parallel {
        std::thread::available_parallelism().map_or(1, |n| n.get()) - 1
    } else {
        0
    }
}

/// recreate_blocks, with predictions speculated on worker threads where that is sound
/// (see oracle.rs) and blocks encoded on another thread while the next are decoded.
fn recreate_blocks_parallel<D: PredictionDecoder>(
    predictor: &mut TokenPredictor,
    decoder: &mut D,
    deflate_writer: &mut DeflateWriter,
    input: &mut PreflateInput,
    plain_text: &PlainText,
    oracle_workers: usize,
) -> Result<Vec<DeflateTokenBlock>> {
    let params = *predictor.params();
    std::thread::scope(|s| {
        let (oracle, _stop) = crate::oracle::start(s, &params, plain_text, oracle_workers).unzip();
        // where speculation is sound, so are links, and they take hashing off this thread
        let links = oracle.as_ref().and_then(|_| {
            let links = Links::new(PreflateInput::new_at_prefix(plain_text).pos());
            let (holder, filler) = new_link_chain_holder(&params, &links)?;
            s.spawn(move || filler(plain_text.prefix_and_text()));
            let publisher = Some(Publisher::new(&links));
            Some((predictor.replace_chain(holder, publisher), StopLinks(links)))
        });
        predictor.set_oracle(oracle);
        let blocks = if oracle_workers > 0 {
            recreate_blocks_pipelined(s, predictor, decoder, deflate_writer, input)
        } else {
            recreate_blocks(predictor, decoder, deflate_writer, input)
        };
        predictor.set_oracle(None);
        if let Some((chain, _)) = links {
            // stale: a following chunk warms up a chain of its own
            predictor.replace_chain(chain, None);
        }
        blocks
    })
}

/// Stops filling links when dropped, so that the filler's scope can end if decoding fails.
struct StopLinks(Arc<Links>);

impl Drop for StopLinks {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// recreate_blocks with each block encoded on a thread in `scope` while the next is decoded.
fn recreate_blocks_pipelined<'scope, D: PredictionDecoder>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    predictor: &mut TokenPredictor,
    decoder: &mut D,
    deflate_writer: &'scope mut DeflateWriter,
    input: &mut PreflateInput,
) -> Result<Vec<DeflateTokenBlock>> {
    let (tx, rx) = mpsc::channel::<DeflateTokenBlock>();
    let failed = Arc::new(AtomicBool::new(false));
    let encoder_failed = failed.clone();
    let encoder = scope.spawn(move || {
        let mut blocks = Vec::new();
        for block in rx {
            if let Err(e) = deflate_writer.encode_block(&block) {
                encoder_failed.store(true, Ordering::Relaxed);
                return Err(e);
            }
            blocks.push(block);
        }
        Ok(blocks)
    });
    let decoded = recreate_blocks_with(predictor, decoder, input, |block| {
        if failed.load(Ordering::Relaxed) {
            return Err(PreflateError::new(
                ExitCode::InvalidPredictionData,
                "block encoding failed",
            ));
        }
        let _ = tx.send(block);
        Ok(())
    });
    drop(tx);
    let encoded = encoder
        .join()
        .unwrap_or_else(|p| std::panic::resume_unwind(p));
    // a block fails to encode only after it decoded, so before any later decoding error
    let blocks = encoded?;
    decoded?;
    Ok(blocks)
}

pub(crate) fn recreate_blocks<D: PredictionDecoder>(
    token_predictor: &mut TokenPredictor,
    decoder: &mut D,
    deflate_writer: &mut DeflateWriter,
    input: &mut PreflateInput,
) -> Result<Vec<DeflateTokenBlock>> {
    let mut output_blocks = Vec::new();
    recreate_blocks_with(token_predictor, decoder, input, |block| {
        deflate_writer.encode_block(&block)?;
        output_blocks.push(block);
        Ok(())
    })?;
    Ok(output_blocks)
}

/// Decodes the chunk's blocks, passing each to `emit`.
fn recreate_blocks_with<D: PredictionDecoder>(
    token_predictor: &mut TokenPredictor,
    decoder: &mut D,
    input: &mut PreflateInput,
    mut emit: impl FnMut(DeflateTokenBlock) -> Result<()>,
) -> Result<()> {
    let mut count = 0;
    loop {
        if count == MAX_BLOCKS_PER_CHUNK {
            return Err(PreflateError::new(
                ExitCode::InvalidPredictionData,
                "Block count exceeds per-chunk limit",
            ));
        }
        let block = token_predictor.recreate_block(decoder, input)?;
        emit(block)?;
        count += 1;

        // end of stream normally is the last block
        let last =
            decoder.decode_correction_bool(CodecCorrection::EndOfChunk, input.remaining() == 0)?;

        if last {
            if input.remaining() != 0 {
                return Err(PreflateError::new(
                    ExitCode::InvalidPredictionData,
                    "Chunk leaves plaintext unconsumed",
                ));
            }
            token_predictor.flush_stored(input);
            break;
        }
    }
    Ok(())
}

/// decompresses a deflate stream and returns the plaintext and cabac_encoded data that can be used to reconstruct it
/// This version uses DebugWriter and DebugReader, which are slower but can be used to debug the cabac encoding errors.
#[cfg(test)]
fn decompress_deflate_stream_assert(
    compressed_data: &[u8],
    verify: bool,
) -> Result<(PreflateStreamChunkResult, PlainText)> {
    use crate::cabac::debug::{DebugReader, DebugWriter};
    use crate::deflate::deflate_reader::parse_deflate_whole;

    use crate::preflate_error::AddContext;

    let mut cabac_encoded = Vec::new();

    let mut cabac_encoder =
        PredictionEncoderCabac::new(DebugWriter::new(&mut cabac_encoded).unwrap());

    let (contents, plain_text) = parse_deflate_whole(compressed_data)?;

    let params = estimate_preflate_parameters(&contents, &plain_text).context()?;

    encode_mispredictions(&contents, &plain_text, &params, &mut cabac_encoder)?;
    assert_eq!(contents.compressed_size, compressed_data.len());
    cabac_encoder.finish();

    let reconstruction_data = ReconstructionData {
        parameters: params,
        corrections: cabac_encoded,
    }
    .write();

    if verify {
        let r = ReconstructionData::read(&reconstruction_data)?;

        let mut cabac_decoder =
            PredictionDecoderCabac::new(DebugReader::new(Cursor::new(&r.corrections)).unwrap())?;

        let params = r.parameters;
        let mut input = PreflateInput::new(&plain_text);
        let (recompressed, _recreated_blocks) =
            decode_mispredictions(&params, &mut input, &mut cabac_decoder)?;

        if recompressed[..] != compressed_data[..] {
            return Err(PreflateError::new(
                ExitCode::RoundtripMismatch,
                "recompressed data does not match original",
            ));
        }
    }

    Ok((
        PreflateStreamChunkResult {
            corrections: reconstruction_data,
            compressed_size: contents.compressed_size,
            parameters: Some(params),
            blocks: contents.blocks,
        },
        plain_text,
    ))
}

#[test]
fn verify_roundtrip_assert() {
    crate::init_logging();

    use crate::utils::read_file;

    let v = read_file("compressed_zlib_level1.deflate");

    let (r, plain_text) = decompress_deflate_stream_assert(&v, true).unwrap();
    let recompressed = recompress_deflate_stream_assert(&plain_text, &r.corrections).unwrap();
    assert!(v == recompressed);
}

#[test]
fn verify_roundtrip_zlib() {
    crate::init_logging();

    for i in 0..9 {
        verify_file(&format!("compressed_zlib_level{}.deflate", i));
    }
}

#[test]
fn verify_roundtrip_flate2() {
    crate::init_logging();

    for i in 0..9 {
        verify_file(&format!("compressed_flate2_level{}.deflate", i));
    }
}

#[test]
fn verify_roundtrip_libdeflate() {
    crate::init_logging();

    for i in 0..9 {
        verify_file(&format!("compressed_libdeflate_level{}.deflate", i));
    }
}

#[test]
fn reconstruction_data_version() {
    use crate::utils::read_file;

    let v = read_file("compressed_zlib_level1.deflate");
    let (r, plain_text) = preflate_whole_deflate_stream(&v, &PreflateConfig::default()).unwrap();
    assert_eq!(r.corrections[0], RECONSTRUCTION_DATA_VERSION);

    // later chunks may need escapes, and their version is fixed by the first
    let mut chunked = PreflateStreamProcessor::new(&PreflateConfig {
        plain_text_limit: 64 << 10,
        ..PreflateConfig::default()
    });
    let first = chunked.decompress(&v).unwrap();
    assert!(!chunked.is_done());
    assert_eq!(first.corrections[0], RECONSTRUCTION_DATA_VERSION_ESCAPES);

    let parsed = ReconstructionData::read(&r.corrections).unwrap();

    // blobs written before the version byte existed are plain bitcode
    let unversioned = bitcode::encode(&parsed);
    let mut wrong_version = r.corrections.clone();
    wrong_version[0] = RECONSTRUCTION_DATA_VERSION_ESCAPES + 1;

    for bad in [&unversioned[..], &wrong_version[..], &[]] {
        let e = recreate_whole_deflate_stream(plain_text.text(), bad).unwrap_err();
        assert_eq!(e.exit_code(), ExitCode::InvalidCompressedWrapper);
    }
}

/// Adobe PDF Library 25/26 emits libdeflate-style streams whose final token is a
/// length 3 match covering the last 3 bytes of the plaintext. Stock libdeflate never
/// matches in the last 4 bytes, but the libdeflate model's length 3 hash table can
/// still find this match (see `HashChain::min_lookup_bytes`).
#[test]
fn verify_roundtrip_adobe_tail3() {
    crate::init_logging();

    use crate::utils::read_file;
    let v = read_file("compressed_adobe_tail3.deflate");

    let (r, plain_text) = preflate_whole_deflate_stream(&v, &PreflateConfig::default()).unwrap();
    let recompressed = recreate_whole_deflate_stream(plain_text.text(), &r.corrections).unwrap();

    assert_eq!(r.compressed_size, v.len());
    assert!(v == recompressed);
}

/// Go's level 9 encoder gives a block whose distance tree is a lone 1-bit code, which
/// RFC 1951 allows and zlib accepts.
#[test]
fn verify_roundtrip_single_distance_code() {
    #[rustfmt::skip]
    let v: &[u8] = &[
        0x2c, 0xc8, 0x31, 0xae, 0xc3, 0x20, 0x0c, 0x00, 0xd0, 0xab, 0x20, 0xef, 0x1f, 0xff, 0x6e, 0x55,
        0x14, 0x92, 0xb9, 0xc7, 0x40, 0xe0, 0x36, 0xa8, 0x60, 0x23, 0xdb, 0xad, 0x72, 0xfc, 0x2e, 0x59,
        0xdf, 0xba, 0x9f, 0xa3, 0x87, 0x2f, 0xa9, 0x35, 0xe1, 0x04, 0xb7, 0xf8, 0x0f, 0x81, 0xb8, 0x48,
        0x6d, 0xfc, 0x4a, 0xf0, 0xf1, 0xe7, 0xdf, 0x1d, 0xf6, 0x6d, 0xed, 0x8d, 0x29, 0xeb, 0x83, 0x9d,
        0x74, 0x4a, 0xcf, 0x2e, 0x1a, 0xce, 0xd1, 0xd9, 0x96, 0xcc, 0x55, 0xa5, 0xd5, 0x04, 0x87, 0xfb,
        0x5c, 0x10, 0xad, 0x1c, 0x34, 0xb2, 0xc5, 0xcb, 0x63, 0x91, 0x81, 0x79, 0xbe, 0x51, 0xc9, 0xf0,
        0x32, 0xc0, 0xed, 0x37, 0x00,
    ];

    let (r, plain_text) = preflate_whole_deflate_stream(v, &PreflateConfig::default()).unwrap();
    let recompressed = recreate_whole_deflate_stream(plain_text.text(), &r.corrections).unwrap();
    assert!(v == recompressed);
}

/// Parameters estimated from the first chunk may not fit later ones. Even parameters that keep
/// real matches out of the hash chain must roundtrip.
#[test]
fn verify_mismatched_parameters_roundtrip() {
    use crate::deflate::deflate_reader::parse_deflate_whole;
    use crate::estimator::add_policy_estimator::DictionaryAddPolicy;

    let changes: [fn(&mut TokenPredictorParameters); 5] = [
        |p| p.window_bits = 9,
        |p| p.add_policy = DictionaryAddPolicy::AddFirst(4),
        |p| p.add_policy = DictionaryAddPolicy::AddFirstAndLast(4),
        |p| p.add_policy = DictionaryAddPolicy::AddFirstExcept4kBoundary,
        |p| p.add_policy = DictionaryAddPolicy::AddFirstWith32KBoundary,
    ];

    for file in [
        "compressed_zlib_level9.deflate",
        "compressed_libdeflate_level6.deflate",
    ] {
        let v = crate::utils::read_file(file);
        let (contents, plain_text) = parse_deflate_whole(&v).unwrap();
        let estimated = estimate_preflate_parameters(&contents, &plain_text).unwrap();

        for (i, change) in changes.iter().enumerate() {
            let mut params = estimated;
            change(&mut params);

            let mut corrections = Vec::new();
            let mut encoder =
                PredictionEncoderCabac::new(VP8Writer::new(&mut corrections).unwrap());
            encode_mispredictions(&contents, &plain_text, &params, &mut encoder)
                .unwrap_or_else(|e| panic!("{file} change {i}: {e:?}"));
            encoder.finish();
            drop(encoder);

            let mut decoder =
                PredictionDecoderCabac::new(VP8Reader::new(Cursor::new(&corrections)).unwrap())
                    .unwrap();
            let mut input = PreflateInput::new(&plain_text);
            let (recompressed, _) = decode_mispredictions(&params, &mut input, &mut decoder)
                .unwrap_or_else(|e| panic!("{file} change {i}: {e:?}"));
            assert!(recompressed == v, "{file} change {i}");
        }
    }
}

#[cfg(test)]
fn verify_file(filename: &str) {
    use crate::utils::read_file;
    let v = read_file(filename);

    let (r, plain_text) = preflate_whole_deflate_stream(&v, &PreflateConfig::default()).unwrap();
    let recompressed = recreate_whole_deflate_stream(plain_text.text(), &r.corrections).unwrap();
    assert!(v == recompressed);
}

/// recompresses a deflate stream using the cabac_encoded data that was returned from decompress_deflate_stream
/// This version uses DebugWriter and DebugReader, which are slower and don't compress but can be used to debug the cabac encoding errors.
#[cfg(test)]
fn recompress_deflate_stream_assert(
    plain_text: &PlainText,
    prediction_corrections: &[u8],
) -> Result<Vec<u8>> {
    use crate::cabac::debug::DebugReader;

    let r = ReconstructionData::read(prediction_corrections)?;

    let mut cabac_decoder =
        PredictionDecoderCabac::new(DebugReader::new(Cursor::new(&r.corrections)).unwrap())?;

    let mut input = PreflateInput::new(plain_text);
    let (recompressed, _recreated_blocks) =
        decode_mispredictions(&r.parameters, &mut input, &mut cabac_decoder)?;
    Ok(recompressed)
}

#[cfg(test)]
fn analyze_compressed_data_fast(
    compressed_data: &[u8],
    header_crc32: Option<u32>,
    uncompressed_size: &mut u64,
) {
    use crate::{
        cabac_codec::{PredictionDecoderCabac, PredictionEncoderCabac},
        deflate::deflate_reader::parse_deflate_whole,
    };
    use std::io::Cursor;

    use crate::cabac::vp8::{VP8Reader, VP8Writer};

    let mut buffer = Vec::new();

    let mut cabac_encoder = PredictionEncoderCabac::new(VP8Writer::new(&mut buffer).unwrap());

    let (contents, plain_text) = parse_deflate_whole(compressed_data).unwrap();

    let params = estimate_preflate_parameters(&contents, &plain_text).unwrap();

    println!("params: {:?}", params);

    encode_mispredictions(&contents, &plain_text, &params, &mut cabac_encoder).unwrap();

    if let Some(crc) = header_crc32 {
        let result_crc = crc32fast::hash(&plain_text.text());
        assert_eq!(result_crc, crc);
    }

    assert_eq!(contents.compressed_size, compressed_data.len());

    cabac_encoder.finish();

    cabac_encoder.print();

    println!("buffer size: {}", buffer.len());

    let mut cabac_decoder =
        PredictionDecoderCabac::new(VP8Reader::new(Cursor::new(&buffer)).unwrap()).unwrap();

    let mut input = PreflateInput::new(&plain_text);

    let (recompressed, _recreated_blocks) =
        decode_mispredictions(&params, &mut input, &mut cabac_decoder).unwrap();

    assert!(recompressed[..] == compressed_data[..]);

    *uncompressed_size = plain_text.text().len() as u64;
}

#[cfg(test)]
fn analyze_compressed_data_verify(
    compressed_data: &[u8],
    header_crc32: Option<u32>,
    _deflate_info_dump_level: i32,
    uncompressed_size: &mut u64,
) {
    use crate::cabac::debug::{DebugReader, DebugWriter};
    use crate::{
        cabac_codec::{PredictionDecoderCabac, PredictionEncoderCabac},
        deflate::{deflate_reader::parse_deflate_whole, deflate_token::DeflateTokenBlockType},
        statistical_codec::{VerifyPredictionDecoder, VerifyPredictionEncoder},
        utils::assert_eq_array,
    };
    use std::io::Cursor;

    let mut buffer = Vec::new();

    let cabac_encoder = PredictionEncoderCabac::new(DebugWriter::new(&mut buffer).unwrap());
    let debug_encoder = VerifyPredictionEncoder::new();

    let mut combined_encoder = (debug_encoder, cabac_encoder);

    let (contents, plain_text) = parse_deflate_whole(compressed_data).unwrap();

    let params = estimate_preflate_parameters(&contents, &plain_text).unwrap();

    println!("params: {:?}", params);

    encode_mispredictions(&contents, &plain_text, &params, &mut combined_encoder).unwrap();

    assert_eq!(contents.compressed_size, compressed_data.len());

    combined_encoder.finish();

    combined_encoder.0.print();

    let actions = combined_encoder.0.actions();

    println!("buffer size: {}", buffer.len());

    let debug_decoder = VerifyPredictionDecoder::new(actions);
    let cabac_decoder =
        PredictionDecoderCabac::new(DebugReader::new(Cursor::new(&buffer)).unwrap()).unwrap();

    let mut combined_decoder = (debug_decoder, cabac_decoder);
    let mut input = PreflateInput::new(&plain_text);

    let (recompressed, recreated_blocks) =
        decode_mispredictions(&params, &mut input, &mut combined_decoder).unwrap();

    assert_eq!(contents.blocks.len(), recreated_blocks.len());
    contents
        .blocks
        .iter()
        .zip(recreated_blocks)
        .enumerate()
        .for_each(|(index, (a, b))| match (&a.block_type, &b.block_type) {
            (
                DeflateTokenBlockType::Stored { uncompressed: a },
                DeflateTokenBlockType::Stored { uncompressed: c },
            ) => {
                assert_eq!(a, c, "uncompressed data differs {index}");
            }
            (
                DeflateTokenBlockType::Huffman {
                    tokens: t1,
                    huffman_type: h1,
                },
                DeflateTokenBlockType::Huffman {
                    tokens: t2,
                    huffman_type: h2,
                },
            ) => {
                assert_eq_array(t1, t2);
                assert_eq!(h1, h2, "huffman type differs {index}");
            }
            _ => panic!("block type differs {index}"),
        });

    assert_eq!(
        recompressed.len(),
        compressed_data.len(),
        "re-compressed version should be same (length)"
    );
    assert!(
        &recompressed[..] == compressed_data,
        "re-compressed version should be same (content)"
    );

    let result_crc = crc32fast::hash(&plain_text.text());

    if let Some(crc) = header_crc32 {
        assert_eq!(crc, result_crc, "crc mismatch");
    }

    *uncompressed_size = plain_text.text().len() as u64;
}

#[cfg(test)]
fn do_analyze(crc: Option<u32>, compressed_data: &[u8]) {
    let mut uncompressed_size = 0;

    analyze_compressed_data_verify(compressed_data, crc, 1, &mut uncompressed_size);
    analyze_compressed_data_fast(compressed_data, crc, &mut uncompressed_size);
}

/// verify that levels 1-6 of zlib are compressed without any correction data
///
/// Future work: figure out why level 7 and above are not perfect
#[test]
fn verify_zlib_perfect_compression() {
    crate::init_logging();

    use crate::deflate::deflate_reader::parse_deflate_whole;
    use crate::utils::read_file;

    for i in 1..6 {
        println!("iteration {}", i);
        let compressed_data: &[u8] =
            &read_file(format!("compressed_zlib_level{i}.deflate").as_str());

        let compressed_data = compressed_data;

        let (contents, plain_text) = parse_deflate_whole(compressed_data).unwrap();

        let params = estimate_preflate_parameters(&contents, &plain_text).unwrap();

        println!("params: {:?}", params);

        // this "encoder" just asserts if anything gets passed to it
        let mut verify_encoder = crate::statistical_codec::AssertDefaultOnlyEncoder {};
        encode_mispredictions(&contents, &plain_text, &params, &mut verify_encoder).unwrap();

        println!("params buffer length {}", bitcode::encode(&params).len());
    }
}

#[test]
fn verify_longmatch() {
    crate::init_logging();

    use crate::utils::read_file;
    do_analyze(
        None,
        &read_file("compressed_flate2_level1_longmatch.deflate"),
    );
}

#[test]
fn verify_zlibng() {
    crate::init_logging();

    use crate::utils::read_file;

    do_analyze(None, &read_file("compressed_zlibng_level1.deflate"));
}

#[test]
fn verify_miniz() {
    crate::init_logging();

    use crate::utils::read_file;

    do_analyze(None, &read_file("compressed_minizoxide_level1.deflate"));
}

/// this is the deflate stream extracted out of the png file (minus the idat wrapper)
#[test]
fn verify_png_deflate() {
    crate::init_logging();

    use crate::utils::read_file;
    do_analyze(None, &read_file("treegdi.extract.deflate"));
}

#[cfg(test)]
pub fn analyze_compressed_data_verify_incremental(compressed_data: &[u8], config: &PreflateConfig) {
    use crate::{deflate::deflate_reader::parse_deflate_whole, utils::assert_eq_array};

    let (original_con, _) = parse_deflate_whole(compressed_data).unwrap();

    let mut start_offset = 0;
    let mut end_offset = compressed_data.len().min(100001);

    let mut stream = PreflateStreamProcessor::new(&config);

    let mut plain_text_offset = 0;

    let mut expanded_contents = Vec::new();
    while !stream.is_done() {
        let result = stream.decompress(&compressed_data[start_offset..end_offset]);
        match result {
            Ok(r) => {
                println!(
                    "chunk cmp_start={} cmp_size={} blocks={} pt_off={}({})",
                    start_offset,
                    r.compressed_size,
                    r.blocks.len(),
                    plain_text_offset,
                    stream.plain_text().len()
                );
                start_offset += r.compressed_size;
                end_offset = (start_offset + 10001).min(compressed_data.len());

                plain_text_offset += stream.plain_text().len();
                expanded_contents.push((r.corrections, stream.plain_text().text().to_vec()));

                stream.shrink_to_dictionary();
            }
            Err(e) => {
                if e.exit_code() == ExitCode::PredictionFailure {
                    println!(
                        "Prediction failure for {:?} not great, but some corner cases where the initial estimator isn't totaly right",
                        e
                    );
                    return;
                }
                assert_eq!(
                    e.exit_code(),
                    ExitCode::ShortRead,
                    "unexpected error {:?}",
                    e
                );
                end_offset = (end_offset + 10001).min(compressed_data.len());
            }
        }
    }

    // now reconstruct the data and make sure it is identical
    let mut recompressed = Vec::new();
    let mut reconstructed_blocks = Vec::new();

    let mut reconstruct = RecreateStreamProcessor::new();
    for i in 0..expanded_contents.len() {
        let (mut r, mut b) = reconstruct
            .recompress(
                &mut Cursor::new(&expanded_contents[i].1),
                &expanded_contents[i].0,
            )
            .unwrap();

        println!(
            "reconstruct block offset={} blocks={} pt={}",
            i,
            b.len(),
            expanded_contents[i].1.len()
        );

        recompressed.append(&mut r);
        reconstructed_blocks.append(&mut b);
    }

    //assert_eq!(original_con.blocks.len(), reconstructed_blocks.len());
    for i in 0..original_con.blocks.len() {
        println!("block {}", i);
        crate::utils::assert_block_eq(&original_con.blocks[i], &reconstructed_blocks[i]);
    }

    assert_eq_array(compressed_data, &recompressed);
}

/// Every chunk of a stream analyzed in chunks gets the same corrections when analysis
/// resumes at an earlier chunk at least WARM_UP_BYTES back, warmed with the blocks between,
/// as from the start: what lets a stream's chunks be analyzed apart, given where each begins
/// and what precedes it.
#[test]
fn verify_resume_matches_sequential() {
    use crate::utils::read_file;

    struct Chunk {
        byte: usize,
        skip: u32,
        plain: u64,
        corrections: Vec<u8>,
    }
    let names = (0..=9)
        .map(|l| format!("compressed_zlib_level{l}.deflate"))
        .chain((0..=9).map(|l| format!("compressed_libdeflate_level{l}.deflate")))
        .chain((0..=9).map(|l| format!("compressed_flate2_level{l}.deflate")))
        .chain((1..=4).map(|l| format!("compressed_zlibng_level{l}.deflate")))
        .chain(["compressed_minizoxide_level1.deflate".to_string()]);
    let mut resumed = 0;
    for (name, background) in names.flat_map(|n| [(n.clone(), false), (n, true)]) {
        let v = read_file(&name);
        // verified on both sides: a resumed processor's validator recompresses each chunk
        // from a recreator warmed alike, and gives the stream's bytes (asserted in test
        // builds when inline, a failure by finish_verification in the background)
        let config = PreflateConfig {
            plain_text_limit: 64 << 10,
            verify_compression: true,
            verify_in_background: background,
            ..PreflateConfig::default()
        };
        let mut seq = PreflateStreamProcessor::new(&config);
        let mut chunks = Vec::new();
        let mut plain = Vec::new();
        let (mut byte, mut skip) = (0, 0);
        let mut chunkable = true;
        loop {
            let start = plain.len() as u64;
            let r = match seq.decompress(&v[byte..]) {
                Ok(r) => r,
                // a block of more plain text than a chunk: not analyzed in chunks at all
                Err(e) if e.exit_code() == ExitCode::PlainTextLimit => {
                    chunkable = false;
                    break;
                }
                Err(e) => panic!("{name}: {e:?}"),
            };
            plain.extend_from_slice(seq.plain_text().text());
            chunks.push(Chunk {
                byte,
                skip,
                plain: start,
                corrections: r.corrections,
            });
            byte += r.compressed_size;
            skip = seq.next_skip_bits();
            if seq.is_done() {
                break;
            }
            seq.shrink_to_dictionary();
        }
        if !chunkable {
            continue;
        }
        let params = seq.parameters().unwrap();
        for k in 2..chunks.len() {
            // the lead-in: from the last chunk start at least WARM_UP_BYTES before, to this one
            let j = (0..k)
                .rev()
                .find(|&j| chunks[k].plain - chunks[j].plain >= u64::from(WARM_UP_BYTES))
                .unwrap_or(0);
            let lead = &chunks[j];
            let dict = &plain[lead.plain.saturating_sub(32768) as usize..lead.plain as usize];
            let mut r =
                PreflateStreamProcessor::resume(&config, params, dict, lead.plain, lead.skip);
            let end = chunks[k].byte + usize::from(chunks[k].skip > 0);
            let n = r.warm(&v[lead.byte..end]).unwrap();
            assert_eq!(
                (lead.byte + n, r.next_skip_bits()),
                (chunks[k].byte, chunks[k].skip),
                "{name}: warm-up ends where chunk {k} begins"
            );
            let got = r.decompress(&v[chunks[k].byte..]).unwrap();
            r.finish_verification().unwrap();
            assert!(
                got.corrections == chunks[k].corrections,
                "{name}: chunk {k} of {}",
                chunks.len()
            );
            resumed += 1;
        }
    }
    assert!(resumed >= 180, "only {resumed} chunks resumed");
    eprintln!("{resumed} chunks resumed");
}

/// A chunk that fails its check in the background fails the call for the next chunk, or the
/// one that finishes the stream, or finish_verification; dropping an analyzer with a check
/// pending neither hangs nor leaks the thread.
#[test]
fn verify_in_background_reports_mismatch() {
    let v = crate::utils::read_file("compressed_zlib_level6.deflate");
    let config = PreflateConfig {
        plain_text_limit: 64 << 10,
        verify_compression: true,
        verify_in_background: true,
        ..PreflateConfig::default()
    };
    let analyze = |corrupt: Option<usize>, stop: Option<usize>| {
        let mut p = PreflateStreamProcessor::new(&config);
        let (mut at, mut k) = (0, 0);
        loop {
            p.corrupt_check = corrupt == Some(k);
            match p.decompress(&v[at..]) {
                Err(e) => return (k, Some(e)),
                Ok(r) => at += r.compressed_size,
            }
            // the call that finishes the stream has waited for every check itself
            if p.is_done() {
                return (k, None);
            }
            if stop == Some(k) {
                return (k, p.finish_verification().err());
            }
            p.shrink_to_dictionary();
            k += 1;
        }
    };
    let (last, e) = analyze(None, None);
    eprintln!("{} chunks", last + 1);
    assert!(e.is_none() && last >= 3, "{last} {e:?}");
    for bad in 0..=last {
        // the stream never finishes, nor does a group stopped at the bad chunk check out
        let (k, e) = analyze(Some(bad), None);
        assert!(
            e.is_some() && (bad..=bad + 1).contains(&k),
            "chunk {bad}: {k} {e:?}"
        );
        let (_, e) = analyze(Some(bad), Some(bad));
        assert!(e.is_some(), "chunk {bad} stopped there");
    }
    // dropped with checks queued
    for stop in 0..last {
        let mut p = PreflateStreamProcessor::new(&config);
        let mut at = 0;
        for _ in 0..=stop {
            at += p.decompress(&v[at..]).unwrap().compressed_size;
            p.shrink_to_dictionary();
        }
        drop(p);
    }
}

/// Recreation resumed at any chunk of a position-determined stream, given the stream's first
/// record, the 32 KiB before the chunk and the bits of the byte it starts in, gives exactly
/// the stream's bytes from that byte on: through the end, or up to the byte the next chunk
/// starts in, whose low bits a later range would take from the index. Other streams refuse.
#[test]
fn verify_resumed_recreation_matches_sequential() {
    use crate::ParallelRecreateStreamProcessor;
    use crate::utils::read_file;

    struct Chunk {
        byte: usize,
        skip: u32,
        plain: std::ops::Range<usize>,
        corrections: Vec<u8>,
    }
    let mut files: Vec<_> =
        std::fs::read_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../samples"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".deflate"))
            .collect();
    files.sort();
    let (mut resumed, mut unaligned, mut shared_end, mut refused) = (0, 0, 0, 0);
    for name in files {
        let v = read_file(&name);
        // the parameters come from the first chunk, so its size decides which streams are
        // position-determined
        for limit in [1usize << 20, 256 << 10, 64 << 10, 16 << 10] {
            let mut config = PreflateConfig {
                plain_text_limit: limit,
                verify_compression: false,
                ..PreflateConfig::default()
            };
            let mut seq = PreflateStreamProcessor::new(&config);
            let mut chunks = Vec::new();
            let mut plain = Vec::new();
            let (mut byte, mut skip) = (0, 0);
            let complete = loop {
                let Ok(r) = seq.decompress(&v[byte..]) else {
                    break false;
                };
                let start = plain.len();
                plain.extend_from_slice(seq.plain_text().text());
                chunks.push(Chunk {
                    byte,
                    skip,
                    plain: start..plain.len(),
                    corrections: r.corrections,
                });
                byte += r.compressed_size;
                skip = seq.next_skip_bits();
                if seq.is_done() {
                    break true;
                }
                seq.shrink_to_dictionary();
            };
            if !complete {
                continue;
            }
            let end = byte;
            // a block takes at least 10 bits, so no byte holds two chunk starts
            assert!(chunks.windows(2).all(|w| w[0].byte < w[1].byte), "{name}");
            let pd = crate::oracle::position_determined(&seq.parameters().unwrap());
            // one chunk size suffices for the single-threaded path
            for parallel in [true, false] {
                if !parallel && limit != 256 << 10 {
                    continue;
                }
                config.parallel = parallel;
                let n = chunks.len();
                for k in 0..n {
                    let c = &chunks[k];
                    let ps = c.plain.start;
                    let resume = |lead: usize| {
                        ParallelRecreateStreamProcessor::resume(
                            config,
                            2,
                            &chunks[0].corrections,
                            &plain[ps - lead..ps],
                            ps as u64,
                            v[c.byte],
                            c.skip,
                        )
                    };
                    if k > 0 && !pd {
                        let e = resume(ps.min(32768)).err().unwrap();
                        assert_eq!(e.exit_code(), ExitCode::NotResumable, "{name}");
                        refused += 1;
                        continue;
                    }
                    if k > 0 {
                        let e = resume(ps.min(32768) - 1).err().unwrap();
                        assert_eq!(e.exit_code(), ExitCode::InvalidParameter, "{name}");
                    }
                    let mut lasts = vec![k, (k + 1).min(n - 1), n - 1];
                    lasts.dedup();
                    for (i, &m) in lasts.iter().enumerate() {
                        // the whole text before, as a longer lead-in would give, once
                        let lead = if i == 0 { ps } else { ps.min(32768) };
                        let mut r = resume(lead).unwrap();
                        let mut out = Vec::new();
                        for c in &chunks[k..=m] {
                            out.extend(r.feed(&plain[c.plain.clone()], &c.corrections).unwrap());
                        }
                        out.extend(r.finish().unwrap());
                        let stop = chunks.get(m + 1).map_or(end, |c| c.byte);
                        assert!(
                            out[..] == v[c.byte..stop],
                            "{name} limit {limit} parallel {parallel}: chunks {k}..={m} of {n}"
                        );
                        if k > 0 {
                            resumed += 1;
                            unaligned += usize::from(c.skip != 0);
                        }
                        shared_end += usize::from(chunks.get(m + 1).is_some_and(|c| c.skip != 0));
                    }
                }
            }
        }
    }
    eprintln!(
        "{resumed} resumed, {unaligned} unaligned, {shared_end} ending on a shared byte, {refused} refused"
    );
    assert!(resumed >= 80 && unaligned >= 25 && shared_end >= 50 && refused >= 100);
}

#[test]
fn verify_plain_text_limit() {
    crate::init_logging();

    analyze_compressed_data_verify_incremental(
        &crate::utils::read_file("compressed_zlib_level3.deflate"),
        &PreflateConfig {
            plain_text_limit: 1 * 1024 * 1024,
            ..Default::default()
        },
    );
}

/// test partial reading reading
#[test]
fn verify_partial_blocks() {
    crate::init_logging();

    for i in 0..=9 {
        analyze_compressed_data_verify_incremental(
            &crate::utils::read_file(&format!("compressed_zlib_level{}.deflate", i)),
            &PreflateConfig::default(),
        );
    }
}

/// Replicates exactly what `scan_deflate::find_compressable_stream` does when it
/// encounters a gzip stream in a truncated 200 KiB content buffer:
///
/// 1. strip the 10-byte gzip header (and 8-byte footer) to obtain the raw DEFLATE body
/// 2. call `decompress` with only the first ~190 KB of that body (what fits in the
///    200 KiB content window after the header)
/// 3. assert the call returns `Ok` and `is_done() == false`  ← DeflateContinue requires this
/// 4. call `decompress` again with the remainder of the body, assert `is_done() == true`
/// 5. reconstruct the original DEFLATE bytes and assert roundtrip identity
#[test]
fn verify_decompress_partial_gzip_deflate_body_roundtrip() {
    crate::init_logging();

    // sample1.bin.gz: 263 972 bytes total; gzip header = 10 bytes, footer = 8 bytes
    // → raw DEFLATE body = 263 954 bytes
    let gzip = crate::utils::read_file("sample1.bin.gz");
    assert!(gzip.len() > 18, "gzip file too short");

    // Gzip header for this file has no extra flags, so it is exactly 10 bytes.
    let deflate_start: usize = 10;
    let deflate_end: usize = gzip.len() - 8;
    let deflate_body = &gzip[deflate_start..deflate_end];

    // Mimic what find_compressable_stream does: content buffer contains the first
    // 200 000 bytes of the gzip file, and the DEFLATE body starts at offset 10,
    // so the slice passed to decompress() is bytes [10..200000] = 199 990 bytes.
    let content_window: usize = 200_000 - deflate_start; // 199 990
    assert!(
        content_window < deflate_body.len(),
        "content window must truncate the DEFLATE body (window={content_window}, body={})",
        deflate_body.len()
    );

    let mut state = PreflateStreamProcessor::new(&PreflateConfig::default());

    // ── First call: truncated slice ──────────────────────────────────────────
    let r1 = state.decompress(&deflate_body[..content_window]);
    let r1 = match r1 {
        Ok(r) => r,
        Err(e) => panic!(
            "decompress on truncated DEFLATE body ({content_window} B of {} B) returned \
             Err({e:?}); expected Ok(partial) with is_done()=false",
            deflate_body.len()
        ),
    };
    assert!(
        !state.is_done(),
        "is_done() must be false after truncated first call; compressed_size={}",
        r1.compressed_size
    );
    assert!(
        r1.compressed_size > 0,
        "at least one block must have been consumed"
    );
    assert!(
        r1.compressed_size <= content_window,
        "compressed_size ({}) must not exceed the slice length ({content_window})",
        r1.compressed_size
    );
    println!(
        "first call: compressed_size={} / {content_window}  blocks={}",
        r1.compressed_size,
        r1.blocks.len()
    );

    let first_corrections = r1.corrections.clone();
    let first_plain_text = state.plain_text().text().to_vec();
    state.shrink_to_dictionary();

    // ── Second call: remainder ────────────────────────────────────────────────
    let offset = r1.compressed_size;
    let r2 = state.decompress(&deflate_body[offset..]);
    let r2 = match r2 {
        Ok(r) => r,
        Err(e) => panic!(
            "decompress on remainder ({} B) returned Err({e:?})",
            deflate_body.len() - offset
        ),
    };
    assert!(
        state.is_done(),
        "is_done() must be true after consuming the full body"
    );
    println!(
        "second call: compressed_size={}  blocks={}",
        r2.compressed_size,
        r2.blocks.len()
    );

    let second_corrections = r2.corrections.clone();
    let second_plain_text = state.plain_text().text().to_vec();

    // ── Roundtrip: reconstruct the original bytes ─────────────────────────────
    let mut reconstruct = RecreateStreamProcessor::new();
    let (mut recompressed, _) = reconstruct
        .recompress(
            &mut std::io::Cursor::new(&first_plain_text),
            &first_corrections,
        )
        .expect("recompress chunk 1 failed");

    let (mut rest, _) = reconstruct
        .recompress(
            &mut std::io::Cursor::new(&second_plain_text),
            &second_corrections,
        )
        .expect("recompress chunk 2 failed");

    recompressed.append(&mut rest);
    crate::utils::assert_eq_array(deflate_body, &recompressed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deflate::{
        deflate_reader::parse_deflate_whole,
        deflate_token::{BT_STATICHUFF, BT_STORED, DeflateHuffmanType, DeflateTokenBlockType},
    };
    use crate::hash_algorithm::HashAlgorithm;
    use std::io::BufReader;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn empty_stream_parameters() -> TokenPredictorParameters {
        let (contents, plain_text) = parse_deflate_whole(&[1, 0, 0, 255, 255]).unwrap();
        estimate_preflate_parameters(&contents, &plain_text).unwrap()
    }

    #[test]
    fn effort_budget_stops_plaintext_expansion_before_analysis() {
        let mut stored = vec![1, 64, 0, 191, 255];
        stored.extend_from_slice(&[b'a'; 64]);
        let mut budget = Some(512 + 63);
        let error = PreflateStreamProcessor::new(&PreflateConfig::default())
            .decompress_with_effort(&stored, &mut budget)
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), ExitCode::CompressionEffortLimit);
        let small_default = PreflateConfig {
            compression_effort_limit: Some(1),
            ..PreflateConfig::default()
        };
        let error = PreflateStreamProcessor::new(&small_default)
            .decompress(&stored)
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), ExitCode::CompressionEffortLimit);
        assert_eq!(
            PreflateStreamProcessor::new(&PreflateConfig::default())
                .decompress(&stored)
                .unwrap()
                .compressed_size,
            stored.len()
        );

        let deflate = crate::utils::read_file("compressed_zlib_level1.deflate");
        let mut budget = Some(512 + 64);
        let error = PreflateStreamProcessor::new(&PreflateConfig::default())
            .decompress_with_effort(&deflate, &mut budget)
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), ExitCode::CompressionEffortLimit);

        let mut parser = DeflateParser::new(128 * 1024 * 1024);
        let mut remaining = Some(u64::MAX);
        parser.parse_with_effort(&deflate, &mut remaining).unwrap();
        let mut budget = Some(u64::MAX - remaining.unwrap());
        let error = PreflateStreamProcessor::new(&PreflateConfig::default())
            .decompress_with_effort(&deflate, &mut budget)
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), ExitCode::CompressionEffortLimit);
    }

    #[test]
    fn stored_blocks_obey_plaintext_limit_and_continue() {
        let compressed = [0, 2, 0, 253, 255, b'a', b'b', 1, 1, 0, 254, 255, b'c'];
        let config = PreflateConfig {
            plain_text_limit: 2,
            ..PreflateConfig::default()
        };
        let mut processor = PreflateStreamProcessor::new(&config);
        let first = processor.decompress(&compressed).unwrap();
        assert_eq!(processor.plain_text().text(), b"ab");
        assert_eq!(first.compressed_size, 7);
        let mut recreator = RecreateStreamProcessor::with_config(config);
        let (mut output, _) = recreator
            .recompress(
                &mut Cursor::new(processor.plain_text().text()),
                &first.corrections,
            )
            .unwrap();
        processor.shrink_to_dictionary();
        let second = processor
            .decompress(&compressed[first.compressed_size..])
            .unwrap();
        let (rest, _) = recreator
            .recompress(
                &mut Cursor::new(processor.plain_text().text()),
                &second.corrections,
            )
            .unwrap();
        output.extend(rest);
        assert_eq!(output, compressed);

        let error = preflate_whole_deflate_stream(
            &compressed,
            &PreflateConfig {
                plain_text_limit: 1,
                ..config
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.exit_code(), ExitCode::PlainTextLimit);
    }

    #[test]
    fn reconstruction_limits_input_and_corrections() {
        let (chunk, _) = preflate_whole_deflate_stream(
            &[1, 2, 0, 253, 255, b'a', b'b'],
            &PreflateConfig::default(),
        )
        .unwrap();
        let config = PreflateConfig {
            plain_text_limit: 2,
            ..PreflateConfig::default()
        };
        assert!(
            RecreateStreamProcessor::with_config(config)
                .recompress(&mut Cursor::new(b"ab"), &chunk.corrections)
                .is_ok()
        );
        let mut reader = BufReader::with_capacity(1, Cursor::new(b"abc"));
        let mut recreator = RecreateStreamProcessor::with_config(config);
        let error = recreator
            .recompress(&mut reader, &chunk.corrections)
            .unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::PlainTextLimit);
        assert_eq!(recreator.plain_text.len(), 2);

        let mut reader = Cursor::new(b"ab");
        let error = RecreateStreamProcessor::with_config(PreflateConfig {
            correction_limit: chunk.corrections.len() - 1,
            ..config
        })
        .recompress(&mut reader, &chunk.corrections)
        .unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
        assert_eq!(reader.position(), 0);

        let data = ReconstructionData {
            parameters: empty_stream_parameters(),
            corrections: vec![0; 1024],
        }
        .write();
        assert!(data.len() < 1024);
        let error = RecreateStreamProcessor::with_config(PreflateConfig {
            correction_limit: data.len(),
            ..config
        })
        .recompress(&mut Cursor::new([]), &data)
        .unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
    }

    #[test]
    fn reconstruction_rejects_invalid_dictionary_parameters() {
        for (window_bits, hash_algorithm, max_token_count) in [
            (32, HashAlgorithm::None, 1),
            (
                15,
                HashAlgorithm::Zlib {
                    hash_mask: 32767,
                    hash_shift: 32,
                },
                1,
            ),
            (15, HashAlgorithm::None, 0),
        ] {
            let mut parameters = empty_stream_parameters();
            parameters.window_bits = window_bits;
            parameters.hash_algorithm = hash_algorithm;
            parameters.max_token_count = max_token_count;
            let corrections = ReconstructionData {
                parameters,
                corrections: Vec::new(),
            }
            .write();
            let error = recreate_whole_deflate_stream(&[], &corrections).unwrap_err();
            assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
        }
    }

    #[test]
    fn reconstruction_rejects_chain_depth_above_configured_limit() {
        let mut data = ReconstructionData::read(&empty_block_corrections(1)).unwrap();
        data.parameters.max_chain = 5;
        let corrections = data.write();
        let config = PreflateConfig {
            max_chain_length: 4,
            ..PreflateConfig::default()
        };
        let error = RecreateStreamProcessor::with_config(config)
            .recompress(&mut Cursor::new([]), &corrections)
            .unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);

        assert!(
            RecreateStreamProcessor::with_config(PreflateConfig {
                max_chain_length: 5,
                ..config
            })
            .recompress(&mut Cursor::new([]), &corrections)
            .is_ok()
        );
    }

    #[test]
    fn reconstruction_rejects_unconsumed_plaintext() {
        let parameters = empty_stream_parameters();
        let mut corrections = Vec::new();
        let mut encoder = PredictionEncoderCabac::new(VP8Writer::new(&mut corrections).unwrap());
        encoder.encode_correction(CodecCorrection::BlockTypeCorrection, 0);
        encoder.encode_correction_diff(CodecCorrection::UncompressBlockLenCorrection, 0, 65_535);
        encoder.encode_correction_bool(CodecCorrection::Last, true, false);
        encoder.encode_correction_bool(CodecCorrection::EndOfChunk, true, false);
        encoder.finish();
        let data = ReconstructionData {
            parameters,
            corrections,
        }
        .write();
        let error = recreate_whole_deflate_stream(b"unused", &data).unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
    }

    fn empty_block_corrections(count: usize) -> Vec<u8> {
        let parameters = empty_stream_parameters();
        let mut corrections = Vec::new();
        let mut encoder = PredictionEncoderCabac::new(VP8Writer::new(&mut corrections).unwrap());
        for i in 0..count {
            encoder.encode_correction(CodecCorrection::BlockTypeCorrection, 0);
            encoder.encode_correction_diff(
                CodecCorrection::UncompressBlockLenCorrection,
                0,
                65_535,
            );
            encoder.encode_correction_bool(CodecCorrection::Last, i == count - 1, true);
            encoder.encode_correction_bool(CodecCorrection::EndOfChunk, i == count - 1, true);
        }
        encoder.finish();
        ReconstructionData {
            parameters,
            corrections,
        }
        .write()
    }

    #[test]
    fn reconstruction_block_limit() {
        let mut recreator = RecreateStreamProcessor::new();
        let (output, blocks) = recreator
            .recompress(
                &mut Cursor::new([]),
                &empty_block_corrections(MAX_BLOCKS_PER_CHUNK),
            )
            .unwrap();
        assert_eq!(blocks.len(), MAX_BLOCKS_PER_CHUNK);
        assert_eq!(output.len(), MAX_BLOCKS_PER_CHUNK * 5);
        assert_eq!(&output[output.len() - 5..], &[1, 0, 0, 255, 255]);

        let error =
            recreate_whole_deflate_stream(&[], &empty_block_corrections(MAX_BLOCKS_PER_CHUNK + 1))
                .unwrap_err();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
    }

    #[test]
    fn analysis_block_limit_and_empty_block_roundtrip() {
        let mut compressed = [0, 0, 0, 255, 255].repeat(MAX_BLOCKS_PER_CHUNK);
        let last = compressed.len() - 5;
        compressed[last] = 1;
        let (chunk, plain_text) =
            preflate_whole_deflate_stream(&compressed, &PreflateConfig::default()).unwrap();
        let recreated =
            recreate_whole_deflate_stream(plain_text.text(), &chunk.corrections).unwrap();
        assert_eq!(compressed, recreated);

        compressed[last] = 0;
        compressed.extend_from_slice(&[1, 0, 0, 255, 255]);
        let error = preflate_whole_deflate_stream(&compressed, &PreflateConfig::default())
            .err()
            .unwrap();
        assert_eq!(error.exit_code(), ExitCode::InvalidPredictionData);
    }

    #[test]
    fn reconstruction_allows_empty_blocks_between_data_blocks() {
        let compressed = [
            0, 1, 0, 254, 255, b'a', 0, 0, 0, 255, 255, 1, 1, 0, 254, 255, b'b',
        ];
        let (chunk, plain_text) =
            preflate_whole_deflate_stream(&compressed, &PreflateConfig::default()).unwrap();
        assert_eq!(plain_text.text(), b"ab");
        assert_eq!(
            recreate_whole_deflate_stream(plain_text.text(), &chunk.corrections).unwrap(),
            compressed,
        );
    }

    #[test]
    fn reconstruction_token_capacity_is_bounded_by_plaintext() {
        let parameters = empty_stream_parameters();
        let mut corrections = Vec::new();
        let mut encoder = PredictionEncoderCabac::new(VP8Writer::new(&mut corrections).unwrap());
        encoder.encode_correction_diff(
            CodecCorrection::BlockTypeCorrection,
            BT_STATICHUFF,
            BT_STORED,
        );
        encoder.encode_correction(CodecCorrection::TokenCount, 1_000_001);
        encoder.encode_correction(CodecCorrection::Last, 0);
        encoder.encode_correction(CodecCorrection::EndOfChunk, 0);
        encoder.finish();

        let mut recreator = RecreateStreamProcessor::new();
        let (_, blocks) = recreator
            .recompress(
                &mut Cursor::new([]),
                &ReconstructionData {
                    parameters,
                    corrections,
                }
                .write(),
            )
            .unwrap();
        let DeflateTokenBlockType::Huffman {
            tokens,
            huffman_type: DeflateHuffmanType::Static,
        } = &blocks[0].block_type
        else {
            panic!("Expected a static Huffman block");
        };
        assert_eq!(tokens.capacity(), 0);
    }

    #[test]
    fn corrupted_cabac_corrections_do_not_panic() {
        let data = ReconstructionData::read(&empty_block_corrections(1)).unwrap();
        let config = PreflateConfig {
            max_chain_length: 8,
            plain_text_limit: 1024,
            correction_limit: 1024,
            ..PreflateConfig::default()
        };
        let check = |corrections| {
            let encoded = ReconstructionData {
                parameters: data.parameters,
                corrections,
            }
            .write();
            catch_unwind(AssertUnwindSafe(|| {
                RecreateStreamProcessor::with_config(config)
                    .recompress(&mut Cursor::new([]), &encoded)
            }))
        };

        for length in 0..data.corrections.len() {
            assert!(
                check(data.corrections[..length].to_vec()).is_ok(),
                "truncated CABAC data at byte {length} caused a panic"
            );
        }
        for index in 0..data.corrections.len() {
            for bit in 0..8 {
                let mut corrections = data.corrections.clone();
                corrections[index] ^= 1 << bit;
                assert!(
                    check(corrections).is_ok(),
                    "CABAC byte {index}, bit {bit} caused a panic"
                );
            }
        }
    }

    #[test]
    fn truncated_first_chunk_corrections_are_rejected() {
        let encoded = empty_block_corrections(1);
        assert!(recreate_whole_deflate_stream(&[], &encoded).is_ok());
        for length in 0..encoded.len() {
            assert!(
                recreate_whole_deflate_stream(&[], &encoded[..length]).is_err(),
                "accepted first-chunk corrections truncated to {length} bytes"
            );
        }
    }
}

/// Segmenting must not change a single correction, however small the segments, whether the
/// stream is predicted whole or in chunks.
#[test]
fn verify_segmented_prediction_matches_sequential() {
    use crate::deflate::deflate_reader::parse_deflate_whole;
    use crate::statistical_codec::{CodecAction, VerifyPredictionEncoder};

    type Predict<'a> = &'a dyn Fn(
        &[DeflateTokenBlock],
        &mut TokenPredictor,
        &mut VerifyPredictionEncoder,
        &PlainText,
    ) -> Result<()>;

    let mut files: Vec<_> =
        std::fs::read_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../samples"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".deflate"))
            .collect();
    files.sort();
    assert!(files.len() > 30);

    for f in files {
        let data = crate::utils::read_file(&f);
        let Ok((contents, plain_text)) = parse_deflate_whole(&data) else {
            continue;
        };
        let Ok(params) = estimate_preflate_parameters(&contents, &plain_text) else {
            continue;
        };
        let blocks = &contents.blocks;
        let mut block_start = vec![0];
        for b in blocks {
            block_start.push(block_start.last().unwrap() + block_plain_len(b) as usize);
        }
        let third = |n| {
            (1..blocks.len())
                .find(|&i| block_start[i] >= plain_text.len() * n / 3)
                .unwrap_or(blocks.len())
        };
        let mut chunk_ends = vec![third(1), third(2), blocks.len()];
        chunk_ends.dedup();

        // predicts the chunks ending at `ends` as PreflateStreamProcessor does
        let run = |ends: &[usize], predict: Predict| -> (bool, Vec<CodecAction>) {
            let mut encoder = VerifyPredictionEncoder::new();
            let mut predictor = TokenPredictor::new(&params);
            let mut text = PlainText::new();
            let mut ok = true;
            let mut first = 0;
            for &end in ends {
                text.shrink_to_dictionary();
                text.append(&plain_text.text()[block_start[first]..block_start[end]]);
                predictor.add_missing_previous_hash(&PreflateInput::new(&text));
                ok = predict(&blocks[first..end], &mut predictor, &mut encoder, &text).is_ok();
                if !ok {
                    break;
                }
                first = end;
            }
            let corrections = encoder
                .actions()
                .into_iter()
                .filter(|a| matches!(a, CodecAction::Correction(..)))
                .collect();
            (ok, corrections)
        };

        for ends in [&[blocks.len()][..], &chunk_ends] {
            let seq = run(ends, &|b, p, e, t| {
                predict_blocks(b, p, e, &mut PreflateInput::new(t))
            });
            for segment_len in [1, 20000, 100000] {
                let par = run(ends, &|b, p, e, t| {
                    predict_blocks_segmented(b, p, e, t, 4, segment_len)
                });
                assert_eq!(
                    seq.0, par.0,
                    "{f} chunks {ends:?} segment_len {segment_len}"
                );
                assert!(
                    seq.1 == par.1,
                    "{f} chunks {ends:?} segment_len {segment_len}: corrections differ"
                );
            }
            println!(
                "{f}: chunks {ends:?}, ok={}, {} corrections",
                seq.0,
                seq.1.len()
            );
        }
    }
}
