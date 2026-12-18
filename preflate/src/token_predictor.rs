/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

use crate::{
    bit_helper::DebugHash,
    deflate::{
        deflate_constants::MIN_MATCH,
        deflate_token::{
            BT_DYNAMICHUFF, BT_STATICHUFF, BT_STORED, DeflateHuffmanType, DeflateToken,
            DeflateTokenBlock, DeflateTokenBlockType, DeflateTokenReference, TokenFrequency,
        },
        huffman_calc::HufftreeBitCalc,
    },
    estimator::{
        add_policy_estimator::{DictionaryAddPolicy, cross_4k_boundary},
        preflate_parameter_estimator::{BlockTypeStrategy, TokenPredictorParameters},
        preflate_parse_config::MatchingType,
    },
    hash_chain::MAX_UPDATE_HASH_BATCH,
    hash_chain_holder::{HashChainHolder, MatchResult, new_hash_chain_holder},
    link_chain::Publisher,
    oracle::{self, Oracle},
    preflate_error::{AddContext, ExitCode, PreflateError, Result, err_exit_code},
    preflate_input::{PlainText, PreflateInput},
    statistical_codec::{CodecCorrection, PredictionDecoder, PredictionEncoder},
    stream_processor::WARM_UP_BYTES,
    tree_predictor::{predict_tree_for_block, recreate_tree_for_block},
};

const VERIFY: bool = false;

/// Hop count that instead announces an explicit distance, for references the hash chain cannot
/// reach because the parameters do not fit this part of the stream (they are estimated from the
/// first chunk only). Real hop counts stay below it, since the chain walk stops at 0xffff.
const DIST_ESCAPE: u32 = 0x10000;

pub struct TokenPredictor {
    state: Box<dyn HashChainHolder>,
    params: TokenPredictorParameters,
    pending_reference: Option<DeflateTokenReference>,
    max_token_count: u32,
    oracle: Option<Oracle>,
    /// set while `state` walks links, which need no updates (see link_chain.rs)
    publisher: Option<Publisher>,
    /// whether any reference so far was encoded with `DIST_ESCAPE`
    escaped: bool,
    /// stored bytes just before the input not yet hashed (see flush_stored)
    stored_run: u32,
}

impl std::fmt::Debug for TokenPredictor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenPredictor")
            .field("params", &self.params)
            .field("pending_reference", &self.pending_reference)
            .field("max_token_count", &self.max_token_count)
            .finish()
    }
}

impl TokenPredictor {
    pub fn new(params: &TokenPredictorParameters) -> Self {
        let predictor_state = new_hash_chain_holder(params);

        Self {
            state: predictor_state,
            params: *params,
            pending_reference: None,
            max_token_count: params.max_token_count.into(),
            oracle: None,
            publisher: None,
            escaped: false,
            stored_run: 0,
        }
    }

    pub fn checksum(&self) -> DebugHash {
        assert!(VERIFY);
        let mut c = DebugHash::default();
        self.state.checksum(&mut c);
        c
    }

    pub fn max_chain(&self) -> u32 {
        self.params.max_chain
    }

    pub(crate) fn params(&self) -> &TokenPredictorParameters {
        &self.params
    }

    pub fn escaped(&self) -> bool {
        self.escaped
    }

    /// Carries over escapes made by the predictors of earlier segments.
    pub(crate) fn add_escaped(&mut self, escaped: bool) {
        self.escaped |= escaped;
    }

    /// Encodes the hops to `target` along the hash chain, or `DIST_ESCAPE` and the distance.
    fn encode_dist<D: PredictionEncoder>(
        &mut self,
        codec: &mut D,
        correction: CodecCorrection,
        min_hops: u32,
        target: &DeflateTokenReference,
        input: &PreflateInput,
    ) -> Result<()> {
        match self.state.calculate_hops(target, input) {
            Ok(hops) => codec.encode_correction(correction, hops - min_hops),
            Err(e) if e.exit_code() == ExitCode::MatchNotFound => {
                self.escaped = true;
                codec.encode_correction(correction, DIST_ESCAPE);
                codec.encode_correction(correction, target.dist());
            }
            Err(e) => return Err(e),
        }
        Ok(())
    }

    /// Inverse of `encode_dist`; with `min_hops == 0`, zero hops keeps `predicted_dist`.
    fn decode_dist<D: PredictionDecoder>(
        &self,
        codec: &mut D,
        correction: CodecCorrection,
        min_hops: u32,
        len: u32,
        predicted_dist: u32,
        input: &PreflateInput,
    ) -> Result<u32> {
        let v = codec.decode_correction(correction)?;
        if v == 0 && min_hops == 0 {
            return Ok(predicted_dist);
        }
        if v == DIST_ESCAPE {
            let dist = codec.decode_correction(correction)?;
            if dist == 0 || dist > input.bytes_before() || dist > 32768 {
                return err_exit_code(ExitCode::InvalidPredictionData, "Invalid escaped distance");
            }
            return Ok(dist);
        }
        let hops = v.checked_add(min_hops).ok_or_else(|| {
            PreflateError::new(
                ExitCode::InvalidPredictionData,
                "Reference hop count overflow",
            )
        })?;
        self.state.hop_match(len, hops, input)
    }

    /// in the case where we are processing a continuation, we need to
    /// add the missing hashes of the entries that were at the end of the
    /// input so it can be found.
    /// Predictions come from the oracle wherever it has one; see oracle.rs.
    pub(crate) fn set_oracle(&mut self, oracle: Option<Oracle>) {
        self.oracle = oracle;
    }

    /// Adds `len` positions to the hash chain without predicting them.
    pub(crate) fn skip_hash(&mut self, len: u32, input: &mut PreflateInput) {
        self.state.update_hash(len, input);
        input.advance(len);
    }

    /// Predicts and commits tokens until `end` bytes past `base` as if every prediction were
    /// right, recording those made with no pending reference before or after (see oracle::pack).
    pub(crate) fn speculate(
        &mut self,
        base: u64,
        end: u32,
        input: &mut PreflateInput,
        out: &mut Vec<u64>,
    ) {
        while input.pos() - base < u64::from(end) && input.remaining() > 0 {
            let pending_before = self.pending_reference;
            let token = self.predict_token(input);
            if pending_before.is_none() && self.pending_reference.is_none() {
                out.push(oracle::pack((input.pos() - base) as u32, &token));
            }
            self.commit_token(&token, input);
        }
    }

    /// Skips a stored block's bytes, which need no prediction: only the hash chain carries
    /// them on, and flush_stored adds them once the chain is next used.
    fn skip_stored(&mut self, len: u32, input: &mut PreflateInput) {
        self.stored_run = self.stored_run.saturating_add(len);
        input.advance(len);
    }

    /// Hashes the stored bytes skipped just before `input`, each as a literal. Lookups reach
    /// back a window at most, so when the run spans WARM_UP_BYTES only its end is hashed, into
    /// an emptied chain: what it held is out of reach.
    pub(crate) fn flush_stored(&mut self, input: &PreflateInput) {
        let mut n = std::mem::take(&mut self.stored_run);
        if n == 0 {
            return;
        }
        if n >= WARM_UP_BYTES {
            n = WARM_UP_BYTES;
            self.state.restart_at(input.pos() - u64::from(n));
        }
        let mut at = input.rewound(n);
        while n > 0 {
            let len = n.min(MAX_UPDATE_HASH_BATCH);
            self.state.update_hash_each(len, &at);
            at.advance(len);
            n -= len;
        }
    }

    /// see HashChain::start_at
    pub(crate) fn start_at(&mut self, pos: u64) {
        self.state.start_at(pos);
    }

    /// Swaps in another hash chain, with `publisher` if it walks links.
    pub(crate) fn replace_chain(
        &mut self,
        state: Box<dyn HashChainHolder>,
        publisher: Option<Publisher>,
    ) -> Box<dyn HashChainHolder> {
        debug_assert!(self.stored_run == 0);
        self.publisher = publisher;
        std::mem::replace(&mut self.state, state)
    }

    /// Refills the hash chain from the dictionary before `plain_text`, as a predictor carried
    /// over from the previous chunk would have it where oracle::position_determined.
    pub(crate) fn warm_up_dictionary(&mut self, plain_text: &PlainText) {
        debug_assert!(self.stored_run == 0);
        self.state = new_hash_chain_holder(&self.params);
        let mut warm = PreflateInput::new_at_prefix(plain_text);
        self.state.start_at(warm.pos());
        let mut left = plain_text.prefix().len() as u32;
        while left > 0 {
            let n = left.min(MAX_UPDATE_HASH_BATCH);
            self.skip_hash(n, &mut warm);
            left -= n;
        }
    }

    pub fn add_missing_previous_hash(&mut self, input: &PreflateInput) {
        debug_assert!(self.stored_run == 0);
        self.state.add_missing_previous_hash(input);
    }

    pub fn predict_block_type(&self) -> u32 {
        match self.params.block_type_strategy {
            BlockTypeStrategy::Dynamic => BT_DYNAMICHUFF,
            BlockTypeStrategy::Mixed => BT_DYNAMICHUFF,
            BlockTypeStrategy::Static => BT_STATICHUFF,
            BlockTypeStrategy::Uncompressed => BT_STORED,
        }
    }

    #[inline(never)] // don't inline so we get better call stacks
    pub fn predict_block<D: PredictionEncoder>(
        &mut self,
        block: &DeflateTokenBlock,
        codec: &mut D,
        input: &mut PreflateInput,
        final_block_in_chunk: bool,
    ) -> Result<()> {
        self.pending_reference = None;

        codec.encode_verify_state("blocktypestart", 0);

        let tokens;
        let huffman_encoding;

        match &block.block_type {
            DeflateTokenBlockType::Stored { uncompressed } => {
                codec.encode_correction_diff(
                    CodecCorrection::BlockTypeCorrection,
                    BT_STORED,
                    self.predict_block_type(),
                );

                codec.encode_correction_diff(
                    CodecCorrection::UncompressBlockLenCorrection,
                    uncompressed.len() as u32,
                    65535,
                );

                self.skip_stored(uncompressed.len() as u32, input);
                if final_block_in_chunk {
                    self.flush_stored(input);
                }

                // last indicator is predicted by reaching the end of the input, although
                // we could have some empty blocks after this just for fun
                codec.encode_correction_bool(
                    CodecCorrection::Last,
                    block.last,
                    input.remaining() == 0,
                );

                codec.encode_verify_state("done", if VERIFY { self.checksum().hash() } else { 0 });
                return Ok(());
            }
            DeflateTokenBlockType::Huffman {
                tokens: t,
                huffman_type,
                ..
            } => {
                match huffman_type {
                    DeflateHuffmanType::Static { .. } => {
                        codec.encode_correction_diff(
                            CodecCorrection::BlockTypeCorrection,
                            BT_STATICHUFF,
                            self.predict_block_type(),
                        );
                        huffman_encoding = None;
                    }
                    DeflateHuffmanType::Dynamic {
                        huffman_encoding: h,
                        ..
                    } => {
                        codec.encode_correction_diff(
                            CodecCorrection::BlockTypeCorrection,
                            BT_DYNAMICHUFF,
                            self.predict_block_type(),
                        );
                        huffman_encoding = Some(h);
                    }
                }

                tokens = t
            }
        }

        self.flush_stored(input);

        // if the block ends at an unexpected point, or it contains more tokens
        // than expected, we will need to encode the block size
        if (!final_block_in_chunk && tokens.len() != self.max_token_count as usize)
            || tokens.len() > self.max_token_count as usize
        {
            codec.encode_correction(
                CodecCorrection::TokenCount,
                u32::try_from(tokens.len()).unwrap() + 1,
            );
        } else {
            codec.encode_correction(CodecCorrection::TokenCount, 0);
        }

        codec.encode_verify_state("start", if VERIFY { self.checksum().hash() } else { 0 });

        let mut freq = TokenFrequency::default();

        for i in 0..tokens.len() {
            let target_token = &tokens[i];

            codec.encode_verify_state(
                "token",
                if VERIFY {
                    self.checksum().hash()
                } else {
                    i as u64
                },
            );

            /*
            if i == 7718
                && *target_token
                    == PreflateToken::Reference(PreflateTokenReference::new(7, 17, false))
            {
                println!("target = {:?}", target_token)
            }*/

            let predicted_token = self.predict_token(input);

            /*
            let hash = self.state.calculate_hash();
            println!(
                "B{}T{}: TGT({},{}) -> PRD({},{}), H({})",
                blockno,
                i,
                block.tokens[i].len(),
                block.tokens[i].dist(),
                predicted_token.len(),
                predicted_token.dist(),
                hash
            );
            */

            // Debug print statement
            // println!("B{}T{}: TGT({},{}) -> PRD({},{})", blockno, i, target_token.len, target_token.dist, predicted_token.len, predicted_token.dist);

            match target_token {
                DeflateToken::Literal(_) => {
                    match predicted_token {
                        DeflateToken::Literal(_) => {
                            codec.encode_misprediction(
                                CodecCorrection::LiteralPredictionWrong,
                                false,
                            );
                        }
                        DeflateToken::Reference(..) => {
                            // target had a literal, so we were wrong if we predicted a reference
                            codec.encode_misprediction(
                                CodecCorrection::ReferencePredictionWrong,
                                true,
                            );
                        }
                    }
                }
                DeflateToken::Reference(target_ref) => {
                    let predicted_ref = match predicted_token {
                        DeflateToken::Literal(_) => {
                            // target had a reference, so we were wrong if we predicted a literal
                            codec.encode_misprediction(
                                CodecCorrection::LiteralPredictionWrong,
                                true,
                            );
                            self.repredict_reference(Some(*target_ref), input)
                                .with_context(|| {
                                    format!(
                                        "repredict_reference target={:?} index={}",
                                        target_ref, i
                                    )
                                })?
                        }
                        DeflateToken::Reference(r) => {
                            // we predicted a reference correctly, so verify that the length/dist was correct
                            codec.encode_misprediction(
                                CodecCorrection::ReferencePredictionWrong,
                                false,
                            );
                            r
                        }
                    };

                    codec.encode_correction_diff(
                        CodecCorrection::LenCorrection,
                        target_ref.len(),
                        predicted_ref.len(),
                    );

                    if predicted_ref.len() != target_ref.len() {
                        self.encode_dist(
                            codec,
                            CodecCorrection::DistAfterLenCorrection,
                            1,
                            target_ref,
                            input,
                        )
                        .with_context(|| {
                            format!("calculate_hops p={:?}, t={:?}", predicted_ref, target_ref)
                        })?;
                    } else if target_ref.dist() != predicted_ref.dist() {
                        self.encode_dist(
                            codec,
                            CodecCorrection::DistOnlyCorrection,
                            0,
                            target_ref,
                            input,
                        )
                        .with_context(|| {
                            format!("calculate_hops p={:?}, t={:?}", predicted_ref, target_ref)
                        })?;
                    } else {
                        codec.encode_correction(CodecCorrection::DistOnlyCorrection, 0);
                    }
                }
            }

            self.commit_token(target_token, input);
            freq.commit_token(target_token);
        }

        if let Some(huffman_encoding) = huffman_encoding {
            predict_tree_for_block(huffman_encoding, &freq, codec, HufftreeBitCalc::Zlib)?;
        }

        // last indicator is predicted by reaching the end of the input, although
        // we could have some empty blocks after this just for fun
        codec.encode_correction_bool(CodecCorrection::Last, block.last, input.remaining() == 0);

        codec.encode_verify_state("done", if VERIFY { self.checksum().hash() } else { 0 });

        Ok(())
    }

    #[inline(never)] // don't inline so we get better call stacks
    pub fn recreate_block<D: PredictionDecoder>(
        &mut self,
        codec: &mut D,
        input: &mut PreflateInput,
    ) -> Result<DeflateTokenBlock> {
        self.pending_reference = None;

        codec.decode_verify_state("blocktypestart", 0);

        let bt = codec.decode_correction_diff(
            CodecCorrection::BlockTypeCorrection,
            self.predict_block_type(),
        )?;

        match bt {
            BT_STORED => {
                let uncompressed_len = codec
                    .decode_correction_diff(CodecCorrection::UncompressBlockLenCorrection, 65535)?;

                if uncompressed_len > 65535 || uncompressed_len > input.remaining() {
                    return err_exit_code(ExitCode::InvalidDeflate, "Invalid stored block len");
                }

                let uncompressed = input.cur_chars(0)[..uncompressed_len as usize].to_vec();
                // recreate_blocks_with flushes at the end of the chunk
                self.skip_stored(uncompressed_len, input);

                let last =
                    codec.decode_correction_bool(CodecCorrection::Last, input.remaining() == 0)?;

                return Ok(DeflateTokenBlock {
                    block_type: DeflateTokenBlockType::Stored { uncompressed },
                    last,
                });
            }
            BT_STATICHUFF | BT_DYNAMICHUFF => {
                self.flush_stored(input);
            }
            _ => {
                return err_exit_code(ExitCode::InvalidDeflate, "Invalid block type");
            }
        }

        let mut blocksize = codec.decode_correction(CodecCorrection::TokenCount)?;
        if blocksize == 0 {
            blocksize = self.max_token_count;
        } else {
            blocksize -= 1;
        }

        // rust aborts on OOM, so check before we allocate to avoid crashing the process
        let mut tokens = Vec::new();
        if tokens
            .try_reserve_exact(blocksize.min(input.remaining()) as usize)
            .is_err()
        {
            return err_exit_code(ExitCode::OutOfMemory, "Out of memory");
        }

        let mut freq = TokenFrequency::default();

        codec.decode_verify_state("start", if VERIFY { self.checksum().hash() } else { 0 });

        while input.remaining() != 0 && tokens.len() < blocksize as usize {
            codec.decode_verify_state(
                "token",
                if VERIFY {
                    self.checksum().hash()
                } else {
                    tokens.len() as u64
                },
            );

            let mut predicted_ref: DeflateTokenReference;
            match self.predict_token(input) {
                DeflateToken::Literal(l) => {
                    let not_ok =
                        codec.decode_misprediction(CodecCorrection::LiteralPredictionWrong)?;
                    if !not_ok {
                        self.commit_token(&DeflateToken::Literal(l), input);
                        freq.commit_token(&DeflateToken::Literal(l));

                        tokens.push(DeflateToken::Literal(l));
                        continue;
                    }

                    predicted_ref = self.repredict_reference(None, input).with_context(|| {
                        format!("repredict_reference token_count={:?}", tokens.len())
                    })?;
                }
                DeflateToken::Reference(r) => {
                    let not_ok =
                        codec.decode_misprediction(CodecCorrection::ReferencePredictionWrong)?;
                    if not_ok {
                        let c = input.cur_char(0);
                        self.commit_token(&DeflateToken::Literal(c), input);
                        freq.commit_token(&DeflateToken::Literal(c));

                        tokens.push(DeflateToken::Literal(c));
                        continue;
                    }

                    predicted_ref = r;
                }
            }

            let new_len = codec
                .decode_correction_diff(CodecCorrection::LenCorrection, predicted_ref.len())?;
            if !(3..=258).contains(&new_len) || new_len > input.remaining() {
                return err_exit_code(ExitCode::InvalidPredictionData, "Invalid reference length");
            }

            if new_len != predicted_ref.len() {
                let dist = self
                    .decode_dist(
                        codec,
                        CodecCorrection::DistAfterLenCorrection,
                        1,
                        new_len,
                        predicted_ref.dist(),
                        input,
                    )
                    .with_context(|| format!("hop_match l={} {:?}", new_len, predicted_ref))?;
                predicted_ref = DeflateTokenReference::new(new_len, dist);
            } else {
                let dist = self
                    .decode_dist(
                        codec,
                        CodecCorrection::DistOnlyCorrection,
                        0,
                        new_len,
                        predicted_ref.dist(),
                        input,
                    )
                    .with_context(|| format!("recalculate_distance token {}", tokens.len()))?;
                predicted_ref = DeflateTokenReference::new(new_len, dist);
            }

            self.commit_token(&DeflateToken::Reference(predicted_ref), input);
            freq.commit_token(&DeflateToken::Reference(predicted_ref));
            tokens.push(DeflateToken::Reference(predicted_ref));
        }

        let huffman_type = if bt == BT_STATICHUFF {
            DeflateHuffmanType::Static
        } else {
            DeflateHuffmanType::Dynamic {
                huffman_encoding: recreate_tree_for_block(&freq, codec, HufftreeBitCalc::Zlib)?,
            }
        };

        let last = codec.decode_correction_bool(CodecCorrection::Last, input.remaining() == 0)?;

        let b = DeflateTokenBlock {
            last,
            block_type: DeflateTokenBlockType::Huffman {
                tokens,
                huffman_type,
            },
        };

        codec.decode_verify_state("done", if VERIFY { self.checksum().hash() } else { 0 });

        Ok(b)
    }

    #[inline(always)]
    fn predict_token(&mut self, input: &PreflateInput) -> DeflateToken {
        if self.pending_reference.is_none() {
            if let Some(o) = &mut self.oracle {
                if let Some(t) = o.lookup(input.pos()) {
                    return oracle::token_from_oracle(t, input);
                }
            }
        }
        if input.bytes_before() == 0
            || input.remaining() < MIN_MATCH
            || (self.params.add_policy == DictionaryAddPolicy::AddFirstExcept4kBoundary
                && cross_4k_boundary(input.pos()))
        {
            return DeflateToken::Literal(input.cur_char(0));
        }

        let m = if let Some(pending) = self.pending_reference {
            MatchResult::Success(pending)
        } else {
            self.state.match_token_0(0, self.params.max_chain, input)
        };

        self.pending_reference = None;

        if let MatchResult::Success(match_token) = m {
            if match_token.len() < MIN_MATCH {
                return DeflateToken::Literal(input.cur_char(0));
            }

            // match is too small and far way to be worth encoding as a distance/length pair.
            if match_token.len() == 3
                && match_token.dist() > u32::from(self.params.max_dist_3_matches)
            {
                return DeflateToken::Literal(input.cur_char(0));
            }

            // Check for a longer match that starts at the next byte, in which case we should
            // just emit a literal instead of a distance/length pair.
            if let MatchingType::Lazy {
                good_length,
                max_lazy,
            } = self.params.matching_type
            {
                if match_token.len() < u32::from(max_lazy)
                    && input.remaining() >= match_token.len() + 2
                {
                    let mut max_depth = self.params.max_chain;

                    if self.params.zlib_compatible && match_token.len() >= u32::from(good_length) {
                        // zlib shortens the amount we search by half if the match is "good" enough
                        max_depth >>= 2;
                    }

                    let match_next = self
                        .state
                        .match_token_1(match_token.len(), max_depth, input);

                    if let MatchResult::Success(m) = match_next {
                        if m.len() > match_token.len() {
                            self.pending_reference = Some(m);

                            if !self.params.zlib_compatible {
                                self.pending_reference = None;
                            }
                            return DeflateToken::Literal(input.cur_char(0));
                        }
                    }
                }
            }

            DeflateToken::Reference(match_token)
        } else {
            DeflateToken::Literal(input.cur_char(0))
        }
    }

    /// When the predicted token was a literal, but the actual token was a reference, try again
    /// to find a match for the reference.
    fn repredict_reference(
        &mut self,
        _dist_match: Option<DeflateTokenReference>,
        input: &mut PreflateInput,
    ) -> Result<DeflateTokenReference> {
        if input.bytes_before() == 0 || input.remaining() < MIN_MATCH {
            return err_exit_code(
                ExitCode::PredictionFailure,
                "Not enough space left to find a reference",
            );
        }

        /*
        if let Some(x) = dist_match {
            if x.dist() == 32653 {
                println!("dist_match = {:?}", dist_match);
            }
        }
        */

        let match_token = self.state.match_token_0(0, self.params.max_chain, input);

        self.pending_reference = None;

        if let MatchResult::Success(m) = match_token {
            if m.len() >= MIN_MATCH {
                return Ok(m);
            }
        }

        // If we didn't find a match, try again with a larger chain
        let match_token = self.state.match_token_0(0, 4096, input);

        if let MatchResult::Success(m) = match_token {
            if m.len() >= MIN_MATCH {
                return Ok(m);
            }
        }

        // The parameters do not fit here (see DIST_ESCAPE): predict the shortest match, and
        // the length and distance corrections carry the rest.
        Ok(DeflateTokenReference::new(MIN_MATCH, 1))
    }

    #[inline(always)]
    pub(crate) fn commit_token(&mut self, token: &DeflateToken, input: &mut PreflateInput) {
        if let Some(p) = &mut self.publisher {
            p.publish(input.pos());
            input.advance(match token {
                DeflateToken::Literal(_) => 1,
                DeflateToken::Reference(t) => t.len(),
            });
            return;
        }
        match token {
            DeflateToken::Literal(_) => {
                self.state.update_hash(1, input);
                input.advance(1);
            }
            DeflateToken::Reference(t) => {
                self.state.update_hash(t.len(), input);
                input.advance(t.len());
            }
        }
    }
}

#[cfg(test)]
fn zlib_level_1_params() -> TokenPredictorParameters {
    use crate::estimator::add_policy_estimator::DictionaryAddPolicy;
    use crate::estimator::preflate_parameter_estimator::{BlockTypeStrategy, PreflateStrategy};
    use crate::hash_algorithm::HashAlgorithm;

    TokenPredictorParameters {
        matches_to_start_detected: false,
        very_far_matches_detected: false,
        window_bits: 15,
        strategy: PreflateStrategy::Default,
        nice_length: 8,
        add_policy: DictionaryAddPolicy::AddFirst(4),
        max_token_count: 16383,
        zlib_compatible: true,
        max_dist_3_matches: 32488,
        matching_type: MatchingType::Greedy,
        max_chain: 4,
        min_len: 3,
        block_type_strategy: BlockTypeStrategy::Dynamic,
        hash_algorithm: HashAlgorithm::Zlib {
            hash_mask: 32767,
            hash_shift: 5,
        },
    }
}

/// test predictor with a standard zlib match that doesn't need any correction
#[test]
pub fn test_predictor_block_perfect() {
    use crate::deflate::deflate_reader;
    use crate::preflate_input::PreflateInput;
    use crate::statistical_codec::AssertDefaultOnlyEncoder;

    let compressed_data = crate::utils::read_file("compressed_zlib_level1.deflate");

    let (contents, plain_text) = deflate_reader::parse_deflate_whole(&compressed_data).unwrap();

    let mut predictor = TokenPredictor::new(&zlib_level_1_params());

    // this codec doesn't do anything other than say default value for everything
    let mut codec = AssertDefaultOnlyEncoder {};

    let mut input = PreflateInput::new(&plain_text);

    for i in 0..contents.blocks.len() {
        predictor
            .predict_block(
                &contents.blocks[i],
                &mut codec,
                &mut input,
                i == contents.blocks.len() - 1,
            )
            .unwrap();
    }
}

/// test predictor only calleing PredictToken (excludes block prediction)
#[test]
pub fn test_predictor_token_only() {
    use crate::deflate::deflate_reader;
    use crate::preflate_input::PreflateInput;

    let compressed_data = crate::utils::read_file("compressed_zlib_level1.deflate");

    let (contents, plain_text) = deflate_reader::parse_deflate_whole(&compressed_data).unwrap();

    let mut predictor = TokenPredictor::new(&zlib_level_1_params());

    let mut input = PreflateInput::new(&plain_text);

    for i in 0..contents.blocks.len() {
        let b = &contents.blocks[i];
        match &b.block_type {
            DeflateTokenBlockType::Huffman { tokens, .. } => {
                for i in 0..tokens.len() {
                    assert_eq!(predictor.predict_token(&mut input), tokens[i]);
                    predictor.commit_token(&tokens[i], &mut input);
                }
            }
            _ => {
                panic!("unexpected block type")
            }
        }
    }
}

/// test building plain_text incrementally
#[test]
pub fn test_predictor_incremental() {
    use crate::deflate::deflate_reader;
    use crate::preflate_input::{PlainText, PreflateInput};

    let compressed_data = crate::utils::read_file("compressed_zlib_level1.deflate");

    let (contents, plain_text_original) =
        deflate_reader::parse_deflate_whole(&compressed_data).unwrap();

    let mut predictor = TokenPredictor::new(&zlib_level_1_params());

    let mut plain_text = PlainText::new();

    let mut start_pos = 0;

    for i in 0..contents.blocks.len() {
        // build th plain text from the block
        println!("block {}, plaintext {:?}", i, &plain_text);
        let b = &contents.blocks[i];
        match &b.block_type {
            DeflateTokenBlockType::Huffman { tokens, .. } => {
                for i in 0..tokens.len() {
                    match tokens[i] {
                        DeflateToken::Literal(l) => {
                            plain_text.append(&[l]);
                        }
                        DeflateToken::Reference(r) => {
                            plain_text.append_reference(r.dist(), r.len()).unwrap();
                        }
                    }
                }

                crate::utils::assert_eq_array(
                    plain_text.prefix(),
                    &plain_text_original.text()[start_pos - plain_text.prefix().len()..start_pos],
                );
                crate::utils::assert_eq_array(
                    plain_text.text(),
                    &plain_text_original.text()[start_pos..start_pos + plain_text.len()],
                );

                let mut input = PreflateInput::new(&plain_text);

                if plain_text.prefix().len() > 0 {
                    predictor.add_missing_previous_hash(&input);
                }

                for i in 0..tokens.len() {
                    assert_eq!(
                        predictor.predict_token(&input),
                        tokens[i],
                        "token {} input {}",
                        i,
                        input.pos() as usize - start_pos
                    );
                    predictor.commit_token(&tokens[i], &mut input);
                }
            }
            _ => {
                panic!("unexpected block type")
            }
        }

        start_pos += plain_text.len();

        plain_text.shrink_to_dictionary();
    }
}

/// A run of stored bytes skipped and flushed must leave the hash chain finding what hashing
/// each byte as a literal does, for every hash, add policy and window, whether the run is
/// short enough to be hashed whole or long enough to restart the chain.
#[test]
fn stored_run_predicts_as_hashing_each_byte() {
    use crate::deflate::deflate_reader::parse_deflate_whole;
    use crate::estimator::preflate_parameter_estimator::estimate_preflate_parameters;
    use crate::hash_algorithm::HashAlgorithm;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn pick<T: Copy>(&mut self, v: &[T]) -> T {
            v[self.next() as usize % v.len()]
        }
    }
    let mut r = Rng(0x9e3779b97f4a7c15);

    let (contents, sample) =
        parse_deflate_whole(&crate::utils::read_file("compressed_zlib_level6.deflate")).unwrap();
    let base = estimate_preflate_parameters(&contents, &sample).unwrap();
    let sample = sample.text();

    let runs = [
        1,
        300,
        20000,
        WARM_UP_BYTES - 1,
        WARM_UP_BYTES,
        WARM_UP_BYTES + 1,
        70000,
        200000,
    ];
    let mut predictions = 0;
    for case in 0..48 {
        let mut params = base;
        params.hash_algorithm = r.pick(&[
            HashAlgorithm::Zlib {
                hash_mask: 0x7fff,
                hash_shift: 5,
            },
            HashAlgorithm::Zlib {
                hash_mask: 0x1ff,
                hash_shift: 3,
            },
            HashAlgorithm::MiniZFast,
            HashAlgorithm::Libdeflate4,
            HashAlgorithm::Libdeflate4Fast,
            HashAlgorithm::ZlibNG,
            HashAlgorithm::RandomVector,
            HashAlgorithm::Crc32cHash,
        ]);
        params.add_policy = r.pick(&[
            DictionaryAddPolicy::AddAll,
            DictionaryAddPolicy::AddFirst(4),
            DictionaryAddPolicy::AddFirstAndLast(16),
            DictionaryAddPolicy::AddFirstExcept4kBoundary,
            DictionaryAddPolicy::AddFirstWith32KBoundary,
        ]);
        params.matching_type = r.pick(&[
            MatchingType::Greedy,
            MatchingType::Lazy {
                good_length: 8,
                max_lazy: 16,
            },
        ]);
        params.window_bits = r.pick(&[9, 12, 15]);
        params.very_far_matches_detected = r.next() % 2 == 0;
        let run = runs[case % runs.len()];

        // text, then the run: noise with copies of the text and of itself, so that matches
        // reach into it, across it and from past it; then text copying from all of these
        let mut text = Vec::new();
        let copy = |text: &mut Vec<u8>, r: &mut Rng, n: usize| {
            let n = 1 + n % 300;
            let at = r.next() as usize % (sample.len() - n);
            text.extend_from_slice(&sample[at..at + n]);
        };
        text.extend_from_slice(&sample[..20000]);
        let run_start = text.len();
        while text.len() < run_start + run as usize {
            match r.next() % 3 {
                0 => {
                    let n = r.next() as usize;
                    copy(&mut text, &mut r, n)
                }
                1 if text.len() > 300 => {
                    let at = text.len() - 300 - r.next() as usize % 40000.min(text.len() - 300);
                    text.extend_from_within(at..at + 1 + r.next() as usize % 299);
                }
                _ => text.extend((0..r.next() % 500).map(|_| r.next() as u8)),
            }
        }
        text.truncate(run_start + run as usize);
        let run_end = text.len();
        // copies from the far end of the window first, where a chain rebuilt too short ends
        let window = 1usize << params.window_bits;
        while text.len() < run_end + 2000 && text.len() > window {
            let at = text.len() - window + r.next() as usize % 64;
            text.extend_from_within(at..at + 3 + r.next() as usize % 40);
        }
        // past the window, and past where the run ends if the tokens overshoot run_start
        while text.len() < run_end + 40000 {
            if r.next() % 2 == 0 {
                let n = r.next() as usize;
                copy(&mut text, &mut r, n);
            } else {
                let at = text.len() - 300 - r.next() as usize % 50000.min(text.len() - 300);
                text.extend_from_within(at..at + 1 + r.next() as usize % 299);
            }
        }
        let plain = PlainText::new_with_data(text);

        let mut a = TokenPredictor::new(&params);
        let mut b = TokenPredictor::new(&params);
        let mut ia = PreflateInput::new(&plain);
        let mut ib = PreflateInput::new(&plain);
        while ia.pos() < run_start as u64 {
            let t = a.predict_token(&ia);
            b.predict_token(&ib);
            a.commit_token(&t, &mut ia);
            b.commit_token(&t, &mut ib);
        }
        // a block ends where the tokens do, at or a match past run_start
        a.pending_reference = None;
        b.pending_reference = None;
        let mut left = run;
        while left > 0 {
            // stored blocks of any length, one after another
            let len = left.min(1 + (r.next() % 40000) as u32);
            for _ in 0..len {
                a.commit_token(&DeflateToken::Literal(ia.cur_char(0)), &mut ia);
            }
            b.skip_stored(len, &mut ib);
            left -= len;
        }
        b.flush_stored(&ib);
        assert_eq!(ia.pos(), ib.pos());

        while ia.remaining() > 0 {
            let t = a.predict_token(&ia);
            assert_eq!(t, b.predict_token(&ib), "case {case} at {}", ia.pos());
            if let DeflateToken::Reference(target) = t {
                assert_eq!(
                    a.state.calculate_hops(&target, &ia).ok(),
                    b.state.calculate_hops(&target, &ib).ok(),
                    "case {case} at {}",
                    ia.pos()
                );
            }
            a.commit_token(&t, &mut ia);
            b.commit_token(&t, &mut ib);
            predictions += 1;
        }
    }
    assert!(predictions > 1_000_000, "{predictions}");
}
