# Architecture

## Physical layers and recursions

`num_layers` counts physical blocks. The same block parameters execute `recursions` times. A tied projection means that one parameter tensor is reused; it does not mean that latent states from different recursions are equal or shared.

The model predicts next tokens only after the final recursion. Between recursions it applies Update Normalization to the change in the hidden state and adds that normalized update to the recursion input.

## Base and Stage memory

At the first physical layer of each causal group, recursion 1 writes a token-only Base latent. Layers in that group decode the same latent using layer-specific Base K/V decoders. Every layer execution writes a contextual Stage latent. The default paper path ties the Stage writer and decoders across recursions while retaining distinct Stage tensors.

For each source position, decoded Base and current Stage content K/V are added. Positional keys follow their own path. The combined content and positional key participate in one causal, same-document softmax.

The readable implementation is in `tala/models/attention/tala.py`. Invalid grouped configurations are rejected by `TALAConfig`.

## TALA+SWA

The selected paper TALA+SWA path uses full-history recursion-1 global Base+Stage memory. Recursions 2–4 read that global memory and a current-recursion local bank covering the most recent `W` legal positions. A token inside the local window appears in both banks as two source slots. The implementation concatenates those slots and normalizes once; it does not deduplicate overlap or combine two separately normalized outputs.

Local windows reset at packed-document boundaries. `i-63` is visible and `i-64` is not for `W=64`. The current reference path is in `tala/models/attention/tala_swa.py`.

## Current backend boundary

The checked-in path computes scores and softmax in FP32 and is designed as a transparent oracle. It is not an optimized training or autoregressive decoding kernel. RC1 must not claim paper throughput or efficient decode speed until the optimized backend is legally integrated and passes BF16 old-vs-release and performance gates.
