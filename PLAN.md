# FeatherJEPA: An Ultra-Lightweight Elastic JEPA Architecture for Any-Device AI

## 1. Goal

FeatherJEPA is a proposed ultra-lightweight multimodal foundation architecture designed for phones, laptops, browsers, embedded devices, wearables, and low-power edge hardware.

The central idea is simple:

> Train the model to understand the world by predicting future or missing latent states, not by reconstructing pixels, waveforms, or full token streams.

FeatherJEPA combines four ideas:

1. JEPA-style latent prediction as the core self-supervised learning objective.
2. Gemma-style on-device efficiency: effective parameters, PLE-style layer embeddings, QAT, speculative decoding, and conditional modality loading.
3. Matryoshka-style elastic execution: one checkpoint can run as a tiny, small, or full model depending on the device.
4. Hybrid recurrent/attention sequence modeling: most layers use cheap recurrent or SSM-style memory; only selected layers use attention.

The model is not intended to be a giant chatbot compressed downward. It is designed from the beginning as an edge-native world model with a small language interface.

---

## 2. Model Name

**FeatherJEPA**

Full name: **Featherweight Joint-Embedding Predictive Architecture**

Short variants:

* **FeatherJEPA-Nano**: 120M–180M active parameters
* **FeatherJEPA-Micro**: 300M–450M active parameters
* **FeatherJEPA-Edge**: 700M–1.2B active parameters
* **FeatherJEPA-Pro**: 2B–4B effective parameters for high-end phones, laptops, and browser NPUs

---

## 3. Core Philosophy

Most small models waste too much capacity learning surface reconstruction. FeatherJEPA instead learns compressed semantic state.

For image, audio, video, and sensor streams, the model does not try to regenerate the original signal. It predicts the latent representation of hidden or future parts of the input.

For text, it still learns next-token prediction, but next-token prediction is secondary. The primary training signal is latent consistency:

* What is happening?
* What changed?
* What is likely next?
* Which missing state explains the visible context?
* Which action or instruction would move the world from state A to state B?

This makes the model useful for:

* on-device assistants
* camera understanding
* audio understanding
* robotics
* UI agents
* offline search
* private personal memory
* real-time perception
* low-power summarization
* edge reasoning

---

## 4. High-Level Architecture

```text
Input Modalities
│
├── Text tokenizer
├── Mobile vision encoder
├── Streaming audio encoder
├── Video frame/event encoder
└── Sensor/time-series encoder
        │
        ▼
Universal Latent Adapter
        │
        ▼
Elastic Hybrid Core
        │
        ├── JEPA Context Encoder
        ├── JEPA Predictor
        ├── Tiny Generative Decoder
        ├── Multi-token Draft Head
        └── Task / Tool / Planning Heads
```

The architecture is made of six main blocks:

1. Modality encoders
2. Universal latent adapter
3. Elastic hybrid core
4. JEPA prediction module
5. Lightweight generative decoder
6. Device-aware runtime scheduler

---

## 5. Modality Encoders

### 5.1 Text

Use a compact multilingual tokenizer.

Recommended vocabulary:

* Nano: 32K–64K tokens
* Micro: 64K–128K tokens
* Edge/Pro: 128K–256K tokens

The tokenizer should support:

* byte fallback
* code tokens
* tool-call tokens
* multimodal boundary tokens
* system/user/assistant roles
* optional thinking-control tokens

The text embedding table is shared between:

* input embeddings
* output LM head
* draft model
* JEPA text-target encoder

This reduces memory and improves consistency.

---

### 5.2 Vision

Use a MobileNet-V5 / MobileViT-style encoder rather than a heavy ViT for small devices.

Vision encoder modes:

| Mode       |                        Visual tokens | Use case |
| ---------- | -----------------------------------: | -------- |
| 16 tokens  | scene classification, camera trigger |          |
| 32 tokens  |         captioning, object awareness |          |
| 64 tokens  |         UI understanding, simple OCR |          |
| 128 tokens |       documents, charts, screenshots |          |
| 256 tokens |            high-detail OCR, diagrams |          |

The vision encoder is conditionally loaded. If the user is doing text-only work, vision weights stay off-chip or unloaded.

For very small devices, vision can be replaced by a tiny event encoder that only emits:

* object tokens
* motion tokens
* layout tokens
* saliency tokens

---

### 5.3 Audio

Use a streaming audio encoder that emits low-rate semantic tokens.

Target rate:

* 5–10 latent tokens per second for speech
* 1–4 latent tokens per second for environmental sound
* optional higher rate for music or precise acoustic analysis

Audio is also conditionally loaded.

The audio encoder should support:

* speech recognition
* speech translation
* speaker/environment cues
* event detection
* low-latency wake-word mode

---

### 5.4 Video

Video is not handled by processing every frame as a full image.

Instead, FeatherJEPA uses a three-level video representation:

1. Sparse keyframes
2. Motion/event tokens
3. Latent state deltas

The model predicts future video states in latent space.

This makes video understanding feasible on-device because the core model sees compressed temporal states rather than dense frame tokens.

---

### 5.5 Sensor / Device Context

Optional small encoders can handle:

* accelerometer
* gyroscope
* GPS region
* touch events
* app/UI state
* robot proprioception
* IoT sensor streams

These are projected into the same latent space as text, audio, and vision.

---

## 6. Universal Latent Adapter

All modalities are projected into a shared latent space.

Recommended latent sizes:

| Variant | Latent width |
| ------- | -----------: |
| Nano    |          384 |
| Micro   |      512–640 |
| Edge    |     768–1024 |
| Pro     |    1280–1536 |

The adapter uses:

* RMSNorm
* small linear projection
* modality type embedding
* time/position embedding
* optional confidence embedding
* optional device-state embedding

The adapter should avoid heavy cross-attention. For edge inference, simple projection and gated fusion are cheaper.

---

## 7. Elastic Hybrid Core

The backbone is not a standard Transformer. It is a hybrid of:

1. Recurrent/SSM memory mixers
2. Local sliding-window attention
3. Sparse global attention
4. Matryoshka/nested FFN blocks
5. PLE-style per-layer embeddings

Recommended layer pattern:

```text
[Memory Mixer]
[Memory Mixer]
[Local Attention]
[Memory Mixer]
[Memory Mixer]
[Global Anchor Attention]
repeat
```

Approximate ratio:

* 60% recurrent/SSM layers
* 25% local attention layers
* 15% global anchor attention layers

This keeps long-context memory low while preserving enough attention for retrieval, instruction following, and cross-modal binding.

---

## 8. Block Design

Each FeatherJEPA block contains:

```text
x = x + MemoryOrAttention(RMSNorm(x))
x = x + NestedSwiGLU(RMSNorm(x))
x = x + OptionalPLE(token_id, layer_id)
```

### 8.1 Memory Mixer

The memory mixer is a cheap recurrent or SSM-style layer.

Purpose:

* long-range sequence tracking
* streaming audio/video
* low KV-cache pressure
* efficient incremental decoding

It maintains a small fixed-size state.

---

### 8.2 Local Attention

Local attention is used for nearby token binding.

Window sizes:

| Variant |    Window |
| ------- | --------: |
| Nano    |   128–256 |
| Micro   |   256–512 |
| Edge    |  512–1024 |
| Pro     | 1024–2048 |

Use MQA or small GQA to reduce KV-cache size.

---

### 8.3 Global Anchor Attention

Every few layers, a global anchor layer allows information to move across the whole context.

Global layers attend to:

* system tokens
* memory tokens
* summary tokens
* retrieved chunks
* modality boundary tokens
* compressed JEPA state tokens

Global layers should use shared KV where possible.

---

### 8.4 Nested FFN / Matryoshka Execution

Each FFN is nested:

```text
FFN-small ⊂ FFN-medium ⊂ FFN-large
```

At runtime, the device scheduler chooses how much of the FFN to activate.

Example:

| Runtime tier   | FFN active width |
| -------------- | ---------------: |
| Battery saver  |              25% |
| Default mobile |              50% |
| High accuracy  |              75% |
| Laptop / NPU   |             100% |

This gives one checkpoint many model sizes.

---

### 8.5 PLE-Style Per-Layer Embeddings

Each decoder layer can receive a small per-layer token embedding.

These embeddings are large in total but cheap to look up. They can be cached on CPU, storage, or slower memory and streamed into the active layer.

This gives small active models extra capacity without forcing all parameters into accelerator memory.

---

## 9. JEPA Module

The JEPA module is the heart of FeatherJEPA.

It contains:

1. Context encoder
2. Target encoder
3. Predictor
4. Mask sampler
5. Latent consistency loss

### 9.1 Context Encoder

The context encoder sees only visible context.

Examples:

* visible image patches
* earlier video states
* unmasked audio segments
* partial text
* observed robot state
* visible UI elements

It outputs context latents.

---

### 9.2 Target Encoder

The target encoder sees the hidden or future target during training only.

It is updated with EMA from the context encoder, not direct gradient.

At inference time, the target encoder is not needed for most tasks.

This keeps deployment light.

---

### 9.3 Predictor

The predictor maps context latents to target latents.

```text
z_pred = Predictor(z_context, mask_tokens, time_delta, optional_action)
```

The predictor is small:

* Nano: 5M–15M parameters
* Micro: 20M–40M parameters
* Edge: 50M–100M parameters

For planning, the predictor can be action-conditioned:

```text
future_state = Predictor(current_state, action_or_instruction)
```

---

### 9.4 JEPA Loss

Use latent prediction loss, not reconstruction loss.

Recommended loss:

```text
L_jepa =
  cosine_distance(z_pred, stopgrad(z_target))
  + variance_regularizer(z_pred)
  + covariance_regularizer(z_pred)
  + temporal_consistency_loss
  + cross_modal_alignment_loss
```

The goal is to avoid representation collapse while learning useful semantic states.

---

## 10. Generative Decoder

FeatherJEPA still needs language generation, but the decoder should be small.

The decoder shares the elastic hybrid core.

Heads:

1. LM head
2. multi-token draft head
3. tool-call head
4. retrieval-query head
5. safety/classification head
6. optional planning-value head

The LM head is tied to the input embeddings.

For fast generation, the model uses a small draft head that predicts several tokens ahead. The main model verifies the drafted tokens.

This allows low-latency generation without needing a separate large draft model.

---

## 11. Latent-First Reasoning

Instead of producing long hidden chains of text reasoning, FeatherJEPA should reason mostly in latent space.

The model maintains a small set of internal state tokens:

```text
<state_0> <state_1> <state_2> ... <state_k>
```

These state tokens summarize:

* current task
* world state
* constraints
* uncertainty
* plan candidates
* memory references

The decoder only verbalizes the final answer or requested reasoning trace.

This reduces token cost, latency, and energy.

---

## 12. Runtime Scheduler

FeatherJEPA uses a device-aware scheduler.

At startup, the scheduler checks:

* available RAM
* accelerator type
* battery level
* thermal state
* latency target
* task type
* modality requirements

Then it selects:

* active depth
* active width
* active FFN size
* number of global layers
* visual token budget
* audio token rate
* quantization mode
* whether to load modality encoders
* whether to enable draft decoding

Example modes:

| Mode         | Target device         | Active model    |
| ------------ | --------------------- | --------------- |
| Whisper mode | watch, sensor, IoT    | 50M–120M        |
| Nano mode    | low-end phone/browser | 120M–180M       |
| Micro mode   | normal phone          | 300M–450M       |
| Edge mode    | high-end phone/tablet | 700M–1.2B       |
| Pro mode     | laptop/desktop        | 2B–4B effective |

This is how the same architecture can serve “any device” without pretending that every device can run the full model.

---

## 13. Quantization Strategy

FeatherJEPA should be trained with quantization in mind.

Recommended:

* FFN linear layers: ternary or 2-bit native training where stable
* attention projections: 4-bit weights
* recurrent/SSM layers: 4-bit or 8-bit depending on hardware
* activations: int8
* embeddings: 8-bit or mixed precision
* norms: fp16/bf16 or high-quality int8
* output head: 4-bit/8-bit with grouped vocab projection

Avoid relying only on post-training quantization. Use QAT late in pretraining and throughout instruction tuning.

---

## 14. Memory Design

The main memory savings come from:

1. Matryoshka elastic execution
2. conditional modality loading
3. PLE offloading/caching
4. low-bit native training
5. recurrent/SSM layers instead of full attention everywhere
6. local attention windows
7. shared KV on global layers
8. tied embeddings
9. token pruning for vision/audio/video
10. JEPA latent prediction instead of dense reconstruction

Target memory footprints:

| Variant |   Active params | Target RAM / VRAM |
| ------- | --------------: | ----------------: |
| Nano    |       120M–180M |        128–384 MB |
| Micro   |       300M–450M |       384 MB–1 GB |
| Edge    |       700M–1.2B |          1–2.5 GB |
| Pro     | 2B–4B effective |            2–6 GB |

These are targets, not guaranteed results. Actual memory depends on implementation, KV cache, context length, quantization, runtime, and hardware.

---

## 15. Training Recipe

### Stage 1: Modality Encoder Pretraining

Train vision, audio, and video encoders with JEPA-style masked latent prediction.

Tasks:

* image block prediction
* video future-state prediction
* audio masked segment prediction
* audio-video alignment
* text-image latent alignment
* UI screenshot structure prediction

Do not reconstruct pixels unless used as a small auxiliary loss.

---

### Stage 2: Multimodal JEPA Pretraining

Train the full model to predict missing or future latent states.

Examples:

```text
visible video frames → future video latent
audio segment → likely visual event latent
screenshot crop → missing UI region latent
text instruction + current state → next state latent
robot observation + action → future observation latent
```

Use heavy masking and multi-scale targets.

---

### Stage 3: Language Distillation

Distill from strong open or internal teacher models.

Targets:

* instruction following
* summarization
* coding
* tool use
* multilingual response
* function calling
* compact reasoning
* refusal/safety behavior

The student should learn to express latent understanding in language, not become purely a next-token imitation model.

---

### Stage 4: Joint JEPA + LM Training

Train with mixed losses:

```text
L_total =
  0.45 * L_jepa
  + 0.25 * L_distill
  + 0.20 * L_lm
  + 0.05 * L_tool
  + 0.05 * L_safety
```

For tiny variants, increase JEPA/distillation weight and reduce raw LM loss.

---

### Stage 5: Quantization-Aware Training

Run QAT before final alignment.

Train the quantized model directly to recover:

* perplexity
* instruction quality
* tool-call accuracy
* JEPA latent accuracy
* speech/image/video understanding
* long-context retrieval

---

### Stage 6: Edge Alignment

Fine-tune for device behavior:

* short answers by default
* low-latency response
* offline operation
* privacy-preserving memory
* function calling
* app control
* summarization
* speech commands
* visual UI assistance

---

## 16. Deployment Design

### 16.1 One Checkpoint, Many Shapes

FeatherJEPA should ship as one elastic checkpoint with extractable submodels.

Example:

```text
FeatherJEPA-Edge checkpoint
├── Nano path
├── Micro path
├── Edge path
└── Pro path
```

The runtime can either:

* extract a static submodel during installation
* switch dynamically between submodels
* activate extra layers only for hard tasks

---

### 16.2 Conditional Modality Loading

Text-only task:

```text
load text core only
skip vision/audio/video encoders
```

Camera task:

```text
load vision encoder
use low visual token budget first
increase token budget only if needed
```

Speech task:

```text
load streaming audio encoder
keep vision off
```

Video task:

```text
sample sparse frames
convert to event tokens
predict temporal latent states
```

---

### 16.3 Private On-Device Personalization

Personalization should use small adapters:

* LoRA
* prompt memory
* vector memory
* task adapters
* local preference heads

Raw private data should stay on-device.

Only adapter deltas or anonymized statistics should be shareable, and only with user consent.

---

## 17. Why This Architecture Is Different

FeatherJEPA is not just a smaller Transformer.

It changes the center of gravity:

| Standard small LLM                     | FeatherJEPA                                      |
| -------------------------------------- | ------------------------------------------------ |
| Learns mostly by next-token prediction | Learns by latent world prediction                |
| Compresses a chatbot downward          | Builds an edge world model upward                |
| Heavy KV cache                         | Mostly recurrent/SSM memory                      |
| Fixed model size                       | Elastic Matryoshka execution                     |
| Vision/audio as expensive add-ons      | Conditional modality modules                     |
| Post-training quantization             | Native low-bit/QAT training                      |
| Generates everything as text           | Reasons in latent state, speaks only when needed |
| Full attention everywhere              | Local/global/recurrent hybrid                    |

---

## 18. Minimal Reference Configuration

A strong first prototype should be **FeatherJEPA-Micro**.

Target:

* 350M active parameters
* 512–640 latent width
* 28–32 layers
* 60% recurrent/SSM blocks
* 25% local attention blocks
* 15% global anchor blocks
* nested FFN widths
* tied embeddings
* GQA or MQA
* 4-bit weights, int8 activations
* optional 30M–80M vision encoder
* optional 20M–60M audio encoder
* 8K default context
* 32K extended context with recurrent memory
* JEPA predictor under 40M parameters
* multi-token draft head

This variant is small enough for phones but large enough to prove the architecture.

---

## 19. Evaluation Plan

Evaluate FeatherJEPA on five categories.

### 19.1 Language

* commonsense reasoning
* summarization
* instruction following
* function calling
* multilingual tasks
* small coding tasks

### 19.2 Vision

* image classification
* OCR
* UI understanding
* chart reading
* document understanding
* visual question answering

### 19.3 Audio

* speech recognition
* speech translation
* command following
* acoustic event detection

### 19.4 Video / World Modeling

* action recognition
* action anticipation
* future-state prediction
* temporal question answering
* robot or UI planning tasks

### 19.5 Edge Metrics

* peak memory
* tokens per second
* first-token latency
* energy per token
* thermal throttling behavior
* offline reliability
* quality under reduced width/depth

---

## 20. Main Risks

### Risk 1: JEPA latents may not align naturally with language generation

Mitigation: train a strong latent-to-language bridge and distill from capable teacher models.

### Risk 2: Ultra-low-bit training can destabilize small models

Mitigation: keep norms, embeddings, and selected attention layers at higher precision.

### Risk 3: Elastic submodels may underperform fixed small models

Mitigation: train subpaths explicitly with random width/depth sampling and per-tier losses.

### Risk 4: Multimodal modules may dominate memory

Mitigation: use conditional loading and variable token budgets.

### Risk 5: Recurrent/SSM-heavy models may lose in-context learning ability

Mitigation: retain sparse global attention anchor layers and memory tokens.

---

## 21. Final Architecture Summary

FeatherJEPA is an edge-native multimodal JEPA model with a small generative interface.

It uses:

* JEPA latent prediction for images, audio, video, text, and actions
* Matryoshka elastic execution for one-checkpoint-many-devices deployment
* PLE-style layer embeddings for extra capacity without high active memory
* recurrent/SSM sequence mixers for long-context efficiency
* local/global sparse attention for binding and retrieval
* native low-bit/QAT training for real mobile deployment
* conditional modality loading
* variable visual/audio token budgets
* tied embeddings
* multi-token speculative draft decoding
* latent-first reasoning
* small on-device personalization adapters

The best first implementation is a 350M active-parameter Micro model, followed by a 120M Nano model and a 1B Edge model.

The guiding rule is:

> Predict the world in latent space. Generate text only as the interface.
