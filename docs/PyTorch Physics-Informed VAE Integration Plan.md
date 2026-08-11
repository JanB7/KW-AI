# PyTorch Physics-Informed VAE Integration Plan

## 1. Objective

Implement a **native PyTorch supervised conditional Variational Autoencoder** for acoustic defect detection using two synchronized acoustic sensors.

The system will:

- Ingest a 5 second stereo acoustic recording sampled at 48 kHz.
- Treat channel 0 as Sensor 1 and channel 1 as Sensor 2.
- Require the known physical sensor separation \(D\).
- Calculate the observed propagation delay \(\hat{\tau}\).
- Use physically defined modal frequency bands to calculate:
  - relative band energy \(\Delta A\)
  - magnitude-squared coherence
- Use these physical quantities to condition the neural encoder through FiLM.
- Encode each acoustic analysis window into a latent vector.
- Produce a supervised defect probability for each window.
- Eventually associate those probabilities with physical distance once the relationship between propagation time and defect location has been sufficiently characterized.

The implementation should use **native PyTorch rather than Keras or TensorFlow**.

---

# 2. Framework Decision

## Use native PyTorch

The model should be implemented directly using:

```text
torch
torch.nn
torch.fft
torch.stft
torch.utils.data
torch.autograd
```

PyTorch's `nn.Module` architecture is designed around nested modules and arbitrary forward computations, which is well suited to a model containing custom signal-processing, FiLM conditioning, multiple neural branches, VAE sampling, and physics-derived inputs. PyTorch also directly provides FFT, STFT, GRU, Conv1d, ConvTranspose1d, Dataset, DataLoader, automatic differentiation, and optional model compilation.

### Recommendation against Keras for this project

Keras 3 is technically capable of using PyTorch as a backend, and it supports TensorFlow, PyTorch, and JAX. Therefore, this recommendation is not based on Keras being incapable of implementing the architecture.

The issue is that this project requires substantial custom processing:

- GCC-PHAT
- complex-valued FFT operations
- modal frequency masks
- coherence calculations
- variable modal counts
- custom VAE losses
- FiLM conditioning
- custom latent-space analysis
- potentially mode-specific propagation calculations
- research-driven changes to the forward path

Using Keras would introduce an abstraction layer between those operations and the actual PyTorch execution environment. Native PyTorch provides more direct access to tensor operations, autograd, custom modules, and extensions.

For this project, **backend portability is less valuable than direct control over the mathematical model**.

### Recommendation against TensorFlow

TensorFlow can also implement custom training loops and customized Keras `train_step()` behavior, so there is no fundamental TensorFlow limitation.

However, maintaining both TensorFlow-specific graph logic and the physics-specific signal processing would add unnecessary implementation complexity. The project should therefore standardize on PyTorch for training, experimentation, inference, and model serialization.

---

# 3. High-Level Architecture

```text
                  5 second stereo acoustic segment
                        48 kHz, 240000 samples
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
                    ▼                           ▼
              Sensor 1                    Sensor 2
                    │                           │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                     PHYSICS CONTEXT GENERATOR
                                  │
          ┌───────────────────────┼──────────────────────┐
          │                       │                      │
          ▼                       ▼                      ▼
     Known D                 Modal bands           Signal pair
  sensor spacing          [f_start, f_end]          L(t), R(t)
          │                       │                      │
          │                       ├───────┬──────────────┤
          │                       │       │              │
          ▼                       ▼       ▼              ▼
       Geometry                 ΔA     Coherence      GCC-PHAT
          │                  per mode   per mode          │
          │                       │       │              │
          │                       └───────┴──────────────┤
          │                                             │
          └──────────────────────┬──────────────────────┘
                                 ▼
                          Context representation
                                 │
                                 ▼
                       Physics Context Encoder
                                 │
                                 ▼
                         Context embedding ec
                                 │
                                 ▼
                              FiLM
                                 │
                                 │
  Stereo waveform ──► Windowing ──► Acoustic Encoder
                                 │
                         μ            log σ²
                          \             /
                           \           /
                            ▼         ▼
                          VAE latent space
                              z ∈ R^L
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
              Defect classifier          VAE decoder
                    │                         │
                    ▼                         ▼
             P(defect | window)       Signal reconstruction
```

---

# 4. Input Data Contract

Each training sample represents one five second acquisition.

## Acoustic input

```text
waveform
shape: (2, 240000)
dtype: float32

waveform[0] = Sensor 1
waveform[1] = Sensor 2
```

PyTorch channel-first convention should be used throughout the model.

A training batch therefore has:

```text
(B, 2, 240000)
```

---

# 5. Required Physical Metadata

The following metadata must accompany every segment.

```text
sensor_distance_m
diameter_mm
thickness_mm
modal_frequency_definition
```

Sensor distance is **not optional**.

```text
D = physical sensor-to-sensor separation in metres
```

Expected operating range:

```text
100 m <= D <= 400 m
```

The network must not be expected to infer this quantity from the signals.

---

# 6. Modal Physics Definition

Modal information should not simply be added as unrelated frequency values.

The mode definition establishes the **frequency intervals used by the signal-processing calculations**.

Each mode should ultimately have:

```text
Mode i
    start_frequency_hz
    end_frequency_hz
```

For example:

```text
Mode 1: 18 Hz to 59 Hz
Mode 2: 59 Hz to 126 Hz
Mode 3: 126 Hz to 222 Hz
...
```

The exact interpretation of boundaries must be established from the acoustic modal model.

If the existing physics model produces only modal center frequencies rather than boundaries, implement a separate:

```text
ModalBandResolver
```

The resolver converts the physics data into explicit:

```text
(f_start, f_end)
```

intervals.

This policy must be isolated from the neural model so that the band definition can be changed later without changing the VAE architecture.

---

# 7. Modal Bands Are Authoritative

The same modal bands must be used for both:

\[
\Delta A_i
\]

and:

\[
\mathrm{coh}_i
\]

Therefore:

\[
B_i =
[f_{start,i},f_{end,i}]
\]

defines both calculations.

The developer must **not** define separate arbitrary coherence bands.

The relationship becomes:

\[
B_i
\rightarrow
\begin{cases}
\Delta A_i\\
\mathrm{coh}_i
\end{cases}
\]

This explicitly maintains the physical relationship between attenuation and coherence within the same propagating modal region.

---

# 8. Variable Number of Modes

Mode count may vary:

\[
n \geq 1
\]

The developer should therefore **not directly concatenate an arbitrary number of modal quantities into the normal context vector**.

A neural model needs a consistent tensor structure across a batch.

Use:

```text
MAX_MODES = configured maximum
```

For the current dataset:

```text
MAX_MODES = 10
```

Each segment receives:

```text
modal_features:
    shape = (MAX_MODES, 4)

modal_mask:
    shape = (MAX_MODES,)
```

Each valid row contains:

```text
[
    f_start_norm,
    f_end_norm,
    deltaA_db_norm,
    coherence
]
```

Unused mode rows are zero padded and excluded using `modal_mask`.

Example:

```text
[
 [18,   59,   ΔA1,  coh1],
 [59,   126,  ΔA2,  coh2],
 [126,  222,  ΔA3,  coh3],
 ...
]
```

After normalization, these become the input to the modal context encoder.

---

# 9. Physics Context Generator

Implement:

```text
PhysicsContextGenerator
```

This module is responsible for deterministic physical signal processing.

It is **not a trainable neural-network component**.

The processing order should be:

```text
PhysicsContextGenerator
│
├── validate waveform
├── validate D
├── resolve modal frequency bands
├── preprocess acoustic channels
├── calculate τ̂
├── calculate modal ΔA
├── calculate modal coherence
├── normalize physical quantities
└── return physics context
```

---

# 10. Sensor Distance \(D\)

Sensor distance must be supplied from physical metadata:

\[
D = D_{\mathrm{sensor}}
\]

It should not be calculated from \(\hat{\tau}\).

The model therefore receives both:

\[
D
\]

and:

\[
\hat{\tau}
\]

because they represent different information.

```text
D       = known geometry
tau_hat = observed propagation behaviour
```

Normalize the value before neural-network ingestion.

For example:

\[
D_{norm}
=
\frac{D-D_{min}}
{D_{max}-D_{min}}
\]

with:

```text
D_min = 100 m
D_max = 400 m
```

if those limits describe the actual experimental system.

---

# 11. Calculation of \(\hat{\tau}\)

Calculate one propagation delay per five second segment because the sensors remain stationary during the acquisition.

Use GCC-PHAT:

\[
R_{12}(f)
=
X_1(f)X_2^*(f)
\]

PHAT weighting:

\[
\Psi(f)
=
\frac{R_{12}(f)}
{|R_{12}(f)|+\epsilon}
\]

and:

\[
r_{PHAT}(\tau)
=
\mathcal{F}^{-1}\{\Psi(f)\}
\]

The delay is:

\[
\hat{\tau}
=
\arg\max_{\tau}r_{PHAT}(\tau)
\]

PyTorch provides real FFT and inverse real FFT operations directly through `torch.fft`.

## Modal influence on GCC-PHAT

Do not perform GCC-PHAT blindly over the complete 0 to 24 kHz Nyquist range.

Construct a frequency mask representing the union of valid modal frequency bands:

\[
M(f)=
\begin{cases}
1 & f \in B_1 \cup B_2 \cup ... \cup B_n\\
0 & \mathrm{otherwise}
\end{cases}
\]

Then:

\[
\Psi_M(f)
=
M(f)
\frac{X_1(f)X_2^*(f)}
{|X_1(f)X_2^*(f)|+\epsilon}
\]

This causes the calculated propagation delay to be driven by frequencies that are physically relevant to the structure.

---

# 12. Physics-Constrained GCC Search

Known sensor spacing should also constrain the GCC-PHAT search interval.

Given a physically valid wave-speed range:

\[
v_{min} \leq v \leq v_{max}
\]

the expected propagation-time range is approximately:

\[
\frac{D}{v_{max}}
\leq
|\tau|
\leq
\frac{D}{v_{min}}
\]

with an appropriate engineering tolerance.

Therefore the developer should configure:

```text
min_wave_velocity
max_wave_velocity
gcc_tolerance
```

and derive the GCC search limits from the supplied \(D\).

Do not hard-code a generic 50 ms search range.

If the modal model later provides **mode-specific group velocities**, the context generator can be extended to calculate expected propagation windows for each mode independently.

Frequency alone should not be used to infer group velocity unless the applicable dispersion relationship supplies that information.

---

# 13. Calculation of Modal \(\Delta A\)

Use the exact modal bands defined by the physics model.

For mode \(i\):

\[
B_i=[f_{start,i},f_{end,i}]
\]

calculate the spectral energy measured at Sensor 1:

\[
E_{1,i}
=
\sum_{f\in B_i}|X_1(f)|^2
\]

and Sensor 2:

\[
E_{2,i}
=
\sum_{f\in B_i}|X_2(f)|^2
\]

Then:

\[
\Delta A_i
=
10\log_{10}
\left(
\frac{E_{1,i}+\epsilon}
{E_{2,i}+\epsilon}
\right)
\]

This produces:

```text
ΔA = [
    ΔA_mode_1,
    ΔA_mode_2,
    ...
    ΔA_mode_n
]
```

This is preferred to a single broadband amplitude ratio because attenuation across a dispersive structure can be frequency and mode dependent.

---

# 14. Calculation of Modal Coherence

Use magnitude-squared coherence:

\[
\gamma^2(f)
=
\frac{|S_{12}(f)|^2}
{S_{11}(f)S_{22}(f)+\epsilon}
\]

where:

\[
S_{11}(f)
\]

and:

\[
S_{22}(f)
\]

are the averaged auto-power spectra, and:

\[
S_{12}(f)
\]

is the averaged cross-power spectrum.

Use Welch-style overlapping window estimation rather than a single FFT.

For each physics-defined mode:

\[
\mathrm{coh}_i
=
\frac{1}{|B_i|}
\sum_{f\in B_i}\gamma^2(f)
\]

This produces:

```text
coh = [
    coh_mode_1,
    coh_mode_2,
    ...
    coh_mode_n
]
```

Because \(\Delta A_i\) and \(\mathrm{coh}_i\) use exactly the same \(B_i\):

```text
Mode i
    │
    ├── f_start_i
    ├── f_end_i
    ├── ΔA_i
    └── coherence_i
```

forms one physically meaningful modal observation.

---

# 15. Context Generator Output

The context generator should return structured data rather than only a flattened array.

Recommended Python conceptual object:

```text
PhysicsContext
│
├── sensor_distance_m
├── tau_hat_s
├── diameter_mm
├── thickness_mm
│
├── modal_features
│     shape: (MAX_MODES, 4)
│
│     each row:
│     [f_start, f_end, ΔA, coherence]
│
└── modal_mask
      shape: (MAX_MODES,)
```

Batch form:

```text
sensor_distance:
    (B, 1)

tau_hat:
    (B, 1)

geometry:
    (B, 2)

modal_features:
    (B, MAX_MODES, 4)

modal_mask:
    (B, MAX_MODES)
```

---

# 16. Context Neural Encoder

Create a PyTorch:

```python
class PhysicsContextEncoder(nn.Module):
```

This module converts the physical measurements into a fixed-length conditioning vector.

Architecture:

```text
scalar context:
[D, tau_hat, diameter, thickness]
              │
              ▼
          Linear MLP
              │
              └──────────────────────┐
                                     │
modal_features                       │
(Nmax, 4)                            │
     │                               │
     ▼                               │
Linear(4 → 32)                       │
     │                               │
   GELU                              │
     │                               │
Linear(32 → 64)                      │
     │                               │
masked aggregation                   │
     │                               │
modal embedding                      │
     │                               │
     └─────────────┬─────────────────┘
                   ▼
               Concatenate
                   │
                   ▼
             Context MLP
                   │
                   ▼
             e_context
              e.g. 64D
```

A masked mean or weighted pooling operation is sufficient initially.

A GRU over frequency-ordered modes can be investigated later if relationships among sequential modes prove important. PyTorch provides native GRU modules with batch-first operation if that design is selected.

---

# 17. FiLM Integration

The resulting context embedding:

\[
e_c
\]

is supplied to FiLM blocks throughout the acoustic encoder.

Each FiLM block calculates:

\[
\gamma = W_\gamma e_c+b_\gamma
\]

and:

\[
\beta = W_\beta e_c+b_\beta
\]

and modifies an acoustic feature map:

\[
h'
=
(1+\gamma)\odot\mathrm{Norm}(h)+\beta
\]

The interpretation is:

> Interpret this acoustic observation given this particular pipe geometry, sensor spacing, observed propagation delay, modal attenuation, and modal coherence.

The same context embedding applies to all windows within the five second recording because the sensor geometry and measured segment propagation state remain fixed.

---

# 18. Acoustic Windowing

The five second recording contains:

\[
240000
\]

samples per channel.

Use:

```text
Window = 100 ms = 4800 samples
Hop    = 25 ms  = 1200 samples
```

Number of windows:

\[
N
=
\left\lfloor
\frac{240000-4800}{1200}
\right\rfloor+1
=
197
\]

In PyTorch this can be implemented using tensor unfolding rather than creating copies of every segment.

Result:

```text
(B, 197, 2, 4800)
```

---

# 19. Acoustic Encoder

The initial recommended encoder should use multiple feature branches because defects may alter different acoustic properties.

```text
                   acoustic window
                    (2, 4800)
                         │
          ┌──────────────┼───────────────┐
          │              │               │
          ▼              ▼               ▼
      RAW BRANCH     SPECTRAL       TEMPORAL
                      BRANCH          BRANCH
          │              │               │
       Conv1D          STFT/FFT          GRU
          │              │               │
    Residual Conv      spectral          temporal
       blocks          features          features
          │              │               │
          └──────────────┼───────────────┘
                         ▼
                    Concatenate
                         │
                         ▼
                  FiLM conditioning
                    using e_context
                         │
                         ▼
                  Dense projection
                         │
                    ┌────┴────┐
                    ▼         ▼
                    μ       log σ²
```

PyTorch directly supplies `Conv1d`, `GRU`, `torch.stft`, and FFT operations required for these branches.

---

# 20. Latent Space

Start with:

```text
latent_dim = 64
```

for each acoustic window.

The encoder outputs:

```text
mu:
    (B, 197, 64)

log_var:
    (B, 197, 64)
```

Sampling:

\[
z
=
\mu+
\exp\left(\frac{1}{2}\log\sigma^2\right)
\odot\epsilon
\]

where:

\[
\epsilon\sim N(0,I)
\]

Output:

```text
z:
    (B, 197, 64)
```

The latent dimension should later be tuned empirically rather than assuming that 64 is optimal.

---

# 21. Supervised Defect Head

Use the latent mean \(\mu\) as the primary stable representation for classification.

```text
μ
│
├── Linear
├── GELU
├── Dropout
├── Linear
└── Sigmoid
     │
     ▼
P(defect)
```

Output:

```text
(B, 197, 1)
```

Each probability corresponds to one acoustic analysis window.

The final network therefore generates:

```text
Window 1     P(defect)
Window 2     P(defect)
Window 3     P(defect)
...
Window 197   P(defect)
```

---

# 22. Decoder

The decoder exists primarily to enforce useful latent representation learning.

Recommended structure:

```text
z
│
├── concatenate/broadcast context embedding
│
├── Linear
├── Linear
├── reshape
│
├── ConvTranspose1d
├── ConvTranspose1d
├── ConvTranspose1d
├── ConvTranspose1d
│
└── reconstructed acoustic feature/window
```

PyTorch provides `ConvTranspose1d` natively.

The decoder does not need to be retained in the final defect-detection inference model.

---

# 23. Training Objective

Train all components jointly:

\[
\mathcal{L}
=
\mathcal{L}_{recon}
+
\beta\mathcal{L}_{KL}
+
\lambda\mathcal{L}_{defect}
\]

where:

### Reconstruction

\[
\mathcal{L}_{recon}
=
E[-\log p(F|z,c)]
\]

or an appropriate MAE/MSE reconstruction loss.

### KL regularization

\[
\mathcal{L}_{KL}
=
D_{KL}
\left(
q(z|F,c)
\parallel
p(z|c)
\right)
\]

### Supervised classification

\[
\mathcal{L}_{defect}
=
BCE(y,\hat{y})
\]

Use KL warmup during training.

If defect observations are strongly imbalanced, use weighted binary cross entropy or evaluate focal loss.

---

# 24. PyTorch Training Structure

Use standard PyTorch components:

```text
Dataset
    │
    ▼
DataLoader
    │
    ▼
PhysicsContextGenerator
    │
    ▼
ConditionalVAE
    │
    ├── PhysicsContextEncoder
    ├── AcousticEncoder
    ├── FiLM
    ├── LatentSampler
    ├── DefectHead
    └── Decoder
    │
    ▼
Loss calculation
    │
    ▼
loss.backward()
    │
    ▼
optimizer.step()
```

PyTorch's Dataset and DataLoader abstractions explicitly separate data handling from model training and support batching, multiprocessing, custom sampling, and memory pinning.

---

# 25. Recommended Project Structure

```text
project/
│
├── data/
│
│   ├── dataset.py
│   ├── annotations.py
│   └── preprocessing.py
│
├── physics/
│
│   ├── modal_bands.py
│   ├── gcc_phat.py
│   ├── coherence.py
│   ├── attenuation.py
│   └── context_generator.py
│
├── models/
│
│   ├── film.py
│   ├── context_encoder.py
│   ├── raw_encoder.py
│   ├── spectral_encoder.py
│   ├── temporal_encoder.py
│   ├── vae_encoder.py
│   ├── latent.py
│   ├── decoder.py
│   ├── classifier.py
│   └── model.py
│
├── training/
│
│   ├── losses.py
│   ├── trainer.py
│   ├── metrics.py
│   └── validation.py
│
├── inference/
│
│   ├── predictor.py
│   └── event_detection.py
│
├── tests/
│
│   ├── test_modal_bands.py
│   ├── test_gcc_phat.py
│   ├── test_coherence.py
│   ├── test_context.py
│   ├── test_encoder.py
│   └── test_model.py
│
└── train.py
```

---

# 26. Context Generator Unit Tests

Before neural-network training begins, validate the physics pipeline independently.

Required tests:

### GCC-PHAT

Generate two synthetic signals with a known delay.

Requirement:

```text
estimated tau ~= injected tau
```

within the expected sampling tolerance.

### Sensor spacing

Reject:

```text
D <= 0
```

and reject values outside configured experimental limits unless explicitly permitted.

### Modal bands

Verify:

```text
f_start < f_end
```

for every mode.

Verify modes are sorted.

Verify bands do not accidentally exceed Nyquist:

\[
f_{end}\leq24000\text{ Hz}
\]

for a 48 kHz sample rate.

### Modal ΔA

Inject a known gain difference into one channel and verify the calculated modal attenuation follows the expected dB difference.

### Modal coherence

Use identical signals:

```text
coherence -> approximately 1
```

Introduce independent noise and verify coherence decreases.

### Modal correlation

Verify that:

```text
ΔA_i
```

and:

```text
coherence_i
```

always use precisely the same:

```text
[f_start_i, f_end_i]
```

frequency mask.

This is an important acceptance criterion.

---

# 27. Training Data Separation

Do not randomly split individual 100 ms windows between training and validation.

Windows from the same five second acquisition are highly correlated.

Split at the highest independent experimental unit available, preferably:

```text
physical asset
    ↓
measurement run
    ↓
5 second acquisition
    ↓
100 ms windows
```

A five second acquisition must belong entirely to one dataset partition.

---

# 28. Model Outputs During Development

During research and validation, expose:

```text
p_defect
mu
log_var
z
reconstruction
context_embedding
tau_hat
modal_deltaA
modal_coherence
```

This provides sufficient information to determine whether the model is learning genuine acoustic relationships rather than relying on geometry or experimental artifacts.

---

# 29. Production Inference Model

After training, the network can be reduced to:

```text
5 second stereo waveform
          +
physics metadata
          │
          ▼
Physics Context Generator
          │
          ▼
Physics Context Encoder
          │
          ▼
Acoustic Encoder
          │
          ▼
μ latent representation
          │
          ▼
Defect Head
          │
          ▼
197 defect probabilities
```

The VAE decoder is not required during normal production inference.

---

# 30. Future Distance Localization

Do not initially teach the network that spectral frequency directly equals physical defect distance.

First establish:

```text
time
    ↕
propagation
    ↕
source position
    ↕
defect position
```

experimentally.

Once that relationship is established, the 197 window-level predictions can be translated from:

```text
time window
```

to:

```text
physical location
```

For example:

```text
Window 82
    center time = 2.075 s
    defect probability = 0.96
              │
              ▼
      validated propagation model
              │
              ▼
        physical position
```

The distance mapping should remain a separate deterministic physics layer until there is sufficient evidence to justify incorporating it into model training.

---

# 31. Final Integration Principle

The model should keep three information classes conceptually separate:

```text
KNOWN PHYSICS
    D
    diameter
    thickness
    modal boundaries
          │
          ▼
OBSERVED PROPAGATION
    tau_hat
    modal ΔA
    modal coherence
          │
          ▼
LEARNED REPRESENTATION
    FiLM-conditioned encoder
    latent space
    defect probability
```

The purpose of the VAE is therefore **not to rediscover known propagation physics**.

Known geometry and modal physics are supplied explicitly.

Measured propagation behaviour is calculated explicitly.

The neural network is then responsible for learning the remaining acoustic structure that distinguishes normal propagation from defect-related behaviour.

# Recommended Technology Decision

**Implement the project entirely in native PyTorch.**

Do not use Keras as a portability layer and do not maintain a parallel TensorFlow implementation during model development.

Keras 3 genuinely supports multiple backends, including PyTorch, but that portability is not the primary engineering problem here. The dominant problem is the integration of custom acoustic physics, complex spectral operations, modal conditioning, variable physics inputs, VAE training, and experimental diagnostics. PyTorch exposes these operations directly through its tensor, FFT, neural-network, autograd, and data APIs.

This should reduce framework-specific indirection and make the mathematical implementation easier to inspect, test, modify, and validate against the underlying acoustics.