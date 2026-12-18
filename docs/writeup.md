# FurGood — pick the photo that gets clicked

**PetFinder.my · AI Fur Good** · Team 放浪形骸

## The problem we picked

PetFinder.my lists 230,000 animals and has placed 89,000. The bottleneck is no longer
reach: a listing is one photo and one paragraph, and the photo is what a scroller decides
on. Shelters still pick cover images by arguing in a group chat, because every tool that
claims to help wants a credit card, a server, or an upload of a foster cat to somebody's
cloud.

So we built the smallest thing that helps: **a page that ranks a shelter's photos of one
animal and tells them which to lead with.** No login, no upload, no cost.

## We measured before we built

The obvious product here is "apply an edit, see the score go up". We built that first, then
tested it, and it did not survive. Three measurements decided the final design.

**1. The absolute score is barely learnable from pixels.** A frozen ImageNet backbone with
a closed-form ridge head reaches RMSE 20.03 on 1,983 held-out photos against a
mean-predictor baseline of 20.93 — a 4.3 % improvement, R² = **0.084**. Eight percent of
the variance in appeal.

**2. None of the twelve photo attributes predict appeal.** We tested the advice shelters
are routinely given — get the eyes, shoot closer, avoid blur — over all 9,912 photos, with
Welch 95 % intervals. The largest effect in the whole set is blur at **−1.89 points**
(CI −3.48 to −0.31, Cohen's d = **−0.09**). Every other flag is indistinguishable from
zero, with d below 0.06. The label's own standard deviation is 20.5 points.

**3. A "re-shoot this way" advisor is a coin flip.** Scoring six plausible re-shoots of 60
held-out photos: mean Δ ≈ 0 for every edit, standard deviation 6–10 points, and roughly
40 % of photos improve while 36 % get worse. There is no edit whose sign we can predict for
an individual photo, so advice built on it would as often make the photo worse.

We shipped the part that survived: **rank order among a shelter's own photos.** Re-encoding
a photo at JPEG q=75 moves its score by standard deviation 0.19 and leaves the ranking at
Spearman ρ = **0.9997**. The ordering is real even though the number is not.

## What the system does

A shelter drops several shots of the same animal onto one page. Each is scored in about a
second, on their own device, and the list comes back ranked:

1. **Appeal, 0–100**, and the percentile against the 1,983 held-out shelter photos.
2. **A recommendation with a stated confidence rule.** Two photos count as a tie unless
   they differ by more than **1.5 points** — the measured q=75 / ±2 % exposure noise floor.
   For files under 400 px or visibly recompressed copies the page raises the margin to
   **14 points**, because that is what heavy compression (sd 4.92) and a 3 px shift
   (sd 4.27) actually do to the score. The tool will tell a shelter "these two are tied"
   rather than invent a winner.
3. **A suggested ask** for the pick, and a downloadable share card. The donation figure is
   modelled from published shelter ranges and is labelled as simulated on the page; no
   payment is wired.

Everything runs through ONNX Runtime Web on the visitor's CPU. There is no server, no
database, no API key, and no photo ever leaves the device.

### Batch mode: no shelter has one animal

A volunteer does not have one dog. A real intake is 20–200 animals with three to eight
frames each, so a one-pet-at-a-time tool forces 200 separate sessions. Name the files
`petID_1.jpg`, `petID_2.jpg` … and drop the whole batch: the page groups them, picks each
animal's best frame, and exports the result as CSV
(`pet, n_photos, best_file, best_score, worst_score, spread, percentile, percentile_lo,
percentile_hi, action`).

The design question is what *not* to compute. The obvious batch output is a leaderboard of
animals. We refuse it: with RMSE 20.03, the model's error is an order of magnitude larger
than any plausible difference between two pets' appeal, so a ranked list of animals would
be noise carrying a rank number — and a shelter would act on it. What survives the same
error budget is the *within-pet* comparison, which is exactly the measurement that held up
in the first place (ρ = 0.9997 under re-encoding).

So batch mode reports, per animal, the spread between its own photos against the
1.5-point noise band:

| spread | verdict | what the volunteer does |
|---|---|---|
| > 3.0 | lead with the pick | change the cover — the gap is real |
| 1.5–3.0 | pick is safe | change it, but do not agonise |
| < 1.5 | interchangeable | reshuffling is pointless; a new angle is the only lever |
| — (one photo) | only one shot | nothing to choose yet |

Percentiles are printed as the interval the ±20-point error implies (`69% (19–88)`), never
as a point estimate, because a point estimate on this target is the exact overclaim the
rest of this entry argues against. Files that do not follow the naming convention
(`IMG_4821.jpg`, a phone dump) are not guessed at: they stay in the single-pet view, which
is the flow the video shows.

Measured on the bundled example set (`samples/`, one click from the page): three genuinely
different frames of one animal spread 22.3 points → "lead with the pick"; three
near-identical frames (brightness ±4 %) spread 1.0 point → "interchangeable", inside the
band; a single frame → "only one shot". The middle case is the same signal as the
stability study, reproduced live in the UI: if the photos are the same photo, the tool says
so instead of inventing a winner.

## The modelling

| Model | Val RMSE (1,983 held out) | vs mean baseline |
|---|---|---|
| Mean predictor | 20.932 | — |
| **Frozen MobileNetV3-Large + ridge head (shipped)** | **20.034** | **+4.3 %** |
| Same + 12 standardised attribute flags | 20.039 | +4.3 % |
| Fine-tuned MobileNetV3-Large, 10 epochs | 20.02 – 20.21 | +4.4 % |
| Same as shipped, QDQ int8 | 20.682 | +1.2 % |

**Why frozen features.** Pawpularity is a human rating with no rubric; two annotators on
the same cat routinely differ by 20 points. On a target like that, ten epochs of
fine-tuning landed inside the noise band of a closed-form ridge solve over frozen features.
The ridge head takes seconds, has no seed variance, and exports as `Conv` plus one `MatMul`
— which is what makes a 11.9 MB browser model possible at all. The expensive option bought
nothing, which is worth saying out loud.

**Why the metadata is not in the model.** The twelve flags moved RMSE from 20.034 to
20.039 — noise — for the reason finding 2 gives. Useful vocabulary for staff, not features.

For context, the public Pawpularity leaderboard sits near RMSE 17.0 with 384 px ensembles
on a split optimised against for years. We are not claiming that: we claim a model that
fits in a browser tab and beats doing nothing by 4.3 %, with the do-nothing baseline
printed next to it so the gap cannot be mistaken for something larger.

## Why the target is hard, in one number

A model at RMSE 20 is already inside the disagreement band between two humans rating the
same photo. That caps what any single-image model can honestly claim, and it is the reason
this entry spends its effort proving what does *not* work. A tool that told shelters
"crop tighter, +8" would look more impressive and be wrong.

## Quantisation, measured not assumed

The shipped model is **fp32**, deliberately. `quantize_dynamic` is one line and 4× smaller,
but it emits `ConvInteger` nodes that the ONNX Runtime Web WASM backend cannot execute —
the model loads in Python and dies in the browser with *"Could not find an implementation
for ConvInteger"*. Static **QDQ** quantisation emits `DequantizeLinear(Conv(...))` instead,
which the web backend supports, at 3.4 MB.

It still is not free: inference here is compute-bound rather than bandwidth-bound, so int8
saves no wall-clock time and costs 0.65 RMSE. It ships only as a low-memory fallback; the
page loads fp32 first.

One more deployment constraint: GitHub Pages cannot send `Cross-Origin-Opener-Policy` /
`Cross-Origin-Embedder-Policy`, so `SharedArrayBuffer` is unavailable and the runtime is
pinned to `numThreads = 1` — a forward pass takes about a second instead of 200 ms, which
is why photos are scored one at a time behind a visible counter.

## Operating cost

| Item | Cost per 1,000 active users |
|---|---|
| Hosting | $0 — GitHub Pages free tier |
| Inference | $0 — runs on the visitor's CPU |
| Storage | $0 — 11.9 MB static model, cached by the browser |
| Database / auth / API keys | $0 — none exist |
| **Total** | **$0** |

Inference moved to the client, so the thousandth shelter costs exactly what the first one
did. Against the funds at stake — a small rescue raising a few hundred dollars a month —
any per-request cost would be the difference between usable and not. That constraint is
why the model had to be small enough to run in a browser, and it is why the frozen ridge
head is the right architecture rather than a compromise.

## Impact, and what we would need to prove it

The decision this tool improves happens constantly: a volunteer has nine phone shots of
one dog and picks the cover. Getting that slightly better, at zero cost, across thousands
of listings is a real channel — but be exact about the claim.

**What we have measured:** the model ranks photos of the same provenance reproducibly
(ρ = 0.9997 under re-encoding), beats a constant predictor by 4.3 %, and runs at zero
marginal cost on any phone.

**What we have not measured:** that a higher-ranked photo raises more money. That needs an
A/B test on live listings with click-through and donation outcome as the endpoints, and no
amount of offline RMSE substitutes for it. The donation figures on the page are a
simulated planning number and are labelled as such, per the brief.

## Limitations we would tell a judge in person

- **Ranking, not forecasting.** Absolute appeal explains 8 % of variance; the tool says so
  in its second panel and refuses to predict revenue.
- **Comparison assumes similar provenance.** Two photos from the same phone in the same
  session are comparable at 1.5 points. A screenshot of a screenshot is not, and the page
  warns when it sees one.
- **Single backbone, no test-time augmentation.** A 384 px ensemble would likely reach
  ~18.5. We chose the on-device constraint.
- **No shelter in the loop yet.** Validated on held-out data, not on adoption outcomes.

## Reproducing

`notebook/furgood.ipynb` runs end to end on a Kaggle CPU kernel and prints every number
here: baseline, ridge, the metadata ablation, the flag-effect table, the re-shoot
experiment, the ONNX export, the stability study, quantisation and cost.
`scripts/evidence.py` regenerates `web/data/evidence.json`, the file the site renders in its
measurement panel — product and writeup read from the same numbers. `web/` is the static
site: `python3 -m http.server` and it runs offline.
