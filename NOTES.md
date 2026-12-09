# A few lines in my own words

The brief asks for three numbers, but they are not three problems of equal
weight. Counting and object speed follow from detect-and-track, which is
well-trodden. **Belt speed is the interesting one**, because the belt is the
thing in the scene that is deliberately featureless. A conveyor is engineered
to be a smooth, dark, uniform surface, which is exactly the surface that
optical flow has the least to say about.

So most of the work went there, and the first real lesson came from a bug.
My belt-speed estimator reported **0 px/s with 0.96 confidence** while the
belt was plainly moving. The corner detector had locked onto bolt heads,
painted labels and frame edges *inside* the region of interest. Those corners
tracked perfectly — they agreed with one another, frame after frame, that
nothing was moving. Every quality metric I had was happy. That is the failure
mode that matters on a factory floor: not a noisy number, but a confident
wrong one. The fixes were to mask static structure by measuring each pixel's
temporal variance online, and to make confidence depend on displacement
relative to scatter, so "everything agrees on zero" scores low rather than
high.

The same lesson repeated with phase correlation. I let it pick whichever lane
across the belt looked cleanest, and it reliably picked the one full of
stationary machinery — because that lane correlates beautifully with itself.
It now picks the most *dynamic* lane instead.

**The second lesson was about trusting my own test rig.** The pipeline learned
a belt axis of −179.7° on my synthetic bench and counted almost nothing. The
pipeline was right and my generator was wrong: I was scrolling the belt
texture one way and moving the objects the other. The system detected a
contradiction I had not noticed myself. Later the bench misled me again — it
let objects overlap each other at random, which a single-layer conveyor never
does, and I spent real effort "fixing" a detector failure that was actually a
physics error in my scene.

**The third was about evidence.** My first splitter cut any blob larger than
the median by area. On a line with mixed product sizes, that turns one big
carton into three phantom ones — it over-counted 99 against a true 56. The
rule now is that a cut needs visible justification: the blob pinching in, or
a gradient ridge where two items meet. The size prior may choose *where* to
cut, never *whether* to. That single change took counting from 99 against 56, to 76 against 78.

**On real footage**, the honest findings were mixed. I measured camera motion
before trusting any clip, and rejected the best-looking candidate — a
top-down chocolate line, high contrast, ideal framing — because measurement
showed the belt was stopped and the *camera* was panning across stationary
product. It would have produced a confident throughput figure that was purely
an artefact of camera movement.

**And then I made a version of exactly that mistake myself.** My region of
interest on the parcel clip reached below the belt's carrying surface, down
into the rail of what turns out to be a shoe sorter, where regularly spaced
hardware sweeps past the camera. The system dutifully counted it. The clip
reported **102 parcels** where the truth is about **46**.

What makes this worth writing down is not the ROI error — that is a
commissioning slip anyone can make. It is that **my check did not catch it**.
I had verified belt speed against an "independent" space–time measurement and
got 540.5 px/s against 540 px/s, and I believed it, while writing in this same
file that I distrusted exact agreement. The reason the two agreed is that I
had sampled the reference from the same contaminated band. Two methods that
share a wrong assumption will confirm each other all day. Independence has to
be in the *input*, not just the algorithm.

Only when I went back and asked a blunter question — not "is the number
right?" but "what, in pixels, is being counted?" — did it show up. I cropped
the actual counted detections and looked at them. Half were a dark rail with a
bright fitting on it. No statistic I had computed would have told me that; the
pictures told me immediately.

Corrected, with the ROI confined to the carrying surface: belt speed 458 px/s
against a reference of 450–480, and 46 counted against an independent
brightness-pulse tally of 42–50. The cargo-fallback path is never needed on
this clip any more, and mean confidence rose from 0.76 to 0.84 — the estimators
had been fighting two surfaces moving at different apparent speeds.

What I would do before putting this on a real line: get a physical scale
(two marks a known distance apart) so the numbers are mm/s rather than px/s;
and get an encoder on the head pulley for a day, to check the vision estimate
against ground truth rather than against another vision estimate. The
space–time measurement I used is independent of my detector and tracker, but
it is not independent of optics.

The thing I would defend most is the `CARGO` label. When the belt surface
carries no measurable texture, the system falls back to the consensus speed
of the parcels riding on it — and says so in the output, and suppresses the
slip figure, because slip measured against that fallback is zero by
construction and would be a lie. A number that quietly changes meaning is
worse than no number.
