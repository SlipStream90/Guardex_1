# Source footage

## conveyor_cctv.mp4  (the demo clip)

Derived from **"SICK measuring gate at BRS2 Amazon fulfilment centre in Swindon"**

- Author: **Amazon** (uploaded as part of a Wikimedia Commons release)
- Licence: **CC BY 4.0** — https://creativecommons.org/licenses/by/4.0
- Source page: https://commons.wikimedia.org/wiki/File:SICK_measuring_gate_at_BRS2_Amazon_fulfilment_centre_in_Swindon.webm
- Changes made: the 480p VP9 transcode was downloaded and re-encoded to H.264
  (`conveyor_cctv.mp4`), without edits to the content, framing or duration.

Why this clip was chosen, over several others that were tried and rejected:

| clip | camera drift over clip | verdict |
|---|---|---|
| SICK measuring gate | **3.5 px / 628 frames** | **chosen** — genuinely tripod-mounted, discrete parcels, real motion |
| Baggage handling system | 0.5 px | static, but only one or two bags in 22 s — nothing to count |
| Fanuc robot sorting | 12.7 px | static enough, but no clean belt-with-cargo view |
| Industrial chocolate factory | 448 px | handheld pan, *and* the belt is stopped — the camera tracks stationary product |
| Lignite / coal belts | 1300 px | handheld, and bulk material has no discrete objects to count |

Camera drift was measured with `tools/measure_drift.py`, which estimates
per-frame global motion from a static reference band of the frame.

## chocolate_factory_source.webm  (not used for the demo)

"Industrial production in a chocolate factory", **Brigitte Norman**, **CC BY 3.0**,
https://commons.wikimedia.org/wiki/File:Industrial_production_in_a_chocolate_factory.webm

Kept only as evidence for the selection table above: it looks ideal (top-down,
high-contrast product on a pale belt) but measurement showed the belt is
stationary and the camera is panning, which would have made any "objects
passed" figure an artefact of camera movement rather than of throughput.
